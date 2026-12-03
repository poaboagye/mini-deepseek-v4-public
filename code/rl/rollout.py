"""Rollout engine for GSPO on MiniMind that records the probabilities the samples were actually drawn from.

Why (lab notebook, 2026-11-23 19:40 and the step-2 plan of 2026-11-24): MiniMind's engine samples with temperature,
top-k 50 and top-p 0.85 (its `generate` defaults) and returns log-probs from a second, full forward pass, so the
distribution that drew each token was never recorded, and the loss treated tempered, truncated samples as draws from
the untempered policy. This engine:

  - reimplements MiniMind's sampling loop (model_minimind.py, `generate`) operation for operation, with temperature,
    top-k and top-p explicit. With MiniMind's settings and the same random state it produces the same tokens and
    leaves the same random state (tests/test_rollout.py; on the GPU, check G1 in scripts/step2_checks.py);
  - records, for every sampled token, from the generation forward itself:
      logq      log-probability under the distribution actually sampled (after temperature, top-k, top-p): the
                correct importance-sampling denominator;
      logp_gen  the plain log-softmax of the same logits (the untempered, untruncated policy at generation).
    With temperature 1, top-k off and top-p 1 the two are computed from bit-identical logits, so logq == logp_gen.
    Both are computed in fp32 with log_softmax. logq is the log of the probability torch.multinomial used up to fp32
    rounding when that softmax runs in fp32: an fp32 model, or CUDA autocast, which runs softmax in fp32 (our
    configurations). With a bf16 model, or CPU bf16 autocast, the softmax that samples runs in bf16, and logq can
    differ from what was sampled by up to about 4e-3 nats (independent review, 2026-11-24);
  - optionally records, for a MoE policy, the experts each layer chose for the position whose logits drew each token
    (diagnostic only; no routing replay).

A row that has produced the end-of-sequence token keeps receiving it, as in MiniMind; those forced tokens are marked
False in `sampled` and their log-probs are 0. `sampled` is True for every drawn token, including the first end token.
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling transformations, applied in MiniMind's order: temperature, then top-k, then top-p."""
    temperature: float
    top_k: int          # 0 = off
    top_p: float        # 1.0 = off

    def __post_init__(self):
        if not 0 < self.temperature < math.inf:
            raise ValueError("temperature must be finite and positive")
        if self.top_k < 0 or not 0 < self.top_p <= 1.0:
            raise ValueError("top_k must be >= 0 and top_p in (0, 1]")

    @property
    def untransformed(self) -> bool:
        """True when the sampled distribution is the model's own (temperature 1, no truncation)."""
        return self.temperature == 1.0 and self.top_k == 0 and self.top_p == 1.0

    def as_dict(self) -> dict:
        return {"temperature": self.temperature, "top_k": self.top_k, "top_p": self.top_p}


MINIMIND_EVAL = SamplingConfig(temperature=0.8, top_k=50, top_p=0.85)   # every evaluation so far (unchanged)
ON_POLICY = SamplingConfig(temperature=1.0, top_k=0, top_p=1.0)          # training from step 2 on


def process_logits(logits: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    """MiniMind's transformations of the last-position logits [B, V], copied operation for operation
    (model_minimind.py, `generate`): divide by the temperature (always, as MiniMind does when sampling), mask
    everything below the k-th largest logit, then mask the tail outside the top-p nucleus."""
    logits = logits / cfg.temperature
    if cfg.top_k > 0:
        logits[logits < torch.topk(logits, cfg.top_k)[0][..., -1, None]] = -float("inf")
    if cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > cfg.top_p
        logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float("inf")
    return logits


@dataclass
class Rollout:
    output_ids: torch.Tensor        # [N, P + R] prompt (left-padded) and completion
    completion_ids: torch.Tensor    # [N, R]
    completion_mask: torch.Tensor   # [N, R] all ones, as MiniMind's engine returns (the trainer masks after the end)
    completions: list[str]
    prompt_lens: torch.Tensor       # [N] padded prompt length, the same for every row
    sampled: torch.Tensor           # [N, R] bool: the token was drawn (not forced after the end)
    logq: torch.Tensor              # [N, R] float32, 0 where not sampled
    logp_gen: torch.Tensor          # [N, R] float32, 0 where not sampled
    expert_ids: torch.Tensor | None # [N, R, layers, k] int16 for a MoE policy with capture on, else None
    sampling: SamplingConfig


class _ExpertCapture:
    """Records, at each generation step, which experts every MoE layer chose for the last position of each row.

    A forward hook on each layer's gate (an nn.Linear producing router logits) recomputes MiniMind's selection:
    softmax over the experts, then the top-k (sorted, for a canonical order). The set equals MiniMind's selection,
    which applies torch.topk to the same scores, except at an exact tie at the k-th place, where the two calls may
    keep different experts. With top-1 routing MiniMind calls the gate twice per forward on the same input; the
    second call records the same ids."""

    def __init__(self, model: torch.nn.Module):
        self.layers = [m for m in model.modules() if type(m).__name__ == "MOEFeedForward"]
        self.k = self.layers[0].config.num_experts_per_tok if self.layers else 0
        self.current: list[torch.Tensor | None] = [None] * len(self.layers)
        self.handles = []
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.gate.register_forward_hook(self._hook(i, layer)))

    def _hook(self, i: int, layer):
        def hook(_module, _inputs, output):
            batch = self.batch
            scores = F.softmax(output.float(), dim=-1).view(batch, -1, output.size(-1))[:, -1]
            self.current[i] = torch.topk(scores, k=self.k, dim=-1, sorted=True)[1].to(torch.int16)
        return hook

    def step(self) -> torch.Tensor:
        return torch.stack(self.current, dim=1)   # [N, layers, k]

    def close(self) -> None:
        for h in self.handles:
            h.remove()


@torch.no_grad()
def generate(model: torch.nn.Module, tokenizer, prompt_ids: torch.Tensor, attention_mask: torch.Tensor,
             num_generations: int, max_new_tokens: int, sampling: SamplingConfig, autocast_ctx=None,
             capture_experts: bool = False) -> Rollout:
    """Sample num_generations completions per prompt, recording logq and logp_gen for every sampled token.

    Mirrors MiniMind's TorchRolloutEngine.rollout + model.generate: prompts repeated with repeat_interleave, a KV cache,
    the attention mask grown by one each step, finished rows forced to the end token, and an early stop when every row
    has finished. Random numbers are consumed exactly as there: one torch.multinomial over the whole batch per step."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")   # MiniMind would return an empty completion
    eos = tokenizer.eos_token_id
    input_ids = prompt_ids.repeat_interleave(num_generations, dim=0)
    attention_mask = attention_mask.repeat_interleave(num_generations, dim=0)
    n, prompt_len = input_ids.shape
    finished = torch.zeros(n, dtype=torch.bool, device=input_ids.device)
    sampled_cols, logq_cols, logp_cols, expert_cols = [], [], [], []
    capture = _ExpertCapture(model) if capture_experts else None
    if capture is not None and not capture.layers:
        capture = None
    past_key_values = None
    try:
        with (autocast_ctx or nullcontext()):
            for _ in range(max_new_tokens):
                past_len = past_key_values[0][0].shape[1] if past_key_values else 0
                if capture is not None:
                    capture.batch = n
                outputs = model(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=True)
                attention_mask = torch.cat([attention_mask, attention_mask.new_ones(n, 1)], -1)
                raw = outputs.logits[:, -1]
                logits = process_logits(raw, sampling)
                next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
                drawn = ~finished
                token = next_token.squeeze(-1)
                logq = F.log_softmax(logits.float(), dim=-1).gather(1, next_token).squeeze(-1)
                logp = F.log_softmax(raw.float(), dim=-1).gather(1, next_token).squeeze(-1)
                sampled_cols.append(drawn)
                logq_cols.append(torch.where(drawn, logq, torch.zeros_like(logq)))
                logp_cols.append(torch.where(drawn, logp, torch.zeros_like(logp)))
                if capture is not None:
                    expert_cols.append(capture.step())
                next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((n, 1), eos), next_token)
                input_ids = torch.cat([input_ids, next_token], dim=-1)
                past_key_values = outputs.past_key_values
                finished |= next_token.squeeze(-1).eq(eos)
                if finished.all():
                    break
    finally:
        if capture is not None:
            capture.close()
    completion_ids = input_ids[:, prompt_len:]
    return Rollout(
        output_ids=input_ids, completion_ids=completion_ids,
        completion_mask=torch.ones_like(completion_ids, dtype=attention_mask.dtype),
        completions=tokenizer.batch_decode(completion_ids, skip_special_tokens=True),
        prompt_lens=torch.full((n,), prompt_len, dtype=torch.long, device=input_ids.device),
        sampled=torch.stack(sampled_cols, dim=1), logq=torch.stack(logq_cols, dim=1),
        logp_gen=torch.stack(logp_cols, dim=1),
        expert_ids=torch.stack(expert_cols, dim=1) if expert_cols else None, sampling=sampling)
