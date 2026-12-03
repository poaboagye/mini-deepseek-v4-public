"""Step 2 GPU checks G1-G3 for our rollout engine (lab notebook 2026-11-24, "Plan: step 2"; predictions there).

On MiniMind's released 64M dense SFT model (the GSPO starting point), one rollout batch of 16 prompts x 8 answers,
up to 256 new tokens, fp32 generation, deterministic algorithms on (as the GSPO runs):
  G1  MiniMind's engine (TorchRolloutEngine.rollout at temperature 0.8, its generate defaults top-k 50, top-p 0.85) and
      our engine with those settings, from the same random state: identical tokens on all 128 answers?
  G2  time per rollout batch at temperature 1 without truncation, fp32 vs bf16 generation: median of 3 timed
      batches after 1 warm-up batch; repeat r starts from seed SEED + r, the same seeds for both precisions. A batch
      runs until its longest answer ends, so decode steps per batch and time per decode step are reported too; the
      prediction is graded on time per batch, as written.
  G3a at temperature 1 without truncation, fp32: the trainer's scoring (rl/minimind_gspo.py token_logps, in its
      mini-batch layout: 4 chunks of 4 groups) against the generation forward's log-probs, on every sampled token.
  G3b at the old settings (0.8 / 50 / 0.85): the plain policy at generation against the distribution sampled.
Prompts: the first 16 warm-up training problems after the trainer's held-out split (seeded, fixed).
Usage (from MyModel/code, through scripts/step2_checks.sh, which runs it under the run guard).
  --cpu_smoke: the same code on the CPU with 2 prompts and 12 new tokens, to catch errors before the GPU run;
  its numbers are not the checks and its output goes to the scratch path given, never to logs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics as st
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before any GPU work

import torch  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

from rl.metrics import mismatch_stats  # noqa: E402
from rl.minimind_gspo import load_tiers, token_logps  # noqa: E402
from rl.rollout import ON_POLICY, SamplingConfig, generate  # noqa: E402

OLD = SamplingConfig(0.8, 50, 0.85)
G, N_PROMPTS, MAX_NEW, SEED = 8, 16, 256, 2024


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def trainer_masks(ro, pad_id: int, eos_id: int):
    """The trainer's full_mask, logp_pos and token mask (copied from rl/minimind_gspo.py, step loop)."""
    outputs, completion_ids = ro.output_ids, ro.completion_ids
    logp_pos = ro.prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=outputs.device).unsqueeze(0)
    full_mask = (outputs != pad_id).long()
    full_mask.scatter_(1, logp_pos + 1, ro.completion_mask.to(dtype=full_mask.dtype))
    pad_mask = ro.completion_mask.bool()
    is_eos = (completion_ids == eos_id) & pad_mask
    eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=outputs.device)
    has_eos = is_eos.any(dim=1)
    eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
    mask = ((torch.arange(is_eos.size(1), device=outputs.device).expand_as(is_eos) <= eos_idx.unsqueeze(1))
            & pad_mask).float()
    return full_mask, logp_pos, mask


def main() -> int:
    global N_PROMPTS, MAX_NEW
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cpu_smoke", metavar="OUT_JSON", default="")
    args = p.parse_args()
    if args.cpu_smoke:
        N_PROMPTS, MAX_NEW = 2, 12
    elif not torch.cuda.is_available():
        print("step2_checks: needs the GPU")
        return 2
    torch.use_deterministic_algorithms(True)
    os.chdir(MINIMIND / "trainer")
    from model.model_minimind import MiniMindConfig
    from trainer.rollout_engine import create_rollout_engine
    from trainer.trainer_utils import init_model

    device = "cpu" if args.cpu_smoke else "cuda"
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=512 + MAX_NEW, use_moe=False)
    model, tokenizer = init_model(config, "full_sft", device=device)
    model.eval()
    fp32 = torch.autocast(device, enabled=False)
    bf16 = torch.autocast(device, dtype=torch.bfloat16)
    if not args.cpu_smoke and os.environ.get("RUN_ID", "") == "":
        print("step2_checks: run it through scripts/step2_checks.sh (run guard); RUN_ID is not set")
        return 2
    warm = load_tiers(["warmup"])["warmup"][:]
    random.Random(1234).shuffle(warm)          # the trainer's held-out split: the first 200 are held out
    items = warm[200:200 + N_PROMPTS]
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": it.question}], tokenize=False,
                                             add_generation_prompt=True, open_thinking=False) for it in items]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False,
                    return_token_type_ids=False).to(device)
    ids, am = enc["input_ids"], enc["attention_mask"]
    result: dict = {"run_id": os.environ.get("RUN_ID", ""), "gpu": "cpu" if args.cpu_smoke else torch.cuda.get_device_name(0),
                    "torch": torch.__version__, "prompts": N_PROMPTS, "answers": N_PROMPTS * G, "max_new": MAX_NEW,
                    "seed": SEED, "first_question": items[0].question,
                    "questions_sha256": hashlib.sha256("\n".join(it.question for it in items).encode()).hexdigest()[:16]}

    # G1: MiniMind's engine vs ours, old settings, same random state.
    engine = create_rollout_engine(engine_type="torch", policy_model=model, tokenizer=tokenizer, device=device,
                                   autocast_ctx=fp32, sglang_base_url="", sglang_model_path="", sglang_shared_path="")
    torch.manual_seed(SEED)
    with torch.no_grad():
        theirs = engine.rollout(prompt_ids=ids, attention_mask=am, num_generations=G, max_new_tokens=MAX_NEW,
                                temperature=0.8)
    torch.manual_seed(SEED)
    ours = generate(model, tokenizer, ids, am, G, MAX_NEW, OLD, autocast_ctx=fp32)
    same_shape = theirs.output_ids.shape == ours.output_ids.shape
    rows_equal = int((theirs.output_ids == ours.output_ids).all(dim=1).sum()) if same_shape else 0
    result["G1"] = {"same_shape": same_shape, "rows_identical": rows_equal, "rows": N_PROMPTS * G,
                    "held": same_shape and rows_equal == N_PROMPTS * G}

    # G3b on the same old-settings rollout: plain policy at generation vs the distribution sampled.
    off = mismatch_stats(ours.logp_gen, ours.logq, ours.sampled)
    result["G3b"] = {"off_policy": off, "mean_logq_minus_logp_gen": -off["tok_mean"],
                     "held": -off["tok_mean"] > 0.1}

    # G3a: temperature 1, no truncation, fp32: trainer's scoring vs the generation forward.
    torch.manual_seed(SEED)
    ro = generate(model, tokenizer, ids, am, G, MAX_NEW, ON_POLICY, autocast_ctx=fp32)
    full_mask, logp_pos, mask = trainer_masks(ro, tokenizer.pad_token_id, tokenizer.eos_token_id)
    if not torch.equal(mask.bool(), ro.sampled):
        raise RuntimeError("trainer mask differs from the sampled tokens")
    groups = list(range(N_PROMPTS))
    chunks = [torch.tensor([g * G + j for g in groups[i::4] for j in range(G)], dtype=torch.long, device=device)
              for i in range(4) if groups[i::4]]
    with torch.no_grad(), fp32:
        scored = [token_logps(model, ro.output_ids[r], full_mask[r], logp_pos[r]) for r in chunks]
    rows = torch.cat(chunks)
    sl = mismatch_stats(torch.cat(scored), ro.logp_gen[rows], mask[rows])
    result["G3a"] = {"sampler_learner": sl, "logq_equals_logp_gen": bool(torch.equal(ro.logq, ro.logp_gen)),
                     "held": sl["tok_abs_mean"] < 1e-4 and sl["k3"] < 1e-8,
                     "mean_answer_tokens": float(mask.sum(1).mean())}

    # G2: timing, fp32 vs bf16 generation at temperature 1 without truncation.
    timing = {}
    for name, ctx in (("fp32", fp32), ("bf16", bf16)):
        times, tokens, steps = [], [], []
        for rep in range(4):
            torch.manual_seed(SEED + rep)
            sync(device)
            t = time.time()
            r = generate(model, tokenizer, ids, am, G, MAX_NEW, ON_POLICY, autocast_ctx=ctx)
            sync(device)
            if rep > 0:                       # the first batch warms up kernels and allocator
                times.append(time.time() - t)
                tokens.append(int(r.sampled.sum()))
                steps.append(int(r.completion_ids.size(1)))
        timing[name] = {"seconds": times, "median_s": st.median(times), "sampled_tokens": tokens,
                        "decode_steps": steps, "median_s_per_decode_step": st.median(secs / n for secs, n in zip(times, steps))}
    ratio = timing["fp32"]["median_s"] / timing["bf16"]["median_s"]
    result["G2"] = {**timing, "fp32_over_bf16": ratio, "held": ratio < 1.5,
                    "fp32_over_bf16_per_decode_step": (timing["fp32"]["median_s_per_decode_step"]
                                                       / timing["bf16"]["median_s_per_decode_step"]),
                    "note": "a batch runs until its longest answer ends; graded on time per batch, as predicted"}
    result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else None

    out = Path(args.cpu_smoke) if args.cpu_smoke else ROOT / "logs" / f"step2_checks_{result['run_id'] or 'norunid'}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                            if kk not in ("seconds", "sampled_tokens")})
                      for k, v in result.items()}, indent=1))
    for g in ("G1", "G2", "G3a", "G3b"):
        print(f"{g}: {'HELD' if result[g]['held'] else 'DID NOT HOLD'}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
