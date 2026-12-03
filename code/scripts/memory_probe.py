"""Item 13: does a rollout and a training update fit on the GPU with 5% of the card to spare, for the dense model or
the MoE, with or without the memory savings? (Lab notebook 2026-11-24, "Plan: item 13", with the amendments
approved after its independent review.)

It builds what the trainer holds (rl/minimind_gspo.py: the policy, the fp32 reference model, and AdamW with its state)
and runs the trainer's two phases:
  rollout  one batch of --prompts x --generations answers, sampled on-policy (temperature 1, no truncation, fp32) with
           our engine (rl/rollout.py) and with expert capture for the MoE, up to --gen_len new tokens, as every
           training step does. Rollout memory grows with the number of generation steps, so a rollout counts only if
           its longest answer reached --gen_len. Otherwise it is repeated with the next seed, up to 3 attempts.
  update   for each mini-batch size in --rows: the old and reference log-probs (no gradients), then the training
           forward, GSPO loss, backward, gradient clip and AdamW step. The order is the trainer's: the gradients are
           set to None after the forward, just before the backward. The mini-batch is synthetic, and every answer in
           it has the full --gen_len tokens, so it is the largest mini-batch of that size the trainer can produce.

Order:
  1. warm-up: one update on the smallest size (it creates the gradients and AdamW's state) and a 2-token rollout (it
     loads the generation kernels);
  2. on the GPU, cap PyTorch's allocator (torch.cuda.set_per_process_memory_fraction) at what is free then minus 5%
     of the card, so that "it ran" means "it ran with 5% of the card to spare";
  3. a rollout;
  4. the updates, smallest size first;
  5. a rollout again.
The cap counts what PyTorch reserves. When an allocation does not fit under it, PyTorch empties its cache and retries
before it raises out-of-memory, as it does against the card's real limit.

Each phase records:
- whether it ran out of memory;
- its peak allocated and reserved memory;
- the free, reserved and allocated memory at its end;
- the number of checkpointed block forwards;
- its time.
An out-of-memory error (PyTorch's, or the driver's "out of memory" / "CUBLAS_STATUS_ALLOC_FAILED") is recorded, the
gradients it left are dropped, and it ends the update sizes. The rollout after the updates is still run. Any other
error is recorded and ends the probe with exit status 1. The results file is rewritten after every phase.
The savings are the trainer's: --free_grads (gradients set to None right after every optimizer step) and
--grad_checkpoint, plus PYTORCH_CUDA_ALLOC_CONF from the caller.

Usage (from MyModel/code; on the GPU, with nothing else running):
  ../.venv/bin/python -u scripts/memory_probe.py --use_moe 1 --free_grads --grad_checkpoint --out ../logs/x.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

from rl.gspo import gspo_loss  # noqa: E402
from rl.memory import checkpoint_calls, checkpointed_blocks, enable_block_checkpointing  # noqa: E402
from rl.minimind_gspo import load_tiers, token_logps  # noqa: E402
from rl.rollout import ON_POLICY, generate  # noqa: E402

MIB = 2 ** 20
HEADROOM = 0.05          # of the card, kept free by the cap (the plan's decision rule)
ROLLOUT_ATTEMPTS = 3
OOM_MARKERS = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED")


def questions(n: int, seed: int) -> list[str]:
    """n warm-up questions after a fixed shuffle (for memory, what matters is their length)."""
    items = load_tiers(["warmup"])["warmup"]
    random.Random(seed).shuffle(items)
    return [it.question for it in items[:n]]


def encode(tokenizer, qs: list[str], device: str):
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True, open_thinking=False) for q in qs]
    return tokenizer(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False,
                     return_token_type_ids=False).to(device)


def synthetic_minibatch(prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, rows: int, generations: int,
                        gen_len: int, vocab: int, special: list[int], seed: int):
    """A mini-batch of `rows` answers in the trainer's layout: groups of `generations` answers, each group on one prompt
    (cycling through the prompts), every answer gen_len tokens drawn from the non-special tokens.
    Returns outputs, full_mask, logp_pos, mask and the advantages (+1 and -1 alternating)."""
    device = prompt_ids.device
    groups = -(-rows // generations)
    idx = torch.arange(groups, device=device).remainder(prompt_ids.size(0)).repeat_interleave(generations)[:rows]
    prompt, pmask = prompt_ids[idx], prompt_mask[idx]
    allowed = torch.tensor(sorted(set(range(vocab)) - set(special)))
    pick = torch.randint(len(allowed), (rows, gen_len), generator=torch.Generator().manual_seed(seed))
    answers = allowed[pick].to(device)
    outputs = torch.cat([prompt, answers], 1)
    full_mask = torch.cat([pmask, torch.ones_like(answers)], 1)
    logp_pos = (prompt.size(1) - 1 + torch.arange(gen_len, device=device)).unsqueeze(0).expand(rows, -1)
    mask = torch.ones(rows, gen_len, device=device)
    adv = torch.tensor([1.0, -1.0], device=device).repeat(-(-rows // 2))[:rows]
    return outputs, full_mask, logp_pos, mask, adv


def update(model, ref_model, optimizer, data, args, lp_ctx) -> float:
    """One training update in the trainer's order (rl/minimind_gspo.py, the mini-batch loop)."""
    outputs, full_mask, logp_pos, mask, adv = data
    with torch.no_grad(), lp_ctx:
        old = token_logps(model, outputs, full_mask, logp_pos)
        ref = token_logps(ref_model, outputs, full_mask, logp_pos)
    with lp_ctx:
        new = token_logps(model, outputs, full_mask, logp_pos)
    loss, _ = gspo_loss(new, old, adv, mask, eps_low=args.eps_low, eps_high=args.eps_high, ref_logp=ref,
                        beta=args.beta)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()
    if args.free_grads:
        optimizer.zero_grad(set_to_none=True)
    return float(loss)


def is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.cuda.OutOfMemoryError) or (
        isinstance(err, RuntimeError) and any(m in str(err) for m in OOM_MARKERS))


class Failed(Exception):
    """An error other than out-of-memory: the probe stops."""


def measure(name: str, fn, device: str, model, optimizer) -> dict:
    """Run fn and record the phase (see the module docstring). Raises Failed on an error other than out-of-memory."""
    record: dict = {"phase": name}
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        record["start_allocated_mib"] = round(torch.cuda.memory_allocated() / MIB)
    calls0, t = checkpoint_calls(model), time.time()
    try:
        record["value"] = fn()
        if cuda:
            torch.cuda.synchronize()
        record["oom"] = False
    except Exception as err:  # noqa: BLE001 - every error is recorded; only out-of-memory lets the probe go on
        record.update(oom=is_oom(err), error=f"{type(err).__name__}: {str(err).splitlines()[0][:300]}")
        if not record["oom"]:
            record["seconds"] = round(time.time() - t, 2)
            raise Failed(record) from err
    record["seconds"] = round(time.time() - t, 2)
    record["checkpointed_forwards"] = checkpoint_calls(model) - calls0
    if record["oom"]:
        optimizer.zero_grad(set_to_none=True)   # a failed update leaves partial gradients behind
        gc.collect()
    if cuda:
        record.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated() / MIB),
                      peak_reserved_mib=round(torch.cuda.max_memory_reserved() / MIB))
        if record["oom"]:
            torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        record.update(end_free_mib=round(free / MIB), end_reserved_mib=round(torch.cuda.memory_reserved() / MIB),
                      end_allocated_mib=round(torch.cuda.memory_allocated() / MIB))
    return record


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--from_weight", default="full_sft", help="MiniMind's out/<name>_<hidden>[_moe].pth, or 'none'")
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--num_hidden_layers", type=int, default=8)
    p.add_argument("--use_moe", type=int, default=0)
    p.add_argument("--prompts", type=int, default=16)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--gen_len", type=int, default=256)
    p.add_argument("--rows", default="8,16,24,32", help="mini-batch sizes (answers), measured smallest first")
    p.add_argument("--free_grads", action="store_true")
    p.add_argument("--grad_checkpoint", action="store_true")
    p.add_argument("--learning_rate", type=float, default=1e-7)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--eps_low", type=float, default=3e-4)
    p.add_argument("--eps_high", type=float, default=4e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--deterministic", default="on", choices=["off", "on"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", required=True, help="JSON file for the results (rewritten after every phase)")
    args = p.parse_args(argv)
    sizes = sorted({int(r) for r in args.rows.split(",")})
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.deterministic == "on":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before any GPU work, as in the trainer
        torch.use_deterministic_algorithms(True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    def git(*cmd: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    result: dict = {"probe": "item13_memory", "args": vars(args), "git_commit": git("rev-parse", "--short", "HEAD"),
                    "git_dirty": bool(git("status", "--porcelain", "--", "code")), "torch": torch.__version__,
                    "device": device, "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                    "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "phases": []}

    def save() -> None:
        out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    if device == "cuda":
        torch.zeros(1, device=device)  # creates the CUDA context, which the allocator's budget excludes
        free, total = torch.cuda.mem_get_info()
        result.update(gpu=torch.cuda.get_device_name(0), free_at_start_mib=round(free / MIB),
                      total_mib=round(total / MIB))
    qs = questions(args.prompts, args.seed)
    cwd = os.getcwd()
    os.chdir(MINIMIND / "trainer")  # MiniMind resolves ../model (tokenizer) and ../out (weights) from here
    try:
        from model.model_minimind import MiniMindConfig
        from trainer.trainer_utils import init_model, setup_seed

        setup_seed(args.seed)
        config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                                max_seq_len=512 + args.gen_len, use_moe=bool(args.use_moe))
        model, tokenizer = init_model(config, args.from_weight, device=device)
        ref_model, _ = init_model(config, args.from_weight, device=device)
    finally:
        os.chdir(cwd)
    ref_model.eval().requires_grad_(False)
    model.eval()  # as in the trainer: one mode for every forward (dropout is 0)
    if args.grad_checkpoint:
        enable_block_checkpointing(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    lp_ctx = torch.autocast(device, enabled=False)  # fp32 scoring and generation, as in steps 2 and 3
    enc = encode(tokenizer, qs, device)
    special = sorted(set(tokenizer.all_special_ids))
    result.update(params=sum(p.numel() for p in model.parameters()), checkpointed_blocks=checkpointed_blocks(model),
                  model_training=model.training, capture_experts=bool(args.use_moe),
                  prompt_tokens=int(enc["input_ids"].size(1)))

    def minibatch(rows: int):
        return synthetic_minibatch(enc["input_ids"], enc["attention_mask"], rows, args.generations, args.gen_len,
                                   config.vocab_size, special, args.seed + rows)

    def rollout(max_new: int, attempts: int) -> dict:
        tries = []
        for attempt in range(attempts):
            torch.manual_seed(args.seed + 1000 * (attempt + 1))
            ro = generate(model, tokenizer, enc["input_ids"], enc["attention_mask"], args.generations, max_new,
                          ON_POLICY, autocast_ctx=lp_ctx, capture_experts=bool(args.use_moe))
            lengths = ro.sampled.sum(dim=1)
            tries.append(int(lengths.max()))
            experts = getattr(ro, "expert_ids", None) is not None
            del ro
            if tries[-1] >= max_new:
                break
        return {"answers": args.prompts * args.generations, "longest_answer": max(tries), "attempts": len(tries),
                "reached_cap": max(tries) >= max_new, "expert_ids": experts}

    def run(name: str, fn) -> dict:
        record = measure(name, fn, device, model, optimizer)
        result["phases"].append(record)
        save()
        return record

    status = 0
    try:
        warm = run(f"warmup_update_{sizes[0]}",
                   lambda: update(model, ref_model, optimizer, minibatch(sizes[0]), args, lp_ctx))
        if not warm["oom"]:
            run("warmup_rollout", lambda: rollout(2, 1))
            if device == "cuda":
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
                cap = torch.cuda.memory_reserved() + free - HEADROOM * total
                device_total = torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction(max(cap, 0) / device_total)
                result.update(cap_mib=round(cap / MIB), cap_fraction=cap / device_total,
                              device_total_mib=round(device_total / MIB),
                              static_allocated_mib=round(torch.cuda.memory_allocated() / MIB))
                save()
            run("rollout", lambda: rollout(args.gen_len, ROLLOUT_ATTEMPTS))
            for rows in sizes:
                record = run(f"update_{rows}",
                             lambda rows=rows: update(model, ref_model, optimizer, minibatch(rows), args, lp_ctx))
                record.update(rows=rows, tokens_per_row=int(enc["input_ids"].size(1)) + args.gen_len)
                save()
                if record["oom"]:
                    break
            run("rollout_after_updates", lambda: rollout(args.gen_len, ROLLOUT_ATTEMPTS))
    except Failed as failed:
        result["phases"].append(failed.args[0])
        result["failed"] = True
        status = 1
    save()
    for ph in result["phases"]:
        mem = (f"allocated {ph.get('peak_allocated_mib')} MiB, reserved {ph.get('peak_reserved_mib')} MiB"
               if device == "cuda" else "no GPU memory on the CPU")
        state = "ERROR" if "error" in ph and not ph.get("oom") else "OUT OF MEMORY" if ph.get("oom") else "ok"
        print(f"{ph['phase']:>22}: {state}, {mem}, {ph.get('seconds')} s")
    print("wrote", out)
    return status


if __name__ == "__main__":
    sys.exit(main())
