"""Held-out next-token loss of MiniMind models, for the MoE pipeline slices and the distillation arms (plan: lab notebook
2026-11-23 20:00, agreed 20:04). MiniMind's trainers report only training loss, and held-out loss is what the
comparisons need.

For each model: mean cross-entropy per scored token on a held-out slice (assistant tokens for SFT data, all non-pad
tokens for pretraining data), in fp32 with deterministic algorithms, plus one mean per sequence for paired comparisons.
For each teacher:student pair: mean per-token KL(teacher || student) at temperature 1 on the same tokens, from both
models' fp32 logits on the same batches; with --kl_temperature, also at other temperatures (T² · KL at T, MiniMind's
scale; added 2026-11-24 for the P7 check).

SFT data is put in one fixed form. MiniMind's SFTDataset adds a random system prompt to 20% of conversations and drops
empty think tags 80% of the time (dataset/lm_dataset.py:9-38); here no system prompt is added and empty think tags are
always dropped, so every model is scored on exactly the same tokens.

Paired comparisons (changes after the independent review of 2026-11-24):
  - Which sequences enter a comparison is decided from the labels, never from a model: a sequence with no scored token
    (its assistant turn cut off by truncation) is left out of every comparison, and the count is reported.
  - The primary interval resamples whole clusters (SFT: conversations that open with the same user prompt; pretraining:
    each document on its own), because conversations sharing a first prompt are not independent. The per-sequence
    interval is reported alongside.
  - With --train_data, every comparison is repeated on the "novel" conversations, whose first prompt never opens a
    conversation in the training slice.
Weights are loaded strictly (MiniMind's init_model uses strict=False, which would skip a mismatched key silently) and
with weights_only=True (they include downloaded files). The results record the commit, device, versions, run id and the
sha256 of the data and of every weight file. The script refuses to fall back to the CPU unless --allow_cpu is given.

  --model NAME=HxL[moe]:PATH            a .pth state dict (MiniMind saves fp16), e.g. student=512x8:out/x_512.pth
  --model NAME=HxL[moe]:resume:PATH     the 'model' entry of a MiniMind resume checkpoint (fp32)
  --pair TEACHER:STUDENT                KL(teacher || student)
  --compare A:B                         CE of A minus B, paired over sequences (10,000 resamples, seed 0)
Paths for weights and data are relative to code/third_party/minimind/; --out is relative to the repository root.
Run from code/:  ../.venv/bin/python scripts/eval_heldout.py ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; must precede any GPU work

import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

from rl.stats import cluster_paired_ci, paired_ci  # noqa: E402


def first_user_prompt(conversations) -> str:
    """The first user message of a conversation, used to cluster conversations that open the same way."""
    for message in conversations:
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""


def training_first_prompts(path: Path) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {first_user_prompt(json.loads(line)["conversations"]) for line in f if line.strip()}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scored_positions(labels: torch.Tensor) -> int:
    """Next-token positions that are scored in one sequence (labels [T], -100 = not scored)."""
    return int((labels[1:] != -100).sum())


def paired(per_seq: dict[str, list], a: str, b: str, keep: list[int], clusters: list) -> dict:
    """A minus B over the kept sequences: the cluster interval (primary) and the per-sequence interval."""
    diffs = [per_seq[a][i] - per_seq[b][i] for i in keep]
    return {"cluster": cluster_paired_ci(diffs, [clusters[i] for i in keep], resamples=10_000, seed=0),
            "per_sequence": paired_ci(diffs, resamples=10_000, seed=0)}


def provenance(args: argparse.Namespace, device: str) -> dict:
    def git(*cmd: str) -> str:
        return subprocess.run(["git", "-C", str(CODE.parent), *cmd], capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "code")),
            "torch": torch.__version__, "cuda": torch.version.cuda, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "deterministic": torch.are_deterministic_algorithms_enabled(), "run_id": args.run_id, "argv": sys.argv[1:]}


def parse_model(spec: str) -> dict:
    name, rest = spec.split("=", 1)
    shape, source = rest.split(":", 1)
    moe = shape.endswith("moe")
    hidden, layers = (int(v) for v in shape.removesuffix("moe").split("x"))
    resume = source.startswith("resume:")
    return {"name": name, "hidden": hidden, "layers": layers, "moe": moe, "resume": resume,
            "path": source.removeprefix("resume:")}


def load_model(spec: dict, device: str) -> torch.nn.Module:
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=spec["hidden"], num_hidden_layers=spec["layers"],
                                               use_moe=spec["moe"]))
    state = torch.load(MINIMIND / spec["path"], map_location="cpu", weights_only=True)
    if spec["resume"]:
        state = state["model"]
    model.load_state_dict(state, strict=True)  # copies fp16 file values into the model's fp32 parameters
    return model.float().to(device).eval()


class FixedFormSFT:
    """MiniMind's SFT tokenization and assistant-token labels, without its random augmentations."""

    def __init__(self, path: str, tokenizer, max_length: int):
        from dataset.lm_dataset import SFTDataset, post_processing_chat
        self.base = SFTDataset(path, tokenizer, max_length=max_length)
        self.post = post_processing_chat

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        base = self.base
        conversations = base.samples[index]["conversations"]  # no random system prompt
        prompt = self.post(base.create_chat_prompt(conversations), remove_empty_think=True)
        input_ids = base.tokenizer(prompt).input_ids[:base.max_length]
        input_ids += [base.tokenizer.pad_token_id] * (base.max_length - len(input_ids))
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(base.generate_labels(input_ids), dtype=torch.long)

    def first_user_prompt(self, index: int) -> str:
        return first_user_prompt(self.base.samples[index]["conversations"])


def token_ce(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position next-token CE (zero where not scored) and the scored mask; logits [B, T, V], labels [B, T]."""
    shift_logits, shift_labels = logits[:, :-1].float(), labels[:, 1:]
    mask = shift_labels != -100
    ce = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                         ignore_index=-100, reduction="none").view_as(shift_labels)
    return ce * mask, mask


def token_kl(teacher_logits: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor,
             temperature: float = 1.0) -> torch.Tensor:
    """Per-position KL(teacher || student) over the next-token distributions, zero where not scored.

    At temperature T both logits are divided by T and the KL is multiplied by T², as in MiniMind's distillation loss
    (train_distillation.py:25-38), so a value at T = 1.5 is on the scale of its logged "distill" term. T = 1 is the
    plain KL."""
    t = F.log_softmax(teacher_logits[:, :-1].float() / temperature, dim=-1)
    s = F.log_softmax(student_logits[:, :-1].float() / temperature, dim=-1)
    return temperature ** 2 * (t.exp() * (t - s)).sum(-1) * mask


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--kind", choices=["sft", "pretrain"], required=True)
    p.add_argument("--max_length", type=int, required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--model", action="append", required=True)
    p.add_argument("--pair", action="append", default=[])
    p.add_argument("--compare", action="append", default=[])
    p.add_argument("--kl_temperature", action="append", type=float, default=None,
                   help="temperature for --pair KLs (repeatable; default 1). KL is multiplied by T², as in MiniMind")
    p.add_argument("--train_data", default="", help="SFT training slice; adds comparisons on novel first prompts")
    p.add_argument("--run_id", default="", help="written into the results; the analysis checks it")
    p.add_argument("--allow_cpu", action="store_true", help="run without a GPU (tests only)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        p.error("CUDA is not available; refusing to fall back to the CPU (use --allow_cpu for tests)")
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kl_temps = args.kl_temperature or [1.0]
    if any(temp <= 0 for temp in kl_temps):
        p.error("--kl_temperature must be positive")
    from transformers import AutoTokenizer
    from dataset.lm_dataset import PretrainDataset
    tokenizer = AutoTokenizer.from_pretrained(str(MINIMIND / "model"))
    data_path = MINIMIND / args.data
    data = (FixedFormSFT(str(data_path), tokenizer, args.max_length) if args.kind == "sft"
            else PretrainDataset(str(data_path), tokenizer, max_length=args.max_length))
    items = [data[i] for i in range(len(data))]
    batches = [(torch.stack([x for x, _ in items[s:s + args.batch_size]]),
                torch.stack([y for _, y in items[s:s + args.batch_size]])) for s in range(0, len(items), args.batch_size)]

    # Which sequences can be compared, and how they cluster: decided from the data, never from a model.
    scored = [scored_positions(y) for _, y in items]
    keep = [i for i, n in enumerate(scored) if n > 0]
    if args.kind == "sft":
        prompts = [data.first_user_prompt(i) for i in range(len(items))]
        cluster_of = {text: k for k, text in enumerate(dict.fromkeys(prompts))}
        clusters = [cluster_of[text] for text in prompts]
    else:
        prompts, clusters = None, list(range(len(items)))
    novel = []
    if args.train_data and args.kind == "sft":
        seen = training_first_prompts(MINIMIND / args.train_data)
        novel = [i for i in keep if prompts[i] not in seen]

    specs = {s["name"]: s for s in map(parse_model, args.model)}
    results: dict = {"data": args.data, "data_sha256": file_sha256(data_path), "kind": args.kind,
                     "max_length": args.max_length, "sequences": len(items), "compared_sequences": len(keep),
                     "sequences_without_scored_tokens": len(items) - len(keep),
                     "sequences_truncated": sum(int(x[-1]) != tokenizer.pad_token_id for x, _ in items),
                     "clusters": len(set(clusters[i] for i in keep)), "novel_sequences": len(novel),
                     "train_data": args.train_data, "provenance": provenance(args, device),
                     "kl_temperatures": kl_temps, "models": {}, "kl": {}, "compare": {}, "compare_novel": {},
                     "scored_tokens": scored, "cluster": clusters, "per_sequence_ce": {}}
    t0 = time.time()
    with torch.no_grad():
        for name, spec in specs.items():  # held-out CE, one model at a time
            model = load_model(spec, device)
            total, count, seq_means = 0.0, 0, []
            for input_ids, labels in batches:
                ce, mask = token_ce(model(input_ids.to(device)).logits, labels.to(device))
                total += float(ce.sum())
                count += int(mask.sum())
                seq_means += [float(s / n) if n else None for s, n in zip(ce.sum(1).tolist(), mask.sum(1).tolist())]
            results["models"][name] = {"ce_per_token": total / max(count, 1), "tokens": count,
                                       "weights": spec["path"], "sha256": file_sha256(MINIMIND / spec["path"]),
                                       "fp32_resume": spec["resume"], "moe": spec["moe"],
                                       "params": sum(q.numel() for q in model.parameters())}
            results["per_sequence_ce"][name] = seq_means
            del model
        for pair in args.pair:  # KL(teacher || student), both models loaded together, fp32 logits on the same batches
            t_name, s_name = pair.split(":")
            teacher, student = load_model(specs[t_name], device), load_model(specs[s_name], device)
            totals, count = {temp: 0.0 for temp in kl_temps}, 0
            for input_ids, labels in batches:
                input_ids, labels = input_ids.to(device), labels.to(device)
                mask = labels[:, 1:] != -100
                t_logits, s_logits = teacher(input_ids).logits, student(input_ids).logits
                for temp in kl_temps:
                    totals[temp] += float(token_kl(t_logits, s_logits, mask, temp).sum())
                count += int(mask.sum())
            for temp in kl_temps:  # the T = 1 key is unchanged from step 1
                key = f"{t_name} || {s_name}" + ("" if temp == 1.0 else f" @T={temp:g}")
                results["kl"][key] = totals[temp] / max(count, 1)
            del teacher, student
    per_seq = results["per_sequence_ce"]
    for a, b in (x.split(":") for x in args.compare):
        results["compare"][f"{a} - {b}"] = paired(per_seq, a, b, keep, clusters)
        if novel:
            results["compare_novel"][f"{a} - {b}"] = paired(per_seq, a, b, novel, clusters)
    results["seconds"] = round(time.time() - t0, 1)
    (CODE.parent / args.out).write_text(json.dumps(results, indent=1))
    prov = results["provenance"]
    print(f"held-out {args.kind} ({args.data}, {len(items)} sequences, {len(keep)} compared, "
          f"{results['sequences_without_scored_tokens']} without scored tokens, {results['sequences_truncated']} "
          f"truncated, {results['clusters']} clusters, {len(novel)} novel; max length {args.max_length}; "
          f"{prov['device']} {prov['gpu'] or ''}; commit {prov['git_commit']} dirty={prov['git_dirty']}):")
    for name, r in results["models"].items():
        print(f"  {name:<22} CE {r['ce_per_token']:.4f} nats/token over {r['tokens']} tokens "
              f"({'fp32 resume' if r['fp32_resume'] else 'saved .pth'}; {r['params'] / 1e6:.1f}M params)")
    for key, value in results["kl"].items():
        print(f"  KL {key:<30} {value:.4f} nats/token")
    for label, table in (("all", results["compare"]), ("novel", results["compare_novel"])):
        for key, both in table.items():
            c, s = both["cluster"], both["per_sequence"]
            print(f"  [{label}] {key:<32} mean {c['mean']:+.4f}  cluster 95% [{c['boot_lo']:+.4f}, {c['boot_hi']:+.4f}]"
                  f" ({c['clusters']} clusters)  per-sequence 95% [{s['boot_lo']:+.4f}, {s['boot_hi']:+.4f}]")
    print(f"  ({results['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
