"""Descriptive W&B names for the main run's runs (decided 2026-11-26): each run is created under its folder name
(--wandb-exp-name "$RUN_NAME"); this renames those created after the 8 x H100 pod started (14:41 UTC) whose name is
still a folder name below, and prints each change. Idempotent; it never touches the rehearsal's runs (r_*, earlier).
Usage: python3 wandb_names.py [--dry-run]
"""
import re
import sys

import wandb

MAP = {
    "dense": "B1 dense baseline (no experts)",
    "dense_nfs_stall": "B1 dense baseline, stopped: storage stall",
    "forced_even": "B1 MoE forced-even routing (speed ceiling)",
    "aux": "B1 MoE aux-loss router",
    "aux_loss": "B1 MoE aux-loss router",
    "v4router_bias1e2": "B1 MoE V4 router, bias rate 1e-2 (fix test)",
    "v4_qb": "B1 MoE V4 scores, quantile balancing",
    "v4router": "B1 MoE V4 router (nsys trace)",
    "nvlink_off": "B1 MoE V4 router, NVLink off",
    "overlap": "B1 MoE V4 router, comm overlap",
    "pretrain": "B2 main pretraining (V4 scores + quantile balancing, 2.6B tokens)",
    "export_pretrain": "B2 weights export: pretrained",
    "lm_pretrain": "B3 held-out perplexity: pretrained",
    "rogue": "B3 rogue-expert check",
    "sft": "B4 SFT",
    "lm_sft": "B4 held-out perplexity: SFT",
    "gspo": "B5 GSPO main run",
    "gspo_end": "B5 GSPO end-of-run routing",
    "lm_gspo": "B5 held-out perplexity: GSPO",
    "serve_concurrent": "B6 serving: 512 requests at once",
    "serve_batch1": "B6 serving: one request at a time",
    "serve_concurrent_1": "B6 serving: a single request",
    "distill_ce": "B6 distillation: CE student",
    "distill_kd": "B6 distillation: KD student",
    "distill_eval_ce": "B6 distillation eval: CE student",
    "distill_eval_kd": "B6 distillation eval: KD student",
    "distill_eval_teacher": "B6 distillation eval: teacher",
    "qat_ptq": "B6 QAT: PTQ 4-bit",
    "qat_qad": "B6 QAT: QAD 4-bit",
    "qat_eval_bf16": "B6 QAT eval: bf16",
    "qat_eval_ptq": "B6 QAT eval: PTQ 4-bit",
    "qat_eval_qad": "B6 QAT eval: QAD 4-bit",
    "export_gspo": "B7 weights export: GSPO",
}
PATTERNS = [
    (re.compile(r"^sft_epoch_(\d+)$"), r"B4 SFT format check: step \1"),
    (re.compile(r"^cal_(.+)$"), r"B5 GSPO calibration: lr \1"),
    (re.compile(r"^eval_base_(.+)$"), r"B3 eval before SFT: \1"),
    (re.compile(r"^eval_sft_(.+)$"), r"B4 eval after SFT: \1"),
    (re.compile(r"^eval_gspo_(.+)$"), r"B5 eval after GSPO: \1"),
]
SINCE = "2026-11-26T14:41:00"


def new_name(name: str) -> str | None:
    if name in MAP:
        return MAP[name]
    for pattern, repl in PATTERNS:
        if pattern.match(name):
            return pattern.sub(repl, name)
    return None


def main(argv: list[str]) -> int:
    api = wandb.Api()
    for run in api.runs(f"{api.default_entity}/mini-deepseek-v4", filters={"createdAt": {"$gte": SINCE}}):
        name = new_name(run.name)
        if name and name != run.name:
            print(f"{run.id}  {run.name!r} -> {name!r}  ({run.state})", flush=True)
            if "--dry-run" not in argv:
                run.name = name
                run.update()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
