"""Analyse the GSPO learning-rate sweep (Run 2) against predictions P4 and P5.

P4: the clipped-token fraction on LATER mini-batches (the first one always has ratio exactly 1) falls as the LR falls.
    Per step the log averages over all mini-batches, so later = logged * updates / (updates - 1) when updates >= 2.
P5: KL against the reference, measured before each step's first update, grows roughly with LR^2 at equal update counts.
P6 (added while the run was going, after reading the Microsoft AI RL-infrastructure article and before looking at this
    column): the staleness-0 sampler-scorer gap (rollout engine's full-batch fp32 scoring vs our per-mini-batch fp32
    scoring, same weights) does not grow within these 60 steps: second-half mean / first-half mean in [0.5, 2] at every
    LR, and the LRs differ by less than 2x. MAI saw the gap grow over thousands of bf16/MXFP8 steps; with fp32 on both
    sides and LR <= 1e-6 for 60 steps there should be nothing for optimization to amplify.

Usage (from MyModel/code):  python3 scripts/analyze_lr_sweep.py 1e-7 3e-7 1e-6
"""
import csv
import json
import sys
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "logs"


def kl_at(rows, target_updates):
    """KL before the first update of the first step that starts with at least target_updates updates done."""
    done = 0
    for r in rows:
        if r["updates"] and done >= target_updates:
            return r["first_minibatch_kl"], done
        done += r["updates"]
    return None, done


def main(lrs):
    print(f"{'lr':>6} | updates | multi-mb steps | later-mb clipped | later-mb max |ratio-1| | KL@10 upd | KL@20 upd | "
          f"KL@40 upd | solve first20 / last20 | s/step | GPU MiB")
    results, p6 = {}, []
    for lr in lrs:
        rows = [json.loads(l) for l in open(LOGS / f"minimind_gspo_lr_sweep_{lr}.jsonl") if '"step"' in l]
        multi = [r for r in rows if r["updates"] >= 2]
        later_clip = [r["clipped_token_fraction"] * r["updates"] / (r["updates"] - 1) for r in multi]
        # ratio_min / ratio_max are averaged over all mini-batches, including the first (exactly 1), so the later
        # mini-batches' deviation is the logged one times u / (u - 1), as for the clipped fraction (fixed 2026-11-23).
        later_dev = [max(r["ratio_max"] - 1, 1 - r["ratio_min"]) * r["updates"] / (r["updates"] - 1) for r in multi]
        kls = {n: kl_at(rows, n) for n in (10, 20, 40)}
        solve = lambda rs: sum(r["solve_rate"] for r in rs) / len(rs)
        gpu = list(csv.reader(open(LOGS / f"minimind_gspo_lr_sweep_{lr}_gpu.csv")))[1:]
        peak = max(float(x[1].split()[0]) for x in gpu) if gpu else float("nan")
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        fmt = lambda kv: f"{kv[0]:.2e}" if kv[0] is not None else f"n/a({kv[1]})"
        print(f"{lr:>6} | {sum(r['updates'] for r in rows):>7} | {len(multi):>14} | {mean(later_clip):>16.3f} | "
              f"{mean(later_dev):>20.2e} | {fmt(kls[10]):>9} | {fmt(kls[20]):>9} | {fmt(kls[40]):>9} | "
              f"{solve(rows[:20]):.3f} / {solve(rows[-20:]):.3f}     | {mean([r['seconds'] for r in rows]):>6.2f} | {peak:.0f}")
        results[lr] = kls
        gaps = [r["rollout_vs_train_logp_gap"] for r in rows if r.get("rollout_vs_train_logp_gap") is not None]
        p6.append((lr, len(gaps), mean(gaps[:len(gaps) // 2]), mean(gaps[len(gaps) // 2:]), max(gaps, default=float("nan"))))
    for lr, n, first, second, worst in p6:
        ratio = f"{second / first:.2f}" if first and first == first else "n/a"
        print(f"P6 {lr}: staleness-0 sampler-scorer gap, first half {first:.2e} vs second half {second:.2e} nats/token "
              f"(ratio {ratio}, max {worst:.2e}, {n} measured steps)")
    base = lrs[0]
    for lr in lrs[1:]:
        for n in (10, 20, 40):
            a, b = results[lr][n][0], results[base][n][0]
            if a is not None and b:
                print(f"P5 KL ratio at {n} updates, lr {lr} vs {base}: {a / b:.1f}x "
                      f"(LR ratio {float(lr) / float(base):.0f}x, so LR^2 predicts {(float(lr) / float(base)) ** 2:.0f}x)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["1e-7", "3e-7", "1e-6"])
