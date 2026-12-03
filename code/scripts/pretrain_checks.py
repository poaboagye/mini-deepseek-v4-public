"""Spec section 7's checks after pretraining, from the main run's log (RUNBOOK B2). Usage: python3 pretrain_checks.py pretrain.log [STEPS]

CHECK 1: the validation loss at the last evaluation is below the one 500 steps earlier, and the 50-step mean training
         loss is lower at the end than 500 steps before.
CHECK 2: no NaN (Megatron's count), and no loss spike that did not recover (a step more than 50% above the mean of the
         20 before it, after step 100, whose next 20 steps do not come back within 10% of that mean).
CHECK 3: the run ended by its schedule (the last iteration = STEPS) or by the safety net (--exit-duration-in-mins).
"""
import re
import sys
from pathlib import Path
from statistics import mean

ITER = re.compile(r"iteration +(\d+)/ *(\d+) .*?lm loss: ([\d.E+-]+).*?number of skipped iterations: +(\d+) .*?"
                  r"number of nan iterations: +(\d+)")
VAL = re.compile(r"validation loss at iteration +(\d+) \| lm loss value: ([\d.E+-]+)")


def main(argv: list[str]) -> int:
    text = Path(argv[1]).read_text(encoding="utf-8", errors="replace")
    rows = {int(m[1]): (int(m[2]), float(m[3]), int(m[4]), int(m[5])) for m in ITER.finditer(text)}
    vals = {int(m[1]): float(m[2]) for m in VAL.finditer(text)}
    steps = int(argv[2]) if len(argv) > 2 else max(v[0] for v in rows.values())
    last = max(rows)
    loss = {i: r[1] for i, r in rows.items()}
    ok = True

    v_last = max(vals)
    v_then = max((i for i in vals if i <= v_last - 500), default=None)
    end_mean = mean(loss[i] for i in range(last - 49, last + 1) if i in loss)
    then_mean = mean(loss[i] for i in range(last - 549, last - 499) if i in loss)
    c1 = v_then is not None and vals[v_last] < vals[v_then] and end_mean < then_mean
    ok &= c1
    print(f"CHECK 1 {'PASS' if c1 else 'FAIL'}: validation {vals[v_last]:.4f} at step {v_last} against "
          f"{vals.get(v_then, float('nan')):.4f} at step {v_then}; training loss, mean of the last 50 steps "
          f"{end_mean:.4f} against {then_mean:.4f} 500 steps before")

    nan = max(r[3] for r in rows.values())
    skipped = max(r[2] for r in rows.values())
    spikes, unrecovered = [], []
    for i in sorted(loss):
        if i <= 100:
            continue
        prev = [loss[j] for j in range(i - 20, i) if j in loss]
        if len(prev) < 20 or loss[i] <= 1.5 * mean(prev):
            continue
        spikes.append(i)
        nxt = [loss[j] for j in range(i + 1, i + 21) if j in loss]
        if not nxt or min(nxt) > 1.1 * mean(prev):
            unrecovered.append(i)
    c2 = nan == 0 and not unrecovered
    ok &= c2
    print(f"CHECK 2 {'PASS' if c2 else 'FAIL'}: NaN iterations {nan}, skipped {skipped}; spikes after step 100 "
          f"(> 1.5x the 20-step mean) {spikes or 'none'}; unrecovered {unrecovered or 'none'}")

    ended_by_schedule = last == steps
    exit_line = "exiting program after" in text or "exiting program at iteration" in text
    print(f"CHECK 3 {'schedule' if ended_by_schedule else 'SAFETY NET or early stop'}: last iteration {last} of "
          f"{steps}; Megatron's exit line {'found' if exit_line else 'not found'}")
    print(f"validation by step: " + ", ".join(f"{i}: {v:.3f}" for i, v in sorted(vals.items())))
    print("ALL PASS" if ok and ended_by_schedule else "SEE ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
