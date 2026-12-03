"""Item 13: checks M1-M3, the fit table, the decision rule and predictions Q1-Q4, fixed before the GPU run (lab
notebook 2026-11-24, "Plan: item 13", approved, with the amendments approved before the run and those from its
independent review).

Inputs in logs/, written by scripts/item13_checks.sh:
  M1  minimind_gspo_item13_m1_off.jsonl  the dense model, step 3's configuration (arm A, seed 0), 30 steps, savings off
      minimind_gspo_item13_m1_on.jsonl   the same with every saving on (--free_grads, --grad_checkpoint,
                                         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
      neutrality: the two must agree. Replay: m1_off must agree with step 3's minimind_gspo_step3_A_s0.jsonl over
      steps 1-30, including its step-0 evaluations, gate and probe lines.
      The savings-on run must show that checkpointing ran (8 checkpointed forwards per update) and use less memory.
  M2  item13_probe_<model>_<savings>.json (scripts/memory_probe.py) for model dense|moe and savings none|free|free_exp|all
  M3  minimind_gspo_item13_m3_a.jsonl and _b.jsonl  the MoE in the trainer, 10 steps, every saving on, twice
      minimind_gspo_item13_m3_c.jsonl  the same without checkpointing: compared with m3_a, checkpointing's
                                       neutrality on the MoE (untested if it runs out of memory)
"Agree" means every line equal, leaving out only:
- what measures time or memory: fields named "seconds" or ending in "_seconds", "_per_s" or "_mib", or holding
  "peak";
- the bookkeeping field "checkpointed_forwards";
- the machine-suspended alert.

The fit rule (the plan's decision rule, as amended after the review). The probe caps PyTorch's allocator at what was
free after its warm-up minus 5% of the card. A set of savings fits a mini-batch of R answers if, under that cap, none
of these ran out of memory:
- the first rollout;
- every update up to R answers;
- for R = 32, the rollout after the updates.
For the result to count, the probe file's header must match its name, the cap must have held (no phase reserved more
than the cap), and each of those rollouts must have reached 256 tokens.
Probe validity (fixed before the run): on the dense model without savings, the probe's allocated peaks must agree
within 5% with the trainer's own in step 3. That covers the full-length rollout, and the update whose largest
mini-batch has 8 or 16 answers (steps whose longest answer reached the cap). Otherwise the table decides nothing.
A prediction is graded only when the checks it rests on passed. Otherwise it is n/a.

Usage (from MyModel/code):  python3 scripts/analyze_item13.py [--out ../logs/item13_analysis.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
from analyze_onpolicy_sweep import CRASH_ALERTS  # noqa: E402

LOGS = CODE.parent / "logs"
STEP3_REPLAY = "step3_A_s0"
STEP3_RUNS = ("step3_A_s0", "step3_A_s1", "step3_A_s2")
M1_OFF, M1_ON = "item13_m1_off", "item13_m1_on"
M3_RUNS = ("item13_m3_a", "item13_m3_b")
M3_NO_CHECKPOINT = "item13_m3_c"
MODELS, SAVINGS = ("dense", "moe"), ("none", "free", "free_exp", "all")
EXPANDABLE = "expandable_segments:True"
SAVING_FLAGS = {"none": (False, False, None), "free": (True, False, None),    # free_grads, grad_checkpoint,
                "free_exp": (True, False, EXPANDABLE), "all": (True, True, EXPANDABLE)}   # PYTORCH_CUDA_ALLOC_CONF
PARAMS = {"dense": (60_000_000, 70_000_000), "moe": (190_000_000, 210_000_000)}
BLOCKS = 8
SIZES = (8, 16, 24, 32)
M1_STEPS, M3_STEPS, GEN_LEN = 30, 10, 256
PROBE_TOLERANCE = 0.05
BOOKKEEPING = {"checkpointed_forwards"}
VOLATILE_ALERTS = {"machine_suspended_during_step"}


def volatile(key: str) -> bool:
    return key == "seconds" or key.endswith(("_seconds", "_per_s", "_mib")) or "peak" in key or key in BOOKKEEPING


def clean(line: dict) -> dict:
    out = {k: v for k, v in line.items() if not volatile(k)}
    if "alerts" in out:
        out["alerts"] = [a for a in out["alerts"] if a not in VOLATILE_ALERTS]
    return out


def read(tag: str, logs: Path) -> list[dict] | None:
    path = logs / f"minimind_gspo_{tag}.jsonl"
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def keyed(lines: list[dict]) -> dict[tuple, dict]:
    """Every line but the header, under a key that does not depend on the order of the lines."""
    out: dict[tuple, dict] = {}
    seen: Counter = Counter()
    for line in lines:
        if line.get("run_header"):
            continue
        if "eval_step" in line:
            seen[("eval", line["eval_step"])] += 1
            key = ("eval", line["eval_step"], seen[("eval", line["eval_step"])])
        elif "gate" in line:
            key = ("gate", line["gate"])
        elif "probe_updates" in line:
            key = ("probe", line["probe_updates"])
        elif "step" in line:
            key = ("step", line["step"])
        else:
            seen["other"] += 1
            key = ("other", seen["other"])
        out[key] = clean(line)
    return out


def agree(a: dict[tuple, dict], b: dict[tuple, dict], keys: list[tuple]) -> dict:
    """Compare the lines under `keys`; a key missing on either side counts as a difference; no keys is no pass."""
    diffs = [k for k in keys if k not in a or k not in b or a[k] != b[k]]
    return {"compared": len(keys), "differ": len(diffs), "first_differences": [list(k) for k in diffs[:5]],
            "pass": bool(keys) and not diffs}


def steps_of(lines: list[dict]) -> list[dict]:
    return [r for r in lines if "step" in r and "eval_step" not in r and "gate" not in r and "probe_updates" not in r]


def peaks(lines: list[dict]) -> dict:
    s = steps_of(lines)
    top = lambda key: max((r.get(key) or 0) for r in s) if s else None
    return {"rollout_peak_mib": top("rollout_peak_mib"), "train_peak_mib": top("train_peak_mib"),
            "reserved_peak_mib": top("reserved_peak_mib"),
            "seconds_per_step": round(statistics.mean(r["seconds"] for r in s), 2) if s else None}


def checkpointing_ran(lines: list[dict]) -> bool:
    """Every step logged its checkpointed forwards, 8 per update, and at least one update happened."""
    s = steps_of(lines)
    return bool(s) and all(r.get("checkpointed_forwards") == BLOCKS * r.get("updates", -1) for r in s) \
        and sum(r.get("updates", 0) for r in s) > 0


def savings_header(header: dict, free: bool, ckpt: bool, alloc: str | None) -> bool:
    a = header.get("args", {})
    return (bool(a.get("free_grads")) == free and bool(a.get("grad_checkpoint")) == ckpt
            and header.get("cuda_alloc_conf") == alloc and header.get("alloc_conf") is None
            and header.get("checkpointed_blocks", 0) == (BLOCKS if ckpt else 0))


def check_m1(logs: Path) -> dict:
    off, on, ref = read(M1_OFF, logs), read(M1_ON, logs), read(STEP3_REPLAY, logs)
    if off is None or on is None:
        return {"available": False}
    h_off, h_on = off[0], on[0]
    headers = {
        "savings_off": savings_header(h_off, False, False, None),
        "savings_on": savings_header(h_on, True, True, EXPANDABLE),
        "clean_same_commit": h_off.get("git_dirty") is False and h_on.get("git_dirty") is False
        and bool(h_off.get("git_commit")) and h_off.get("git_commit") == h_on.get("git_commit"),
        "deterministic": bool(h_off.get("deterministic_algorithms")) and bool(h_on.get("deterministic_algorithms")),
        "dense": h_off.get("args", {}).get("use_moe") == 0 and h_on.get("args", {}).get("use_moe") == 0,
    }
    complete = len(steps_of(off)) == M1_STEPS and len(steps_of(on)) == M1_STEPS
    mem_off, mem_on = peaks(off), peaks(on)
    k_off, k_on = keyed(off), keyed(on)
    result = {"available": True, "complete": complete, "headers": headers, "headers_pass": all(headers.values()),
              "checkpointing_ran": checkpointing_ran(on),
              "memory_lower": complete and mem_on["train_peak_mib"] < mem_off["train_peak_mib"]
              and mem_on["rollout_peak_mib"] < mem_off["rollout_peak_mib"],
              "neutrality": agree(k_off, k_on, sorted(set(k_off) | set(k_on))),
              "memory": {"off": mem_off, "on": mem_on}}
    result["valid"] = complete and result["headers_pass"] and result["checkpointing_ran"] and result["memory_lower"]
    if ref is not None:
        k_ref = keyed(ref)
        # Every argument step 3's run had (the memory options did not exist then) must match, except these.
        skip = ("steps", "tag", "save_eval_answers", "save_eval_weights", "save_weight")
        same_config = all(h_off.get("args", {}).get(k) == v for k, v in ref[0].get("args", {}).items()
                          if k not in skip)
        keys = [k for k in k_ref if (k[0] == "step" and k[1] <= M1_STEPS) or k[0] == "gate"
                or (k[0] == "probe" and k_ref[k].get("at_step", 0) <= M1_STEPS) or (k[0] == "eval" and k[1] == 0)]
        result["replay"] = {**agree(k_ref, k_off, sorted(keys)), "same_configuration": same_config}
    return result


def step3_references(logs: Path) -> dict:
    """The trainer's own allocated peaks in step 3's dense runs, at full length (longest answer at the cap):
    the largest rollout peak, and the median training peak of steps whose largest mini-batch had 8 or 16 answers."""
    roll, by_rows = [], {8: [], 16: []}
    for tag in STEP3_RUNS:
        lines = read(tag, logs)
        if lines is None:
            continue
        for r in steps_of(lines):
            if r.get("response_len_max") != GEN_LEN:
                continue
            roll.append(r["rollout_peak_mib"])
            rows = max((mb["rows"] for mb in r.get("minibatches") or []), default=0)
            if rows in by_rows:
                by_rows[rows].append(r["train_peak_mib"])
    return {"rollout": max(roll) if roll else None,
            **{f"update_{n}": statistics.median(v) if v else None for n, v in by_rows.items()}}


def load_probe(model: str, savings: str, logs: Path) -> dict | None:
    path = logs / f"item13_probe_{model}_{savings}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def phase(probe: dict, name: str) -> dict | None:
    return next((p for p in probe.get("phases", []) if p["phase"] == name), None)


def probe_header(probe: dict, model: str, savings: str, commit: str | None) -> dict:
    """Does the probe file say what its name says, run as planned?"""
    a = probe.get("args", {})
    free, ckpt, alloc = SAVING_FLAGS[savings]
    lo, hi = PARAMS[model]
    rows = sorted(int(r) for r in str(a.get("rows", "")).split(",") if r.strip())
    checks = {
        "model": a.get("use_moe") == (1 if model == "moe" else 0) and lo <= (probe.get("params") or 0) <= hi
        and probe.get("capture_experts") == (model == "moe")
        and all((p.get("value") or {}).get("expert_ids", model == "moe") == (model == "moe")
                for p in probe.get("phases", []) if p["phase"] in ("rollout", "rollout_after_updates")),
        "savings": bool(a.get("free_grads")) == free and bool(a.get("grad_checkpoint")) == ckpt
        and probe.get("cuda_alloc_conf") == alloc and probe.get("alloc_conf") is None
        and probe.get("checkpointed_blocks") == (BLOCKS if ckpt else 0),
        "setup": probe.get("device") == "cuda" and probe.get("deterministic_algorithms") is True
        and probe.get("model_training") is False and a.get("gen_len") == GEN_LEN and a.get("prompts") == 16
        and a.get("generations") == 8 and rows == list(SIZES) and a.get("from_weight") == "full_sft",
        "clean_commit": probe.get("git_dirty") is False and bool(probe.get("git_commit"))
        and (commit is None or probe.get("git_commit") == commit),
        "no_failure": not probe.get("failed"),
    }
    return {**checks, "pass": all(checks.values())}


def cap_held(probe: dict) -> bool:
    """The cap was set and no phase after it reserved more than the cap."""
    cap = probe.get("cap_mib")
    if cap is None:
        return False
    capped = [p for p in probe.get("phases", []) if not p["phase"].startswith("warmup")]
    return bool(capped) and all((p.get("peak_reserved_mib") or 0) <= cap for p in capped)


def full_length(record: dict | None) -> bool:
    return bool(record) and not record["oom"] and bool((record.get("value") or {}).get("reached_cap"))


def fits(probe: dict | None, rows: int) -> bool | None:
    """The fit rule for a mini-batch of `rows` answers (module docstring); None without the probe."""
    if probe is None:
        return None
    phases = probe.get("phases", [])
    if not phases or phases[0]["oom"] or not cap_held(probe):
        return False
    first, target = phase(probe, "rollout"), phase(probe, f"update_{rows}")
    smaller = [p for p in phases if p.get("rows") is not None and p["rows"] < rows]
    if not full_length(first) or target is None or target["oom"] or any(p["oom"] for p in smaller):
        return False
    if rows == max(SIZES) and not full_length(phase(probe, "rollout_after_updates")):
        return False
    return True


def table(logs: Path, commit: str | None) -> dict:
    rows = {}
    for model in MODELS:
        for savings in SAVINGS:
            probe = load_probe(model, savings, logs)
            if probe is None:
                rows[f"{model}_{savings}"] = None
                continue
            rollouts = [p for p in probe.get("phases", []) if p["phase"] in ("rollout", "rollout_after_updates")]
            ups = {str(n): phase(probe, f"update_{n}") for n in SIZES}
            header = probe_header(probe, model, savings, commit)
            fit = {str(n): bool(header["pass"]) and bool(fits(probe, n)) for n in SIZES}
            first = phase(probe, "rollout")
            warmup_oom = bool(probe.get("phases")) and probe["phases"][0]["oom"]
            rows[f"{model}_{savings}"] = {
                # out of memory in the warm-up is a result (it does not fit), and then no cap was ever set
                "header": header, "valid": header["pass"] and (warmup_oom or cap_held(probe)),
                "free_at_start_mib": probe.get("free_at_start_mib"), "cap_mib": probe.get("cap_mib"),
                "static_allocated_mib": probe.get("static_allocated_mib"),
                "warmup_oom": warmup_oom,
                "first_rollout": None if first is None else
                {k: first.get(k) for k in ("oom", "peak_allocated_mib", "peak_reserved_mib", "value")},
                "any_rollout_oom": any(p["oom"] for p in rollouts),
                "updates": {n: None if u is None else {k: u.get(k) for k in ("oom", "peak_allocated_mib",
                                                                              "peak_reserved_mib",
                                                                              "checkpointed_forwards")}
                            for n, u in ups.items()},
                "fits": fit,
                "largest_fitting": max((n for n in SIZES if fit[str(n)]), default=0),
            }
    return rows


def probe_validity(logs: Path, fit: dict) -> dict:
    probe, refs = load_probe("dense", "none", logs), step3_references(logs)
    row = fit.get("dense_none")
    if probe is None or row is None or any(v is None for v in refs.values()):
        return {"available": False, "references": refs, "pass": False}
    first = phase(probe, "rollout") or {}
    values = {"rollout": first.get("peak_allocated_mib"),
              "update_8": (phase(probe, "update_8") or {}).get("peak_allocated_mib"),
              "update_16": (phase(probe, "update_16") or {}).get("peak_allocated_mib")}
    within = {k: values[k] is not None and abs(values[k] - refs[k]) <= PROBE_TOLERANCE * refs[k] for k in refs}
    return {"available": True, "references": refs, "probe": values, "within_5pct": within,
            "rollout_reached_cap": full_length(phase(probe, "rollout")), "header_valid": row["valid"],
            "pass": row["valid"] and full_length(phase(probe, "rollout")) and all(within.values())}


def check_m3_run(lines: list[dict], ckpt: bool) -> dict:
    h, s = lines[0], steps_of(lines)
    a = h.get("args", {})
    checks = {
        "moe": a.get("use_moe") == 1 and PARAMS["moe"][0] <= (h.get("params") or 0) <= PARAMS["moe"][1],
        "savings": savings_header(h, True, ckpt, EXPANDABLE),
        "clean": h.get("git_dirty") is False, "reference_equal": h.get("policy_vs_ref_max_abs_diff") == 0.0,
        "deterministic": bool(h.get("deterministic_algorithms")),
        "complete": len(s) == M3_STEPS,
        "no_crash_alert": bool(s) and not any(al in r["alerts"] for r in s for al in CRASH_ALERTS),
        "expert_load_every_step": bool(s) and all(r.get("expert_load") for r in s),
    }
    if ckpt:
        checks["checkpointing_ran"] = checkpointing_ran(lines)
    return {**checks, "pass": all(checks.values())}


def check_m3(logs: Path) -> dict:
    runs = [read(tag, logs) for tag in M3_RUNS]
    if any(r is None for r in runs):
        return {"available": False, "pass": False}
    per_run = [check_m3_run(lines, ckpt=True) for lines in runs]
    k_a, k_b = keyed(runs[0]), keyed(runs[1])
    identical = agree(k_a, k_b, sorted(set(k_a) | set(k_b)))
    result = {"available": True, "runs": per_run, "identical": identical,
              "pass": all(r["pass"] for r in per_run) and identical["pass"],
              "memory": [peaks(lines) for lines in runs]}
    c = read(M3_NO_CHECKPOINT, logs)
    if c is None:
        result["moe_checkpointing_neutral"] = None
        result["m3c"] = "no data"
    else:
        c_checks = check_m3_run(c, ckpt=False)
        k_c = keyed(c)
        comparison = agree(k_a, k_c, sorted(set(k_a) | set(k_c)))
        result["m3c"] = {"checks": c_checks, "against_m3_a": comparison, "memory": peaks(c)}
        # None when M3c could not run as planned (e.g. out of memory without checkpointing): untested on the GPU.
        result["moe_checkpointing_neutral"] = comparison["pass"] if c_checks["pass"] and per_run[0]["pass"] else None
    return result


def savings_effective(fit: dict) -> dict:
    """On the dense model, where every probe runs its small sizes: freeing the gradients must lower the first
    rollout's peak, and checkpointing must lower the 8-answer update's peak (each against the set without it)."""
    rows = {s: fit.get(f"dense_{s}") for s in SAVINGS}
    if any(r is None or not r["valid"] for r in rows.values()):
        return {"available": False, "pass": False}
    roll = lambda s: (rows[s]["first_rollout"] or {}).get("peak_allocated_mib")
    upd = lambda s: (rows[s]["updates"].get("8") or {}).get("peak_allocated_mib")
    checks = {"free_grads_lower_rollout": None not in (roll("free"), roll("none")) and roll("free") < roll("none"),
              "checkpoint_lower_update": None not in (upd("all"), upd("free_exp")) and upd("all") < upd("free_exp")}
    return {"available": True, **checks, "pass": all(checks.values())}


def decide(m1: dict, validity: dict, fit: dict, m3: dict, effective: dict | None = None) -> str:
    moe_all = fit.get("moe_all")
    if not m1.get("available") or not m1.get("complete") or moe_all is None or not validity.get("available"):
        return "incomplete: not every check has its data"
    if not (m1["headers_pass"] and m1["checkpointing_ran"] and m1["memory_lower"]):
        return "M1 did not run as planned (headers, checkpointing or memory): investigate before deciding"
    if not m1["neutrality"]["pass"]:
        return "the savings changed the training values: not used until explained"
    if not validity["pass"]:
        return "the probe disagrees with the trainer on the dense model: investigate before deciding"
    if effective is not None and not effective["pass"]:
        return "a saving did not lower the probe's memory on the dense model: investigate before deciding"
    if not moe_all["valid"]:
        return "the MoE probe with every saving did not run as planned (header or cap): investigate"
    if moe_all["fits"]["32"]:
        if not m3.get("pass"):
            return "the MoE fits by the probe, but the trainer check M3 failed: investigate"
        also = [s for s in SAVINGS if (fit.get(f"moe_{s}") or {}).get("fits", {}).get("32")]
        return ("step 4: step 3's configuration with the savings (sets that fit a 32-answer mini-batch: "
                + ", ".join(also) + ")")
    return (f"the MoE fits mini-batches of up to {moe_all['largest_fitting']} answers only: the options go to "
            "options (micro-batches, a bf16 reference model, a smaller batch)")


def predictions(m1: dict, validity: dict, fit: dict) -> dict:
    moe_none, moe_all = fit.get("moe_none"), fit.get("moe_all")
    usable = lambda row: row is not None and row["valid"] and bool(validity.get("pass"))
    q1 = None
    if usable(moe_none):
        q1 = bool(moe_none["warmup_oom"] or moe_none["any_rollout_oom"]
                  or any(u and u["oom"] for u in moe_none["updates"].values()))
    first = (moe_all or {}).get("first_rollout")
    return {
        "Q1": q1,
        "Q2": m1["neutrality"]["pass"] if m1.get("available") and m1.get("valid") else None,
        "Q3": bool(moe_all["fits"]["32"]) if usable(moe_all) else None,
        "Q4": (None if not usable(moe_all) or moe_all["warmup_oom"] or first is None
               else not first["oom"] and bool((first.get("value") or {}).get("reached_cap"))),
    }


def analyse(logs: Path) -> dict:
    m1 = check_m1(logs)
    commit = (read(M1_OFF, logs) or [{}])[0].get("git_commit") if m1.get("available") else None
    fit = table(logs, commit)
    validity, m3, effective = probe_validity(logs, fit), check_m3(logs), savings_effective(fit)
    return {"m1": m1, "probe_validity": validity, "savings_effective": effective, "fit_table": fit, "m3": m3,
            "decision": decide(m1, validity, fit, m3, effective), "predictions": predictions(m1, validity, fit)}


def report(res: dict) -> str:
    out = ["Item 13: will the MoE fit on the 6 GB card, and do the savings keep the maths? (fixed before the run)"]
    m1 = res["m1"]
    if m1.get("available"):
        out.append(f"M1 complete {m1['complete']}; headers as planned {m1['headers_pass']} {m1['headers']}; "
                   f"checkpointing ran {m1['checkpointing_ran']}; memory lower with the savings {m1['memory_lower']}")
        n = m1["neutrality"]
        out.append(f"M1 neutrality (savings off vs on): {'PASS' if n['pass'] else 'FAIL'}, {n['compared']} lines "
                   f"compared, {n['differ']} differ {n['first_differences']}")
        if "replay" in m1:
            r = m1["replay"]
            out.append(f"M1 replay of step 3's A seed 0, steps 1-{M1_STEPS}: {'PASS' if r['pass'] else 'FAIL'}, "
                       f"{r['compared']} lines, {r['differ']} differ {r['first_differences']}; same configuration: "
                       f"{r['same_configuration']}")
        out.append(f"M1 memory, off: {m1['memory']['off']}; on: {m1['memory']['on']}")
    else:
        out.append("M1: no data")
    v = res["probe_validity"]
    out.append(f"probe validity (dense, no savings, against step 3's trainer peaks within 5%): "
               f"{v.get('pass') if v.get('available') else 'no data'}; references {v.get('references')}; "
               f"probe {v.get('probe')}; reached the cap {v.get('rollout_reached_cap')}")
    out.append(f"savings lower the probe's memory on the dense model: {res['savings_effective']}")
    out.append("fit table (under a cap that keeps 5% of the card free; OOM = out of memory under the cap):")
    for name, row in res["fit_table"].items():
        if row is None:
            out.append(f"  {name:15s} no data")
            continue
        first = row["first_rollout"] or {}
        ups = " ".join(f"{n}:{'OOM' if (u or {}).get('oom') else (u or {}).get('peak_allocated_mib', '-')}"
                       for n, u in row["updates"].items())
        out.append(f"  {name:15s} valid {row['valid']} | cap {row['cap_mib']} | rollout "
                   f"{'OOM' if first.get('oom') else first.get('peak_allocated_mib')} | updates (allocated) {ups} | "
                   f"fits up to {row['largest_fitting']} answers")
    m3 = res["m3"]
    if m3.get("available"):
        out.append(f"M3 (the MoE in the trainer, twice): {'PASS' if m3['pass'] else 'FAIL'}; runs "
                   f"{[r['pass'] for r in m3['runs']]}; identical {m3['identical']['pass']}; memory {m3['memory']}")
        m3c = m3["m3c"] if isinstance(m3["m3c"], str) else m3["m3c"]["against_m3_a"]
        out.append(f"M3c (no checkpointing) against M3a: {m3c}; "
                   f"MoE checkpointing neutral on the GPU: {m3['moe_checkpointing_neutral']}")
    else:
        out.append("M3: no data")
    out.append(f"decision: {res['decision']}")
    for k, val in res["predictions"].items():
        out.append(f"  {k}: {'n/a' if val is None else ('HELD' if val else 'DID NOT HOLD')}")
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--logs", default=str(LOGS))
    p.add_argument("--out", default="")
    args = p.parse_args()
    res = analyse(Path(args.logs))
    print(report(res))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
