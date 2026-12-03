"""Blind human audit of the last-number grader (Day-1 plan item 16; external review, 2026-11-24).

The grader marks an answer correct when the last number it states equals the right answer. That can reward wrong
working that ends on the right number, and penalise a right answer followed by another number. This audit asks a
person to judge a stratified sample of answers without knowing which checkpoint wrote them or what the grader said.

  sample   draws the sample (fixed seed) from one run's saved evaluation answers at two checkpoints, stratified by the
           grader's class, and writes logs/blind_audit/<tag>/sample.jsonl (what the labeller sees: question, right
           answer, response) and key.jsonl (checkpoint, problem, grader class: not to be opened before scoring)
  label    shows one answer at a time and records two judgements (resumable; the last label of an item counts):
             final answer   r = right, w = wrong, u = no clear final answer
             working        v = valid (every calculation shown is right and leads to the final answer)
                            i = invalid (at least one wrong calculation, or a contradiction)
                            n = none shown (a bare answer)
  score    refuses unless every item is labelled and labels.jsonl is committed unchanged in git (the labels are fixed
           before anyone sees the key); then joins the key and reports, per checkpoint and grader class, the human
           judgements with 95% Wilson intervals, and population estimates weighted by the class sizes (bootstrap
           95% intervals, resampling within each class, 10,000 resamples, seed 0).
Limits: answers at step 300 share a recognisable style, so the checkpoint is only partly hidden; one labeller.

Usage (from MyModel/code; python3 is enough, no GPU):
  python3 scripts/blind_audit.py sample [--tag run3b_1e-6]
  python3 scripts/blind_audit.py label  [--tag run3b_1e-6]
  python3 scripts/blind_audit.py score  [--tag run3b_1e-6]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

from rl.stats import wilson_interval  # noqa: E402

STEPS = (0, 300)
# Answers drawn per (checkpoint, grader class); None = all of them. "no number" answers are not sampled: with no
# number there is no final answer to judge (step 0: 29 of 1,600; step 300: 1).
STRATA = {(0, "correct"): None, (0, "gold not last"): 15, (0, "wrong number"): 15,
          (300, "correct"): 30, (300, "gold not last"): 15, (300, "wrong number"): 15}
SEED = 0
FINAL = {"r": "right", "w": "wrong", "u": "unclear"}
WORKING = {"v": "valid", "i": "invalid", "n": "none"}


def audit_dir(tag: str) -> Path:
    return ROOT / "logs" / "blind_audit" / tag


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def draw_sample(answers_by_step: dict[int, list[dict]], classes_by_step: dict[int, list[str]],
                strata: dict = STRATA, seed: int = SEED) -> tuple[list[dict], list[dict], dict]:
    """(items shown to the labeller, key, class sizes). Pools are sorted by (problem, sample) before drawing, so the
    sample depends only on the answers and the seed."""
    rng = random.Random(seed)
    drawn, sizes = [], {}
    for (step, cls), n in strata.items():
        pool = sorted((a for a, c in zip(answers_by_step[step], classes_by_step[step]) if c == cls),
                      key=lambda a: (a["problem"], a["sample"]))
        sizes[f"{step}|{cls}"] = len(pool)
        chosen = pool if n is None or n >= len(pool) else rng.sample(pool, n)
        drawn += [(step, cls, a) for a in chosen]
    rng.shuffle(drawn)
    items, key = [], []
    for i, (step, cls, a) in enumerate(drawn, start=1):
        items.append({"id": i, "question": a["question"], "gold": a["gold"], "response": a["response"]})
        key.append({"id": i, "step": step, "class": cls, "grader_correct": bool(a["correct"]),
                    "problem": a["problem"], "sample": a["sample"]})
    return items, key, sizes


def cmd_sample(tag: str) -> int:
    from analyze_answers import answer_sets, classes_of
    out = audit_dir(tag)
    if (out / "sample.jsonl").exists():
        print(f"{out / 'sample.jsonl'} exists; refusing to draw a new sample over it")
        return 1
    sets = answer_sets(tag)
    answers = {s: sets[s][0] for s in STEPS}
    items, key, sizes = draw_sample(answers, {s: classes_of(answers[s]) for s in STEPS})
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sample.jsonl", items), ("key.jsonl", key)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "design.json").write_text(json.dumps({"tag": tag, "steps": STEPS, "seed": SEED, "class_sizes": sizes,
                                                 "strata": {f"{s}|{c}": n for (s, c), n in STRATA.items()},
                                                 "items": len(items)}, indent=1) + "\n")
    print(f"drew {len(items)} answers into {out}; label them with: python3 scripts/blind_audit.py label --tag {tag}")
    return 0


def ask(prompt: str, allowed: dict, read=input) -> str | None:
    while True:
        answer = read(prompt).strip().lower()
        if answer == "q":
            return None
        if answer in allowed:
            return answer
        print(f"  please type one of {', '.join(allowed)} (or q to stop)")


def cmd_label(tag: str, read=input, show=print) -> int:
    path = audit_dir(tag)
    items = read_jsonl(path / "sample.jsonl")
    if not items:
        show(f"no sample in {path}; run the sample command first")
        return 1
    done = {row["id"] for row in read_jsonl(path / "labels.jsonl")}
    todo = [it for it in items if it["id"] not in done]
    show(f"{len(done)} of {len(items)} labelled. Type q at either question to stop; each answered item is saved at once.")
    show("Final answer: r = right, w = wrong, u = no clear final answer.   Working: v = valid (every calculation shown "
         "is right and leads to the final answer), i = invalid (a wrong calculation or a contradiction), n = none "
         "shown (a bare answer).")
    with (path / "labels.jsonl").open("a", encoding="utf-8") as handle:
        for it in todo:
            show(f"\n===== item {it['id']} of {len(items)} =====\nQuestion: {it['question']}\n"
                 f"Right answer: {it['gold']}\n----- response -----\n{it['response']}\n--------------------")
            final = ask("final answer [r/w/u]: ", FINAL, read)
            if final is None:
                return 0
            working = ask("working [v/i/n]: ", WORKING, read)
            if working is None:
                return 0
            note = read("note (optional, Enter to skip): ").strip()
            handle.write(json.dumps({"id": it["id"], "final": FINAL[final], "working": WORKING[working],
                                     "note": note}) + "\n")
            handle.flush()
    show("all items labelled. Commit logs/blind_audit/ before scoring.")
    return 0


def labels_committed(path: Path, repo: Path | None = None) -> bool:
    """True when the file is tracked in git and has no uncommitted change."""
    repo = repo or ROOT
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", str(path)], capture_output=True)
    clean = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", str(path)], capture_output=True)
    return tracked.returncode == 0 and clean.returncode == 0


def summarise(key: list[dict], labels: dict[int, dict], sizes: dict, resamples: int = 10_000,
              seed: int = SEED) -> dict:
    """Per-stratum shares with Wilson intervals, and class-size-weighted estimates per checkpoint with bootstrap
    intervals (resampling labelled items within each stratum). 'Sound' = final answer right and working valid or none
    shown (a bare right answer has no wrong step)."""
    strata: dict[str, list[dict]] = {}
    for k in key:
        strata.setdefault(f"{k['step']}|{k['class']}", []).append({**k, **labels[k["id"]]})
    per_stratum = {}
    for name, rows in strata.items():
        n = len(rows)
        counts = {"right": sum(r["final"] == "right" for r in rows),
                  "unclear": sum(r["final"] == "unclear" for r in rows),
                  "working_valid": sum(r["working"] == "valid" for r in rows),
                  "working_invalid": sum(r["working"] == "invalid" for r in rows),
                  "sound": sum(r["final"] == "right" and r["working"] in ("valid", "none") for r in rows)}
        per_stratum[name] = {"labelled": n, "class_size": sizes[name],
                             **{k: {"count": v, "share": v / n, "wilson": wilson_interval(v, n)}
                                for k, v in counts.items()}}

    def weighted(step: int, field: str, draw=None) -> float:
        total = right = 0.0
        for name, rows in strata.items():
            if int(name.split("|")[0]) != step:
                continue
            rows = draw(rows) if draw else rows
            share = sum(field_true(r, field) for r in rows) / len(rows)
            right += sizes[name] * share
            total += sizes[name]
        return right / total

    rng = random.Random(seed)
    population = {}
    for step in sorted({k["step"] for k in key}):
        for field in ("right", "sound"):
            boots = sorted(weighted(step, field, lambda rows: [rows[rng.randrange(len(rows))] for _ in rows])
                           for _ in range(resamples))
            population[f"{step}|{field}"] = {"estimate": weighted(step, field), "boot_lo": boots[int(0.025 * resamples)],
                                             "boot_hi": boots[int(0.975 * resamples) - 1]}
    return {"per_stratum": per_stratum, "population": population,
            "note": "population shares are over the sampled classes only ('no number' answers excluded)"}


def field_true(row: dict, field: str) -> bool:
    if field == "right":
        return row["final"] == "right"
    if field == "sound":
        return row["final"] == "right" and row["working"] in ("valid", "none")
    raise ValueError(field)


def cmd_score(tag: str) -> int:
    path = audit_dir(tag)
    key, items = read_jsonl(path / "key.jsonl"), read_jsonl(path / "sample.jsonl")
    labels = {row["id"]: row for row in read_jsonl(path / "labels.jsonl")}   # the last label of an item counts
    missing = [it["id"] for it in items if it["id"] not in labels]
    if missing:
        print(f"{len(missing)} items are not labelled yet (first: {missing[:5]}); refusing to score")
        return 1
    if not labels_committed(path / "labels.jsonl"):
        print("labels.jsonl is not committed unchanged; commit the labels before scoring, so they are fixed before "
              "the key is read")
        return 1
    sizes = json.loads((path / "design.json").read_text())["class_sizes"]
    result = summarise(key, labels, sizes)
    (path / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"Blind audit of {tag}: {len(items)} answers, one labeller")
    for name, s in result["per_stratum"].items():
        r, snd, inv = s["right"], s["sound"], s["working_invalid"]
        print(f"  step {name.replace('|', ', grader: ')}: {s['labelled']} of {s['class_size']} | human 'right' "
              f"{r['count']} ({r['share']:.0%} [{r['wilson'][0]:.0%}, {r['wilson'][1]:.0%}]) | right with sound "
              f"working {snd['count']} ({snd['share']:.0%}) | invalid working {inv['count']}")
    for name, p in result["population"].items():
        print(f"  population, step {name.replace('|', ', ')}: {p['estimate']:.2%} [{p['boot_lo']:.2%}, {p['boot_hi']:.2%}]")
    print(f"  ({result['note']}); saved {path / 'score.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["sample", "label", "score"])
    p.add_argument("--tag", default="run3b_1e-6")
    args = p.parse_args(argv)
    return {"sample": cmd_sample, "label": cmd_label, "score": cmd_score}[args.command](args.tag)


if __name__ == "__main__":
    sys.exit(main())
