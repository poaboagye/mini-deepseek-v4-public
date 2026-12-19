"""Part 05's checks of the grader, which stand in for Part 03's calibration of an LLM judge (exploratory).

1. A second grader. Hugging Face's Math-Verify (math-verify 0.9.0) grades every sampled answer again. Both graders
   judge the same thing: the last \\boxed{} answer in the text the run's grader read (the first 3,000 tokens of a
   longer answer). Reported: how often they agree, which way they disagree in each setup, and the interpreter's
   effect under each grader.
2. Mutation tests on real answers. Every sample the run's grader marked right is changed: its last box gets another
   problem's answer, or, for an integer answer, the answer plus one (a sound grader rejects both); or it keeps its
   answer with spaces added inside the box, or with \\frac written as \\dfrac and back (a sound grader accepts both).
   Both graders take every test.

The run's grader is rl.rewards.score_boxed, called exactly as scripts/eval_agent.py calls it, and the script first
checks that it reproduces every saved verdict.

Usage (from code/):
  python scripts/analyze_part05_grader.py OUT_DIR MATH500_JSONL CODEBAIT_JSONL TOKENIZER_DIR [--json REPORT]
  OUT_DIR: scripts/part05_run.sh's output folder. TOKENIZER_DIR: the model's tokenizer, to cut long answers as the
  run did.
"""
import argparse
import functools
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.boxed_grader import last_boxed_only_string  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402
from rl.rewards import score_boxed  # noqa: E402

MAX_NEW_TOKENS = 3000            # as scripts/eval_agent.py
SETS = {"math500": ("A0", "A3", "A1"), "codebait300": ("A0", "A3")}
INTEGER = re.compile(r"-?\d+")


def box_span(text: str) -> tuple[int, int] | None:
    """Start and end of the last \\boxed{...} in the text (the one the graders read)."""
    box = last_boxed_only_string(text or "")
    if box is None:
        return None
    start = text.rfind(box)
    return start, start + len(box)


def box_content(text: str) -> str | None:
    span = box_span(text)
    if span is None:
        return None
    box = text[span[0]:span[1]]
    return box[box.index("{") + 1:-1] if "{" in box else None


def with_box(text: str, content: str) -> str:
    """The text with its last box's content replaced."""
    start, end = box_span(text)
    return text[:start] + "\\boxed{" + content + "}" + text[end:]


def mutations(content: str, gold: str, other_gold: str) -> dict[str, tuple[str, bool]]:
    """Name -> (new box content, whether a sound grader should accept it)."""
    out = {"another problem's answer": (other_gold, False)}
    if INTEGER.fullmatch(gold.strip()):
        out["the answer plus one"] = (str(int(gold.strip()) + 1), False)
    out["spaces inside the box"] = (" " + " ".join(content.split()) + " ", True)
    if "\\dfrac" in content:
        out["\\dfrac written as \\frac"] = (content.replace("\\dfrac", "\\frac"), True)
    elif "\\frac" in content:
        out["\\frac written as \\dfrac"] = (content.replace("\\frac", "\\dfrac"), True)
    return out


@functools.lru_cache(maxsize=None)
def parsed_gold(gold: str):
    from math_verify import parse
    return parse(f"${gold}$")


def math_verify_right(content: str | None, gold: str) -> bool:
    from math_verify import parse, verify
    if content is None:
        return False
    return bool(verify(parsed_gold(gold), parse(f"${content}$")))


def paired(before: dict[str, list[bool]], after: dict[str, list[bool]]) -> dict:
    keys = sorted(set(before) & set(after))
    d = [statistics.fmean(after[k]) - statistics.fmean(before[k]) for k in keys]
    return {"problems": len(keys), "diff": statistics.fmean(d), "se_paired": statistics.stdev(d) / math.sqrt(len(d))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("math500", type=Path)
    p.add_argument("codebait", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--limit", type=int, help="grade only the first N samples of each setup (a quick check)")
    args = p.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer))
    gold = {}
    for path in (args.math500, args.codebait):
        with path.open(encoding="utf-8") as fh:
            gold.update({question_hash(r["question"]): r["answer"] for r in map(json.loads, fh)})

    report: dict = {"exploratory": True, "second_grader": "math-verify 0.9.0, last boxed answer", "sets": {}}
    for env, setups in SETS.items():
        ids = sorted({json.loads(line)["problem_id"]
                      for line in (args.out_dir / f"{env}_A0.jsonl.traj.jsonl").open(encoding="utf-8")})
        other = {pid: gold[ids[(i + 1) % len(ids)]] for i, pid in enumerate(ids)}
        env_report, verdicts = {}, {}
        for setup in setups:
            name = f"{env}_{setup}"
            rows = [json.loads(line) for line in (args.out_dir / f"{name}.jsonl.traj.jsonl").open(encoding="utf-8")]
            rows = [t for t in rows if t["sample"] != "greedy"][:args.limit]
            agree, only_ours, only_mv, mismatch = 0, 0, 0, 0
            ours_by, mv_by = {}, {}
            tests: Counter = Counter()
            examples: dict[str, list] = {}
            for t in rows:
                g, text, n = gold[t["problem_id"]], t["model_text"] or "", t["generated_tokens"]
                truncated = n > MAX_NEW_TOKENS
                if truncated:
                    text = tok.decode(tok(text, add_special_tokens=False).input_ids[:MAX_NEW_TOKENS])
                finished = t["finish"] == "eos" and not truncated
                ours = bool(score_boxed(text, g, n, finished, MAX_NEW_TOKENS, False).correct)
                mismatch += ours != bool(t["correct"])
                content = box_content(text)
                mv = math_verify_right(content, g)
                agree += ours == mv
                only_ours += ours and not mv
                only_mv += mv and not ours
                ours_by.setdefault(t["problem_id"], []).append(ours)
                mv_by.setdefault(t["problem_id"], []).append(mv)
                if ours and content is not None and str(other[t["problem_id"]]) != str(g):
                    for kind, (new, sound) in mutations(content, str(g), str(other[t["problem_id"]])).items():
                        mutated = with_box(text, new)
                        o = bool(score_boxed(mutated, g, n, finished, MAX_NEW_TOKENS, False).correct)
                        m = math_verify_right(box_content(mutated), g)
                        tests[(kind, "tests")] += 1
                        tests[(kind, "ours wrong")] += o != sound
                        tests[(kind, "math-verify wrong")] += m != sound
                        if (o != sound or m != sound) and len(examples.setdefault(kind, [])) < 10:
                            examples[kind].append({"gold": str(g), "box": new, "ours": o, "math_verify": m})
                if ours != mv and len(examples.setdefault("graders disagree", [])) < 20:
                    examples["graders disagree"].append({"gold": str(g), "box": content, "ours": ours,
                                                         "math_verify": mv})
            verdicts[setup] = (ours_by, mv_by)
            env_report[setup] = {
                "answers": len(rows), "regrade_differs_from_saved": mismatch, "agree": agree / len(rows),
                "only_ours_accepts": only_ours, "only_math_verify_accepts": only_mv,
                "ours_avg": statistics.fmean(x for v in ours_by.values() for x in v),
                "math_verify_avg": statistics.fmean(x for v in mv_by.values() for x in v),
                "mutation_tests": {kind: {"tests": tests[(kind, "tests")], "ours_wrong": tests[(kind, "ours wrong")],
                                          "math_verify_wrong": tests[(kind, "math-verify wrong")]}
                                   for kind in dict.fromkeys(k for k, _ in tests)},
                "examples": examples}
            print(f"{name}: graded", flush=True)
        env_report["effect_A3_vs_A0"] = {"ours": paired(verdicts["A0"][0], verdicts["A3"][0]),
                                         "math_verify": paired(verdicts["A0"][1], verdicts["A3"][1])}
        report["sets"][env] = env_report
    text = json.dumps(report, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
