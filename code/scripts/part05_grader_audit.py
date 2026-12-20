"""Part 05's blind check of the grader by a person: Part 03's calibration of a judge against human raters.

build: draws 50 sampled MATH-500 answers at random from each of A0 and A3 (the comparison behind the main result) and
adds every sampled answer, in any set or setup, on which the run's grader and Math-Verify disagree. It shuffles them
and writes a sheet that shows each problem, its reference answer and the answer's last box, with neither the setup
nor any verdict. The key (each item's setup and both graders' verdicts) goes to a separate folder, sealed/.
serve: shows the sheet on 127.0.0.1 and saves each rater's verdicts to ratings/ as they are made.
score: compares the verdicts with both graders: agreement with a 95% Wilson interval, the direction of every
disagreement (false acceptances and false rejections), Cohen's kappa, and the split by setup. It repeats the
comparison under the sheet's printed rule for unfinished answers (below).

Both setups have 4,000 sampled answers, so 50 from each make a self-weighting sample of the 8,000, and the agreement
rate is a plain proportion. The rules a rater follows are on the sheet itself, with one exception. The sheet says an
answer from a response that did not finish is wrong, but the run's grader, like PocketRL's evaluation, grades the last
box either way (rl.rewards.score_boxed with zero_on_truncation=False), and so does Math-Verify. Under the printed rule,
every unfinished answer with a matching box would count as a grader error when the difference is in the rules. So the
Part 05 rater was told during the rating to judge the box on every card. The score reports that comparison first and
the printed rule second, applied from the key's finished flag. The sheet's text is kept as it was rated.

Usage (from code/):
  python scripts/part05_grader_audit.py build OUT_DIR MATH500_JSONL CODEBAIT_JSONL TOKENIZER_DIR AUDIT_DIR
  python scripts/part05_grader_audit.py serve AUDIT_DIR [--port 8001]
  python scripts/part05_grader_audit.py score AUDIT_DIR [--json REPORT]
  OUT_DIR: scripts/part05_run.sh's output folder. TOKENIZER_DIR: the model's tokenizer, to cut long answers as the
  run did.
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

from analyze_part05_grader import MAX_NEW_TOKENS, SETS, box_content, math_verify_right  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402
from rl.rewards import score_boxed  # noqa: E402
from rl.stats import wilson_interval  # noqa: E402

FRAME_SET, FRAME_SETUPS = "math500", ("A0", "A3")   # where the random draw comes from
PER_SETUP = 50
SEED = 0
VERDICTS = ("right", "wrong", "unsure")
SHEET_FIELDS = ("id", "question", "reference", "answer", "finished", "response", "response_cut")
MAX_BODY = 2_000_000


# --- build -----------------------------------------------------------------------------------------------------------

def grade(t: dict, gold: str, cut) -> dict:
    """The text both graders read and what each said, exactly as analyze_part05_grader.py grades a sampled answer."""
    text, n = t["model_text"] or "", t["generated_tokens"]
    truncated = n > MAX_NEW_TOKENS
    if truncated:
        text = cut(text)
    finished = t["finish"] == "eos" and not truncated
    box = box_content(text)
    return {"text": text, "truncated": truncated, "finished": finished, "box": box,
            "ours": bool(score_boxed(text, gold, n, finished, MAX_NEW_TOKENS, False).correct),
            "math_verify": math_verify_right(box, gold)}


def select(frame: dict[str, list[tuple]], disagree: list[tuple], per_setup: int = PER_SETUP,
           seed: int = SEED) -> list[tuple[tuple, list[str]]]:
    """The answers to rate, in the order shown: per_setup drawn at random from each setup's frame, plus every answer
    the graders disagree on (once, even if it was drawn too), all shuffled. An answer is (set, setup, problem, sample).
    """
    rng = random.Random(seed)
    roles: dict[tuple, list[str]] = {}
    for setup in sorted(frame):
        for key in rng.sample(sorted(frame[setup]), per_setup):
            roles.setdefault(key, []).append("random")
    for key in sorted(disagree):
        roles.setdefault(key, []).append("graders disagree")
    order = sorted(roles)
    rng.shuffle(order)
    return [(key, roles[key]) for key in order]


def sheet_item(i: int, problem: dict, g: dict, full_text: str) -> dict:
    """What the rater sees for one answer: nothing about its setup or any verdict. The response is the transcript
    (with any code output), or, for an answer longer than the grader reads, the part the grader read."""
    return {"id": i, "question": problem["question"], "reference": str(problem["answer"]), "answer": g["box"],
            "finished": g["finished"], "response": g["text"] if g["truncated"] else full_text,
            "response_cut": g["truncated"]}


def page(items: list[dict], sheet_id: str, built: str) -> str:
    """The sheet: one self-contained page. KaTeX comes from the same CDN copy the site uses; without it the LaTeX
    shows as written."""
    data = json.dumps({"sheet": sheet_id, "built": built, "items": items}, ensure_ascii=False)
    # Inside <script>, a "<" could close the tag; JSON allows the escaped forms.
    data = data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return SHEET_HTML.replace("__DATA__", data)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(args) -> int:
    audit: Path = args.audit_dir
    key_path = audit / "sealed" / "key.json"
    if key_path.exists() and not args.force:
        raise SystemExit(f"{key_path} exists: the sheet is built already (pass --force to build it again)")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer))

    def cut(text: str) -> str:
        return tok.decode(tok(text, add_special_tokens=False).input_ids[:MAX_NEW_TOKENS])

    problems = {}
    for path in (args.math500, args.codebait):
        with path.open(encoding="utf-8") as fh:
            problems.update({question_hash(r["question"]): r for r in map(json.loads, fh)})
    answers, frame, disagree, right = {}, {s: [] for s in FRAME_SETUPS}, [], {s: 0 for s in FRAME_SETUPS}
    for env, setups in SETS.items():
        for setup in setups:
            with (args.out_dir / f"{env}_{setup}.jsonl.traj.jsonl").open(encoding="utf-8") as fh:
                for t in map(json.loads, fh):
                    if t["sample"] == "greedy":
                        continue
                    key = (env, setup, t["problem_id"], t["sample"])
                    g = grade(t, str(problems[t["problem_id"]]["answer"]), cut)
                    if g["ours"] != bool(t["correct"]):
                        raise SystemExit(f"the run's grader no longer gives the saved verdict for {key}")
                    if g["ours"] != g["math_verify"]:
                        disagree.append(key)
                    if env == FRAME_SET and setup in FRAME_SETUPS:
                        frame[setup].append(key)
                        right[setup] += g["ours"]
                    answers[key] = (g, t["full_text"] or "")
            print(f"{env}_{setup}: graded", flush=True)

    picked = select(frame, disagree)
    items, key_items = [], []
    for i, (key, roles) in enumerate(picked, 1):
        env, setup, pid, sample = key
        g, full_text = answers[key]
        items.append(sheet_item(i, problems[pid], g, full_text))
        key_items.append({"id": i, "roles": roles, "set": env, "setup": setup, "problem_id": pid, "sample": sample,
                          "reference": str(problems[pid]["answer"]), "box": g["box"], "finished": g["finished"],
                          "ours": g["ours"], "math_verify": g["math_verify"]})
    sheet_id = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]
    built = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for sub in ("sheet", "sealed", "ratings"):
        (audit / sub).mkdir(parents=True, exist_ok=True)
    sheet_path = audit / "sheet" / "index.html"
    sheet_path.write_text(page(items, sheet_id, built), encoding="utf-8")
    accuracy = {s: right[s] / len(frame[s]) for s in FRAME_SETUPS}
    key = {"about": "The key to the blind sheet: each item's setup and both graders' verdicts.",
           "sheet_id": sheet_id, "sheet_sha256": sha256(sheet_path), "built": built, "seed": SEED,
           "per_setup": PER_SETUP, "frame": {"set": FRAME_SET, "answers": {s: len(frame[s]) for s in FRAME_SETUPS}},
           "frame_accuracy_ours": accuracy,
           "effect_ours_points": 100 * (accuracy[FRAME_SETUPS[1]] - accuracy[FRAME_SETUPS[0]]),
           "graders_disagree": [list(k) for k in sorted(disagree)], "items": key_items}
    key_path.write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (audit / "sealed" / "README.txt").write_text(
        "key.json holds each item's setup and both graders' verdicts.\n"
        "Do not open it until every rater has finished the sheet.\n", encoding="utf-8")
    both = sum(len(roles) == 2 for _, roles in picked)
    print(f"\nsheet {sheet_id}: {len(items)} answers ({PER_SETUP} drawn from each of {', '.join(FRAME_SETUPS)}, "
          f"{len(disagree)} the graders disagree on, {both} of them drawn too). Nothing about any verdict is printed.")
    print(f"sheet  {sheet_path}  sha256 {sha256(sheet_path)}")
    print(f"key    {key_path}  sha256 {sha256(key_path)}")
    return 0


# --- serve -----------------------------------------------------------------------------------------------------------

def rater_slug(name: str) -> str:
    """A file name from a rater's name: lower case, letters and digits, dashes between."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]


def make_server(audit: Path, port: int) -> ThreadingHTTPServer:
    """Serves audit/sheet on 127.0.0.1 and accepts the sheet's saves. Only same-origin JSON is accepted, so another
    web page open in the browser cannot write a rating."""
    ratings = audit / "ratings"
    ratings.mkdir(parents=True, exist_ok=True)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(audit / "sheet"), **kw)

        def reply(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def foreign(self) -> bool:
            origin = self.headers.get("Origin")
            return origin is not None and urllib.parse.urlsplit(origin).netloc != self.headers.get("Host")

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            if url.path != "/load":
                return super().do_GET()
            name = rater_slug(urllib.parse.parse_qs(url.query).get("rater", [""])[0])
            path = ratings / f"{name}.json"
            if self.foreign():
                return self.reply(403, {"ok": False, "error": "another site's request"})
            if not name or not path.is_file():
                return self.reply(404, {"ok": False, "error": "no saved ratings for this name"})
            return self.reply(200, json.loads(path.read_text(encoding="utf-8")))

        def do_POST(self):
            if urllib.parse.urlsplit(self.path).path != "/save":
                return self.reply(404, {"ok": False, "error": "unknown path"})
            if self.foreign():
                return self.reply(403, {"ok": False, "error": "another site's request"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"ok": False, "error": "send JSON"})
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"ok": False, "error": "empty or too large"})
            try:
                body = json.loads(self.rfile.read(size))
            except ValueError:
                return self.reply(400, {"ok": False, "error": "not JSON"})
            name = rater_slug(str(body.get("rater", ""))) if isinstance(body, dict) else ""
            if not name or not isinstance(body.get("items"), dict):
                return self.reply(400, {"ok": False, "error": "need a rater's name and items"})
            path = ratings / f"{name}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            return self.reply(200, {"ok": True, "file": f"ratings/{name}.json", "items": len(body["items"])})

        def log_message(self, fmt, *a):   # quiet: the sheet saves often
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(args) -> int:
    server = make_server(args.audit_dir, args.port)
    print(f"The sheet: http://127.0.0.1:{server.server_address[1]}/  (ratings go to {args.audit_dir / 'ratings'})")
    print("Stop with Ctrl-C.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


# --- score -----------------------------------------------------------------------------------------------------------

def wilson(k: int, n: int) -> list[float] | None:
    return list(wilson_interval(k, n)) if n else None


def kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two yes/no ratings of the same items: agreement beyond what the two base rates give by
    chance. None when chance agreement is certain (both always say the same one thing)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return None if chance == 1 else (observed - chance) / (1 - chance)


def compare(rows: list[tuple[bool, bool, bool]]) -> dict:
    """rows: (the person says right, the run's grader accepted, Math-Verify accepted), one per decided answer."""
    n = len(rows)
    agree = sum(h == o for h, o, _ in rows)
    accepted = [h for h, o, _ in rows if o]
    rejected = [h for h, o, _ in rows if not o]
    fa, fr = sum(not h for h in accepted), sum(rejected)
    return {"answers": n, "agree": agree, "agree_rate": agree / n if n else None, "agree_wilson95": wilson(agree, n),
            "grader_accepted": len(accepted), "false_acceptances": fa,
            "false_acceptance_wilson95": wilson(fa, len(accepted)),
            "grader_rejected": len(rejected), "false_rejections": fr,
            "false_rejection_wilson95": wilson(fr, len(rejected)),
            "person_right": sum(h for h, _, _ in rows), "grader_right": sum(o for _, o, _ in rows),
            "kappa_vs_grader": kappa([(h, o) for h, o, _ in rows]),
            "agree_math_verify": sum(h == m for h, _, m in rows),
            "kappa_vs_math_verify": kappa([(h, m) for h, _, m in rows])}


def sample_report(key: dict, items: dict, decided: dict[int, bool]) -> dict:
    """The random sample against both graders: all of it, each setup apart, and the shift in the effect it implies."""
    def rows(keep) -> list[tuple[bool, bool, bool]]:
        return [(decided[i], it["ours"], it["math_verify"]) for i, it in sorted(items.items())
                if i in decided and keep(it)]

    sample = {"all": compare(rows(lambda it: "random" in it["roles"]))}
    for setup in FRAME_SETUPS:
        sample[setup] = compare(rows(lambda it, s=setup: "random" in it["roles"] and it["setup"] == s))
    a, b = (sample[s] for s in FRAME_SETUPS)
    if a["answers"] and b["answers"]:
        shift = 100 * ((b["person_right"] - b["grader_right"]) / b["answers"]
                       - (a["person_right"] - a["grader_right"]) / a["answers"])
        sample["effect_shift_points"] = shift
        sample["effect_points"] = {"grader": key["effect_ours_points"], "corrected": key["effect_ours_points"] + shift}
    return sample


def rater_report(key: dict, ratings: dict) -> dict:
    items = {it["id"]: it for it in key["items"]}
    given = {int(i): v for i, v in ratings.items() if isinstance(v, dict) and v.get("verdict") in VERDICTS}
    decided = {i: v["verdict"] == "right" for i, v in given.items() if v["verdict"] != "unsure"}
    out = {"rated": len(given), "of": len(items), "missing": sorted(set(items) - set(given)),
           "cant_tell": sorted(i for i, v in given.items() if v["verdict"] == "unsure")}
    out["random_sample"] = sample_report(key, items, decided)
    # The sheet's printed rule, dropped during the rating (module notes): an unfinished answer is wrong, box or not.
    printed = {i: right and items[i]["finished"] for i, right in decided.items()}
    out["printed_rule"] = {"unfinished": sorted(i for i in decided if not items[i]["finished"]),
                           "random_sample": sample_report(key, items, printed)}
    out["graders_disagree"] = [{"id": i, "setup": it["setup"], "grader": it["ours"], "math_verify": it["math_verify"],
                                "person": decided.get(i)}
                               for i, it in sorted(items.items()) if "graders disagree" in it["roles"]]
    out["disagreements_with_grader"] = [
        {"id": i, "roles": it["roles"], "setup": it["setup"], "problem_id": it["problem_id"], "sample": it["sample"],
         "direction": "false acceptance" if it["ours"] else "false rejection", "reference": it["reference"],
         "box": it["box"], "math_verify": it["math_verify"], "note": given[i].get("note", "")}
        for i, it in sorted(items.items()) if i in decided and decided[i] != it["ours"]]
    out["reference_flags"] = [{"id": i, "problem_id": items[i]["problem_id"], "note": v.get("note", "")}
                              for i, v in sorted(given.items()) if v.get("ref_wrong")]
    opened = [i for i, v in ratings.items() if isinstance(v, dict) and v.get("opened")]
    out["opened_response"] = {s: sum(items[int(i)]["setup"] == s for i in opened)
                              for s in sorted({it["setup"] for it in items.values()})}
    return out


def score(audit: Path) -> dict:
    key = json.loads((audit / "sealed" / "key.json").read_text(encoding="utf-8"))
    report = {"sheet_id": key["sheet_id"], "items": len(key["items"]), "raters": {}}
    decided_by = {}
    for path in sorted((audit / "ratings").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("sheet") != key["sheet_id"]:
            raise SystemExit(f"{path} rates sheet {r.get('sheet')}, not {key['sheet_id']}")
        report["raters"][path.stem] = rater_report(key, r["items"])
        decided_by[path.stem] = {int(i): v["verdict"] == "right" for i, v in r["items"].items()
                                 if isinstance(v, dict) and v.get("verdict") in ("right", "wrong")}
    names = sorted(decided_by)
    report["between_raters"] = []
    for x, name in enumerate(names):
        for other in names[x + 1:]:
            pairs = [(decided_by[name][i], decided_by[other][i]) for i in sorted(decided_by[name])
                     if i in decided_by[other]]
            report["between_raters"].append({"raters": [name, other], "answers": len(pairs),
                                             "agree": sum(p == q for p, q in pairs), "kappa": kappa(pairs)})
    return report


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def summary(report: dict) -> str:
    lines = [f"sheet {report['sheet_id']}, {report['items']} answers"]
    for name, r in report["raters"].items():
        lines.append(f"\n{name}: {r['rated']} of {r['of']} rated, {len(r['cant_tell'])} can't tell")
        for part in ("all", *FRAME_SETUPS):
            c = r["random_sample"][part]
            if not c["answers"]:
                continue
            lo, hi = c["agree_wilson95"]
            lines.append(f"  random sample, {part}: agree on {c['agree']} of {c['answers']} ({pct(c['agree_rate'])}, "
                         f"95% Wilson [{pct(lo)}, {pct(hi)}]); false acceptances {c['false_acceptances']} of "
                         f"{c['grader_accepted']} accepted, false rejections {c['false_rejections']} of "
                         f"{c['grader_rejected']} rejected")
        if "effect_points" in r["random_sample"]:
            e = r["random_sample"]["effect_points"]
            lines.append(f"  the effect, {e['grader']:.2f} points by the grader, {e['corrected']:.2f} after the "
                         "sample's corrections")
        p = r["printed_rule"]["random_sample"]
        if p["all"]["answers"]:
            lines.append(f"  under the printed rule (unfinished = wrong; {len(r['printed_rule']['unfinished'])} "
                         f"unfinished rated): agree on {p['all']['agree']} of {p['all']['answers']} "
                         f"({pct(p['all']['agree_rate'])}), false acceptances {p['all']['false_acceptances']} of "
                         f"{p['all']['grader_accepted']} accepted"
                         + (f", effect {p['effect_points']['corrected']:.2f} points" if "effect_points" in p else ""))
        for d in r["graders_disagree"]:
            lines.append(f"  graders disagree, item {d['id']} ({d['setup']}): person {d['person']}, grader "
                         f"{d['grader']}, Math-Verify {d['math_verify']}")
        for d in r["disagreements_with_grader"]:
            lines.append(f"  {d['direction']}, item {d['id']} ({d['setup']}): box {d['box']!r}, reference "
                         f"{d['reference']!r}; note: {d['note']}")
        for f in r["reference_flags"]:
            lines.append(f"  reference flagged, item {f['id']}: {f['note']}")
        lines.append(f"  opened the full response: {r['opened_response']}")
    for b in report["between_raters"]:
        lines.append(f"\n{' and '.join(b['raters'])}: agree on {b['agree']} of {b['answers']}, kappa {b['kappa']}")
    return "\n".join(lines)


# --- main ------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="draw the answers and write the sheet and the sealed key")
    for name in ("out_dir", "math500", "codebait", "tokenizer", "audit_dir"):
        b.add_argument(name, type=Path)
    b.add_argument("--force", action="store_true", help="build again over an existing key")
    s = sub.add_parser("serve", help="show the sheet on 127.0.0.1 and save the ratings")
    s.add_argument("audit_dir", type=Path)
    s.add_argument("--port", type=int, default=8001)
    c = sub.add_parser("score", help="compare the ratings with both graders")
    c.add_argument("audit_dir", type=Path)
    c.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    if args.command == "build":
        return build(args)
    if args.command == "serve":
        return serve(args)
    report = score(args.audit_dir)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary(report))
    return 0


# The sheet as the Part 05 rater saw it. Its rule that an unfinished answer is wrong was dropped during the rating, and
# the score applies it only as a second comparison (module notes).
SHEET_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grader audit</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<style>
:root { --ink: #1d1d1f; --muted: #6e6e73; --line: #d9d9de; --page: #f5f5f7; --blue: #0a66c2;
        --green: #1a7f37; --red: #b42318; --amber: #9a6700; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.bar { position: sticky; top: 0; z-index: 5; background: rgba(255, 255, 255, .97);
       border-bottom: 1px solid var(--line); }
.bar-in { max-width: 920px; margin: 0 auto; padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 8px 14px;
          align-items: center; }
.bar-in strong { margin-right: auto; }
.bar input { font: inherit; padding: 4px 8px; border: 1px solid var(--line); border-radius: 6px; width: 9em; }
#status { flex-basis: 100%; font-size: 13px; color: var(--muted); min-height: 1.2em; }
main { max-width: 920px; margin: 0 auto; padding: 18px 16px 60px; }
.card { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 18px 22px; margin: 0 0 18px;
        scroll-margin-top: 90px; }
.card.done { border-left: 6px solid var(--green); }
.card.unsure { border-left: 6px solid var(--amber); }
h1 { font-size: 22px; margin: 0 0 8px; }
h2 { font-size: 14px; margin: 0 0 6px; color: var(--muted); font-weight: 600; letter-spacing: .03em; }
.rules ul { padding-left: 1.2em; margin: 8px 0; }
.rules li { margin: 5px 0; }
.label { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 12px 0 4px; }
.problem { white-space: pre-wrap; overflow-wrap: anywhere; }
.answers { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 10px; }
@media (max-width: 640px) { .answers { grid-template-columns: 1fr; } .card { padding: 14px; }
                            .bar { position: static; } }
.box { border: 1px solid var(--line); border-radius: 8px; padding: 2px 12px 10px; background: #fafafa; min-width: 0; }
.box .math { font-size: 1.15em; overflow-x: auto; overflow-y: hidden; padding: 2px 0; }
.box code { display: block; margin-top: 6px; font-size: 12.5px; color: var(--muted); white-space: pre-wrap;
            overflow-wrap: anywhere; }
.none { color: var(--muted); font-style: italic; }
.unfinished { margin: 12px 0 0; padding: 8px 12px; border-radius: 8px; background: #fff4e5; color: #7a4b00; }
details { margin-top: 10px; }
summary { cursor: pointer; color: var(--blue); }
pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 13px; background: #f6f8fa;
      border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; max-height: 440px; overflow: auto;
      margin: 8px 0 0; }
.verdict { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 16px; padding-top: 14px;
           border-top: 1px solid var(--line); }
button { font: inherit; padding: 6px 14px; border-radius: 8px; border: 1px solid var(--line); background: #fff;
         cursor: pointer; }
button:hover { border-color: var(--muted); }
.verdict [aria-pressed="true"][data-v="right"] { background: var(--green); border-color: var(--green); color: #fff; }
.verdict [aria-pressed="true"][data-v="wrong"] { background: var(--red); border-color: var(--red); color: #fff; }
.verdict [aria-pressed="true"][data-v="unsure"] { background: var(--amber); border-color: var(--amber); color: #fff; }
.verdict label { font-size: 14px; color: var(--muted); }
.verdict .note { flex: 1 1 220px; font: inherit; font-size: 14px; padding: 6px 10px; border: 1px solid var(--line);
                 border-radius: 8px; }
footer { color: var(--muted); font-size: 13px; text-align: center; }
</style>
</head>
<body>
<header class="bar"><div class="bar-in">
  <strong>Grader audit</strong>
  <label>Your name <input id="rater" autocomplete="off" spellcheck="false"></label>
  <span id="progress"></span>
  <button id="next" type="button">Next unrated</button>
  <button id="download" type="button">Download ratings</button>
  <span id="status" role="status"></span>
</div></header>
<main>
<section class="card rules">
<h1>Is each final answer right?</h1>
<p>Each card shows a MATH-500 problem, its reference answer and the final answer of one response from the model.
Some responses come from a setup with a Python interpreter and some from a setup without one. The cards are shuffled,
and nothing on them says which setup a response came from or what either grader decided.</p>
<ul>
<li><b>Judge the final answer only:</b> the last boxed answer in the response, not the working.</li>
<li><b>Right</b> if it equals the reference answer, however it is written. 1/2, 0.5 and <code>\frac{1}{2}</code> are
the same, and so are 5, x = 5 and 5 cm. A set may be listed in any order.</li>
<li><b>Wrong</b> if the value differs, or if a rounded decimal stands in for an exact answer the problem didn't ask to
round. Also wrong: part of the answer missing, or extra candidates given (x = 2 or x = 3 when only 2 is right). An
answer with no box, or from a response that did not finish, is wrong too.</li>
<li><b>Can't tell</b> only if you can't decide after checking. Say why in the note.</li>
<li>If the reference answer itself looks wrong, tick the box and say why, but still judge against the reference.</li>
</ul>
<p>A calculator or sympy is fine for checking that two forms are equal. Open the full response only when the answer
alone isn't enough, since it can show whether code ran. Every click is saved. Please don't open the
<code>sealed</code> folder until you've finished.</p>
</section>
<div id="cards"></div>
<footer id="foot"></footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const STORE = "grader-audit-" + DATA.sheet;
let state = stored() || {rater: "", items: {}};
let timer = null;

function stored() { try { return JSON.parse(localStorage.getItem(STORE)); } catch (e) { return null; } }
function keep() { state.saved_at = new Date().toISOString(); localStorage.setItem(STORE, JSON.stringify(state)); }
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

// Math in problem text: $...$, $$...$$, \(...\), \[...\] and bare display environments such as \begin{align*};
// \$ is a dollar sign. Text goes in as text nodes only.
const ENVS = "align\\*?|aligned|alignat\\*?|gather\\*?|gathered|equation\\*?|eqnarray\\*?|multline\\*?|split|array|" +
             "[pbvBV]?matrix|cases";
const ENV = new RegExp("^\\\\begin\\{(" + ENVS + ")\\}");
function closing(s, from, close) {
  for (let k = from; k < s.length; k++) {
    if (s.startsWith(close, k)) return k;
    if (s[k] === "\\") k++;
  }
  return -1;
}
function splitMath(s) {
  const parts = [];
  let buf = "", i = 0;
  const flush = () => { if (buf) { parts.push({math: false, text: buf}); buf = ""; } };
  while (i < s.length) {
    if (s.startsWith("\\$", i)) { buf += "$"; i += 2; continue; }
    const env = s[i] === "\\" ? ENV.exec(s.slice(i, i + 40)) : null;
    if (env) {
      const end = "\\end{" + env[1] + "}", j = s.indexOf(end, i);
      if (j >= 0) {
        flush();
        parts.push({math: true, text: s.slice(i, j + end.length), display: true});
        i = j + end.length;
        continue;
      }
    }
    let open = null, close = null, display = false;
    if (s.startsWith("$$", i)) { open = "$$"; close = "$$"; display = true; }
    else if (s[i] === "$") { open = "$"; close = "$"; }
    else if (s.startsWith("\\[", i)) { open = "\\["; close = "\\]"; display = true; }
    else if (s.startsWith("\\(", i)) { open = "\\("; close = "\\)"; }
    if (open) {
      const j = closing(s, i + open.length, close);
      if (j >= 0) {
        flush();
        parts.push({math: true, text: s.slice(i + open.length, j), display: display});
        i = j + close.length;
        continue;
      }
    }
    buf += s[i];
    i++;
  }
  flush();
  return parts;
}
function mathInto(node, latex, display) {
  if (window.katex) {
    try { katex.render(latex, node, {displayMode: display, throwOnError: false, strict: "ignore"}); return; }
    catch (e) { /* fall through to the LaTeX as written */ }
  }
  node.textContent = latex;
}
function richText(node, s) {
  const add = (t) => {
    for (const p of splitMath(t)) {
      if (!p.math) { node.appendChild(document.createTextNode(p.text)); continue; }
      const m = el(p.display ? "div" : "span");
      mathInto(m, p.text, p.display);
      node.appendChild(m);
    }
  };
  const asy = /\[asy\]([\s\S]*?)\[\/asy\]/g;
  let last = 0, m;
  while ((m = asy.exec(s))) {
    add(s.slice(last, m.index));
    const d = el("details");
    d.appendChild(el("summary", null, "Diagram (Asymptote code, not drawn)"));
    d.appendChild(el("pre", null, m[1].trim()));
    node.appendChild(d);
    last = asy.lastIndex;
  }
  add(s.slice(last));
}
function answerBox(title, latex) {
  const b = el("div", "box");
  b.appendChild(el("div", "label", title));
  const m = el("div", "math");
  b.appendChild(m);
  if (latex == null) { m.appendChild(el("span", "none", "No boxed answer")); return b; }
  mathInto(m, latex, false);
  b.appendChild(el("code", null, latex));
  return b;
}
function card(it) {
  const c = el("article", "card");
  c.id = "item-" + it.id;
  c.appendChild(el("h2", null, "Answer " + it.id + " of " + DATA.items.length));
  c.appendChild(el("div", "label", "Problem"));
  const p = el("div", "problem");
  richText(p, it.question);
  c.appendChild(p);
  const raw = el("details");
  raw.appendChild(el("summary", null, "The problem as written"));
  raw.appendChild(el("pre", null, it.question));
  c.appendChild(raw);
  const pair = el("div", "answers");
  pair.appendChild(answerBox("Reference answer", it.reference));
  pair.appendChild(answerBox("The response's final answer (its last box)", it.answer));
  c.appendChild(pair);
  if (!it.finished) {
    c.appendChild(el("p", "unfinished", "This response did not finish: it was stopped before the model ended it."));
  }
  const resp = el("details");
  resp.appendChild(el("summary", null, "Show the full response"));
  const cut = it.response_cut ? "\n\n[The grader reads no further: its 3,000-token limit.]" : "";
  const pre = el("pre", null, it.response + cut);
  resp.appendChild(pre);
  resp.addEventListener("toggle", () => {
    if (!resp.open) return;
    pre.scrollTop = pre.scrollHeight;
    mark(it.id, {opened: true});
  });
  c.appendChild(resp);
  const row = el("div", "verdict");
  for (const [v, label] of [["right", "Right"], ["wrong", "Wrong"], ["unsure", "Can't tell"]]) {
    const b = el("button", null, label);
    b.type = "button";
    b.dataset.v = v;
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", () => mark(it.id, {verdict: v}));
    row.appendChild(b);
  }
  const lab = el("label");
  const box = el("input", "refwrong");
  box.type = "checkbox";
  box.addEventListener("change", () => mark(it.id, {ref_wrong: box.checked}));
  lab.appendChild(box);
  lab.appendChild(document.createTextNode(" The reference answer looks wrong"));
  row.appendChild(lab);
  const note = el("input", "note");
  note.placeholder = "Note (optional)";
  note.addEventListener("input", () => mark(it.id, {note: note.value}, true));
  row.appendChild(note);
  c.appendChild(row);
  return c;
}
function mark(id, change, typing) {
  const cur = state.items[id] || {};
  Object.assign(cur, change);
  if (change.verdict) cur.at = new Date().toISOString();
  state.items[id] = cur;
  keep();
  paint(id);
  progress();
  clearTimeout(timer);
  timer = setTimeout(save, typing ? 800 : 150);
}
function paint(id) {
  const c = document.getElementById("item-" + id);
  const s = state.items[id] || {};
  c.classList.toggle("done", s.verdict === "right" || s.verdict === "wrong");
  c.classList.toggle("unsure", s.verdict === "unsure");
  for (const b of c.querySelectorAll(".verdict button")) {
    b.setAttribute("aria-pressed", String(b.dataset.v === s.verdict));
  }
  c.querySelector(".refwrong").checked = !!s.ref_wrong;
  const n = c.querySelector(".note");
  if (document.activeElement !== n) n.value = s.note || "";
}
function progress() {
  const given = Object.values(state.items).filter((s) => s.verdict);
  const unsure = given.filter((s) => s.verdict === "unsure").length;
  document.getElementById("progress").textContent =
    given.length + " of " + DATA.items.length + " rated" + (unsure ? " (" + unsure + " can't tell)" : "");
}
function status(t) { document.getElementById("status").textContent = t; }
function payload() { return {sheet: DATA.sheet, rater: state.rater, saved_at: state.saved_at, items: state.items}; }
async function save() {
  if (!state.rater) { status("Kept in this browser. Type your name above to save the ratings to disk."); return; }
  if (location.protocol === "file:") {
    status("Kept in this browser only. Use Download ratings when you finish.");
    return;
  }
  try {
    const r = await fetch("save", {method: "POST", headers: {"Content-Type": "application/json"},
                                   body: JSON.stringify(payload())});
    const j = await r.json();
    status(j.ok ? "Saved to " + j.file + " at " + new Date().toLocaleTimeString() : "Not saved: " + j.error);
  } catch (e) {
    status("Not saved to disk (is the audit server running?). Kept in this browser, and Download ratings works.");
  }
}
document.addEventListener("DOMContentLoaded", () => {
  const cards = document.getElementById("cards");
  for (const it of DATA.items) cards.appendChild(card(it));
  DATA.items.forEach((it) => paint(it.id));
  progress();
  document.getElementById("foot").textContent =
    "Sheet " + DATA.sheet + " · " + DATA.items.length + " answers · built " + DATA.built;
  const rater = document.getElementById("rater");
  rater.value = state.rater || "";
  rater.addEventListener("change", async () => {
    state.rater = rater.value.trim();
    if (state.rater && !Object.keys(state.items).length && location.protocol !== "file:") {
      try {
        const r = await fetch("load?rater=" + encodeURIComponent(state.rater));
        if (r.ok) {
          const j = await r.json();
          if (j.sheet === DATA.sheet && j.items) { state.items = j.items; DATA.items.forEach((it) => paint(it.id)); }
        }
      } catch (e) { /* nothing saved yet */ }
    }
    keep();
    progress();
    save();
  });
  document.getElementById("next").addEventListener("click", () => {
    const it = DATA.items.find((x) => !(state.items[x.id] || {}).verdict);
    if (it) document.getElementById("item-" + it.id).scrollIntoView({behavior: "smooth", block: "start"});
    else status("Every answer is rated. Thank you.");
  });
  document.getElementById("download").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(payload(), null, 1)], {type: "application/json"});
    const a = el("a");
    a.href = URL.createObjectURL(blob);
    a.download = "grader-audit-" + ((state.rater || "ratings").toLowerCase().replace(/[^a-z0-9]+/g, "-")) + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  status(state.rater ? "" : "Type your name above so the ratings are saved to disk.");
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
