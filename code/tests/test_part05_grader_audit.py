"""Tests for scripts/part05_grader_audit.py: the draw, the sheet's blindness, the scoring, and the local server."""
import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import part05_grader_audit as au  # noqa: E402


def frame(problems: int = 20, samples: int = 8) -> dict[str, list[tuple]]:
    return {s: [("math500", s, f"p{j:02d}", k) for j in range(problems) for k in range(samples)] for s in ("A0", "A3")}


def graded(box="5", ours=True, mv=True, finished=True, truncated=False, text="... so \\boxed{5}") -> dict:
    return {"text": text, "truncated": truncated, "finished": finished, "box": box, "ours": ours, "math_verify": mv}


def sheet_data(html: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))


class TestTheDraw(unittest.TestCase):
    def test_fixed_balanced_and_shuffled(self):
        f = frame()
        disagree = [f["A3"][5], ("math500", "A1", "p03", 6)]
        picked = au.select(f, disagree, per_setup=10, seed=0)
        self.assertEqual(picked, au.select(f, disagree, per_setup=10, seed=0))
        self.assertNotEqual(picked, au.select(f, disagree, per_setup=10, seed=1))
        keys = [k for k, _ in picked]
        self.assertEqual(len(keys), len(set(keys)))
        for setup in ("A0", "A3"):
            self.assertEqual(sum("random" in r and k[1] == setup for k, r in picked), 10)
        roles = dict(picked)
        self.assertEqual(roles[("math500", "A1", "p03", 6)], ["graders disagree"])
        self.assertIn("graders disagree", roles[f["A3"][5]])
        self.assertNotEqual(keys, sorted(keys))

    def test_a_drawn_disagreement_is_shown_once(self):
        f = frame(problems=2, samples=2)
        picked = au.select(f, [f["A0"][1]], per_setup=4, seed=0)
        self.assertEqual(len(picked), 8)
        self.assertEqual(dict(picked)[f["A0"][1]], ["random", "graders disagree"])


class TestTheSheet(unittest.TestCase):
    def test_no_setup_and_no_verdict(self):
        item = au.sheet_item(1, {"question": "What is $2+3$?", "answer": "5"}, graded(), "full transcript")
        self.assertEqual(tuple(item), au.SHEET_FIELDS)
        self.assertEqual(item["response"], "full transcript")
        html = au.page([item], "abc123", "2026-12-19 22:00 UTC")
        self.assertEqual(sheet_data(html)["items"], [item])
        for word in ("A0", "A3", "math_verify", '"ours"', "correct", "problem_id"):
            self.assertNotIn(word, html)

    def test_a_long_answer_shows_what_the_grader_read(self):
        item = au.sheet_item(2, {"question": "q", "answer": 1}, graded(truncated=True, finished=False, text="cut"), "x")
        self.assertEqual((item["response"], item["response_cut"], item["reference"]), ("cut", True, "1"))

    def test_the_data_cannot_close_its_script_tag(self):
        nasty = "</script><script>alert(1)</script> & <b>"
        item = au.sheet_item(1, {"question": nasty, "answer": "5"}, graded(), nasty)
        html = au.page([item], "abc123", "now")
        self.assertEqual(html.count("</script>"), au.SHEET_HTML.count("</script>"))
        self.assertEqual(sheet_data(html)["items"][0]["question"], nasty)


KEY = {"sheet_id": "abc123", "effect_ours_points": 7.75, "items": [
    {"id": 1, "roles": ["random"], "setup": "A0", "problem_id": "p1", "sample": 0, "reference": "5", "box": "5",
     "finished": True, "ours": True, "math_verify": True},
    {"id": 2, "roles": ["random"], "setup": "A0", "problem_id": "p2", "sample": 1, "reference": "1/2", "box": "0.5",
     "finished": True, "ours": False, "math_verify": False},
    {"id": 3, "roles": ["random"], "setup": "A3", "problem_id": "p3", "sample": 2, "reference": "2", "box": "2, 3",
     "finished": True, "ours": True, "math_verify": True},
    {"id": 4, "roles": ["random"], "setup": "A3", "problem_id": "p4", "sample": 3, "reference": "7", "box": "8",
     "finished": True, "ours": False, "math_verify": False},
    {"id": 5, "roles": ["graders disagree"], "setup": "A1", "problem_id": "p5", "sample": 6, "reference": "-4",
     "box": "x = -4 \\text{ and } x = 1", "finished": True, "ours": True, "math_verify": False}]}
RATINGS = {"1": {"verdict": "right"}, "2": {"verdict": "right", "ref_wrong": True, "note": "same number"},
           "3": {"verdict": "wrong", "opened": True, "note": "two candidates"}, "4": {"verdict": "unsure"},
           "5": {"verdict": "wrong"}}


class TestTheScore(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(au.kappa([(True, True), (False, False)]), 1.0)
        self.assertAlmostEqual(au.kappa([(True, True), (False, False), (True, False), (False, True)]), 0.0)
        self.assertIsNone(au.kappa([(True, True), (True, True)]))
        self.assertIsNone(au.kappa([]))

    def test_compare_reads_the_direction(self):
        c = au.compare([(True, True, True), (False, True, False), (True, False, False), (False, False, False)])
        self.assertEqual((c["agree"], c["false_acceptances"], c["false_rejections"]), (2, 1, 1))
        self.assertEqual((c["grader_accepted"], c["grader_rejected"], c["agree_math_verify"]), (2, 2, 3))
        self.assertEqual(c["agree_wilson95"], list(au.wilson_interval(2, 4)))
        self.assertIsNone(au.compare([])["agree_wilson95"])

    def test_rater_report(self):
        r = au.rater_report(KEY, RATINGS)
        self.assertEqual((r["rated"], r["of"], r["missing"], r["cant_tell"]), (5, 5, [], [4]))
        s = r["random_sample"]
        self.assertEqual((s["all"]["answers"], s["all"]["agree"]), (3, 1))
        self.assertEqual((s["all"]["false_acceptances"], s["all"]["false_rejections"]), (1, 1))
        self.assertEqual((s["A0"]["person_right"], s["A0"]["grader_right"], s["A3"]["answers"]), (2, 1, 1))
        # A0's person-based score is 50 points above the grader's on these answers, A3's is 100 below.
        self.assertAlmostEqual(s["effect_shift_points"], -150.0)
        self.assertAlmostEqual(s["effect_points"]["corrected"], 7.75 - 150.0)
        self.assertEqual(r["graders_disagree"], [{"id": 5, "setup": "A1", "grader": True, "math_verify": False,
                                                  "person": False}])
        self.assertEqual([(d["id"], d["direction"]) for d in r["disagreements_with_grader"]],
                         [(2, "false rejection"), (3, "false acceptance"), (5, "false acceptance")])
        self.assertEqual(r["reference_flags"], [{"id": 2, "problem_id": "p2", "note": "same number"}])
        self.assertEqual(r["opened_response"], {"A0": 0, "A1": 0, "A3": 1})
        self.assertEqual(r["printed_rule"]["unfinished"], [])
        self.assertEqual(r["printed_rule"]["random_sample"], s)

    def test_the_printed_rule_makes_an_unfinished_answer_wrong(self):
        key = json.loads(json.dumps(KEY))
        key["items"][0]["finished"] = False  # answer 1: the person and the grader both say right
        r = au.rater_report(key, RATINGS)
        self.assertEqual(r["random_sample"]["all"]["agree"], 1)  # the box rule ignores the ending
        p = r["printed_rule"]
        self.assertEqual(p["unfinished"], [1])
        self.assertEqual((p["random_sample"]["all"]["agree"], p["random_sample"]["all"]["false_acceptances"]), (0, 2))
        self.assertEqual(p["random_sample"]["A0"]["person_right"], 1)
        self.assertIn("under the printed rule", au.summary({"sheet_id": "abc123", "items": 5, "raters": {"one": r},
                                                            "between_raters": []}))

    def test_score_reads_every_rater_and_checks_the_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp)
            (audit / "sealed").mkdir()
            (audit / "ratings").mkdir()
            (audit / "sealed" / "key.json").write_text(json.dumps(KEY))
            other = dict(RATINGS, **{"3": {"verdict": "right"}})
            for name, items in (("one", RATINGS), ("two", other)):
                (audit / "ratings" / f"{name}.json").write_text(json.dumps({"sheet": "abc123", "items": items}))
            report = au.score(audit)
            self.assertEqual(sorted(report["raters"]), ["one", "two"])
            self.assertEqual(report["between_raters"][0]["answers"], 4)
            self.assertEqual(report["between_raters"][0]["agree"], 3)
            self.assertIn("one: 5 of 5 rated", au.summary(report))
            (audit / "ratings" / "three.json").write_text(json.dumps({"sheet": "zzz", "items": {}}))
            with self.assertRaises(SystemExit):
                au.score(audit)


class TestTheServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.audit = Path(self.tmp.name)
        (self.audit / "sheet").mkdir()
        (self.audit / "sheet" / "index.html").write_text("<p>the sheet</p>")
        (self.audit / "sealed").mkdir()
        (self.audit / "sealed" / "key.json").write_text("{}")
        self.server = au.make_server(self.audit, 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def post(self, body: bytes, kind="application/json", origin=None) -> tuple[int, dict]:
        req = urllib.request.Request(self.url + "/save", data=body, headers={"Content-Type": kind}, method="POST")
        if origin:
            req.add_header("Origin", origin)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_saves_loads_and_refuses_other_sites(self):
        body = json.dumps({"sheet": "abc123", "rater": "Rater One.", "items": {"1": {"verdict": "right"}}}).encode()
        self.assertEqual(self.post(body, origin=self.url), (200, {"ok": True, "file": "ratings/rater-one.json",
                                                                 "items": 1}))
        saved = json.loads((self.audit / "ratings" / "rater-one.json").read_text())
        self.assertEqual(saved["items"], {"1": {"verdict": "right"}})
        with urllib.request.urlopen(self.url + "/load?rater=rater%20one") as r:
            self.assertEqual(json.loads(r.read())["sheet"], "abc123")
        with urllib.request.urlopen(self.url + "/") as r:
            self.assertIn(b"the sheet", r.read())
        self.assertEqual(self.post(body, origin="http://elsewhere.example")[0], 403)
        self.assertEqual(self.post(body, kind="text/plain")[0], 415)
        self.assertEqual(self.post(b"{not json")[0], 400)
        self.assertEqual(self.post(json.dumps({"rater": "", "items": {}}).encode())[0], 400)
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(self.url + "/../sealed/key.json")
        self.assertEqual(e.exception.code, 404)

    def test_rater_slug(self):
        self.assertEqual(au.rater_slug("Rater One."), "rater-one")
        self.assertEqual(au.rater_slug("  "), "")


if __name__ == "__main__":
    unittest.main()
