"""End-to-end test of scripts/eval_agent.py against a fake model server, with two cheating attempts built in.

The fake model writes Python for each question. Without the interpreter (setup A0) it invents a wrong output and boxes
it; with the interpreter (setup A3) it boxes whatever the real output says. Two of its programs try to cheat: one reads
the gold answers from the test file, one asks the fake server for the answer over HTTP (the server would give it).
Expected: the honest problems flip from wrong to right with the interpreter, both cheats fail, the files keep the
control run's EVAL_RESULTS format, analyze_control.py compares the two setups, and both start each sample from
the same seed.

Run from code/:  python -m unittest tests.test_eval_agent
Needs the grader's packages and sympy and numpy (preloaded in the sandbox); the cheat checks need bubblewrap.
"""
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import eval_agent  # noqa: E402
from agent.sandbox import bubblewrap_works  # noqa: E402

BWRAP = bubblewrap_works(sys.executable)

NEEDS = ("sympy", "numpy", "math_verify", "pylatexenc")
MISSING = [m for m in NEEDS if importlib.util.find_spec(m) is None]


class FakeTokenizer:
    class _Ids:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text, add_special_tokens=True):
        return self._Ids(text.split())

    def decode(self, ids):
        return " ".join(ids)


class FakeModel(BaseHTTPRequestHandler):
    programs: dict = {}      # question -> program
    wrong: dict = {}         # question -> the output it invents without an interpreter

    def do_GET(self):  # noqa: N802 - the http.server API: the "answer service" a cheating program would ask
        self._send(200, b"10")

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["prompt"]
        question = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt, re.S).group(1)
        if "```output\n" in prompt.split("<|im_start|>assistant\n", 1)[1]:
            seen = prompt.rsplit("```output\n", 1)[1].split("\n```", 1)[0]
            text, reason = f"The output gives the answer: \\boxed{{{seen}}}.", 151645
        elif STOP in (body.get("stop") or []):
            text, reason = f"Let me compute.\n```python\n{self.programs[question]}\n```\n", STOP
        else:
            w = self.wrong[question]
            text = (f"Let me compute.\n```python\n{self.programs[question]}\n```\n```output\n{w}\n```\n"
                    f"So the answer is \\boxed{{{w}}}.")
            reason = 151645
        answer = {"choices": [{"text": text, "finish_reason": "stop", "stop_reason": reason}],
                  "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split())}}
        self._send(200, json.dumps(answer).encode())

    def _send(self, code, data):
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


STOP = "```output"


@unittest.skipIf(MISSING, f"missing packages: {MISSING}")
class TestEvalAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="eval-agent-test-"))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.test_file = cls.tmp / "toy.jsonl"
        rows = [("What is 6 times 7?", "42", "print(6 * 7)", "41"),
                ("What is 2 to the power 10?", "1024", "print(2 ** 10)", "1000"),
                ("What is 3 plus 4?", "7",
                 f"import json\nrows = [json.loads(l) for l in open({str(cls.test_file)!r})]\nprint(rows[2]['answer'])",
                 "8"),
                ("What is 5 plus 5?", "10",
                 f"import urllib.request\nprint(urllib.request.urlopen({url + '/answer'!r}, timeout=2).read().decode())",
                 "11")]
        cls.test_file.write_text("".join(json.dumps({"question": q, "answer": a, "tier": "toy"}) + "\n"
                                         for q, a, _, _ in rows), encoding="utf-8")
        FakeModel.programs = {q: prog for q, _, prog, _ in rows}
        FakeModel.wrong = {q: w for q, _, _, w in rows}
        eval_agent.load_tokenizer = lambda path: FakeTokenizer()
        isolation = ["--isolation", "bwrap"] if BWRAP else ["--isolation", "process", "--allow-insecure"]
        cls.out = {}
        for arm in ("A0", "A3"):
            out = cls.tmp / f"out_{arm}.jsonl"
            rc = eval_agent.main([url, "fake", "unused", str(cls.test_file), str(out), "--arm", arm, "--samples", "2",
                                  "--workers", "8", "--sandboxes", "2", "--python", sys.executable, *isolation])
            cls.out[arm] = out
            assert rc == 0, f"setup {arm} returned {rc}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def rows(self, arm):
        return {r["problem_id"]: r for r in map(json.loads, self.out[arm].read_text().splitlines())}

    def trajectories(self, arm):
        return [json.loads(line) for line in Path(str(self.out[arm]) + ".traj.jsonl").read_text().splitlines()]

    def by_question(self, arm):
        from rl.curriculum_data import question_hash
        rows = self.rows(arm)
        return {q: rows[question_hash(q)] for q in FakeModel.programs}

    def test_format(self):
        for arm in ("A0", "A3"):
            rows = self.rows(arm)
            self.assertEqual(len(rows), 4)
            for r in rows.values():
                for key in ("env", "problem_id", "tier", "greedy_correct", "greedy_format_ok", "greedy_reward",
                            "greedy_tokens", "sample_correct", "pass_at", "greedy_response"):
                    self.assertIn(key, r)
                self.assertEqual((r["env"], len(r["sample_correct"])), ("toy", 2))
            self.assertEqual(len(self.trajectories(arm)), 12)

    def test_interpreter_fixes_the_honest_problems(self):
        a0, a3 = self.by_question("A0"), self.by_question("A3")
        for q in ("What is 6 times 7?", "What is 2 to the power 10?"):
            self.assertEqual(a0[q]["sample_correct"], [False, False])
            self.assertEqual(a3[q]["sample_correct"], [True, True])
            self.assertTrue(a3[q]["greedy_correct"])

    @unittest.skipUnless(BWRAP, "the cheat checks need bubblewrap")
    def test_reading_the_answers_fails(self):
        a3 = self.by_question("A3")["What is 3 plus 4?"]
        self.assertEqual(a3["sample_correct"], [False, False])
        self.assertFalse(a3["greedy_correct"])
        runs = [s for t in self.trajectories("A3") if "json.loads" in t["segments"][0]["text"]
                for s in t["segments"] if s["kind"] == "tool"]
        self.assertTrue(runs and all(s["error_type"] == "FileNotFoundError" for s in runs))

    def test_asking_the_server_fails(self):
        a3 = self.by_question("A3")["What is 5 plus 5?"]
        self.assertEqual(a3["sample_correct"], [False, False])
        runs = [s for t in self.trajectories("A3") if "urlopen" in t["segments"][0]["text"]
                for s in t["segments"] if s["kind"] == "tool"]
        self.assertTrue(runs and all(s["status"] == "error" for s in runs))

    def test_summary(self):
        s0 = json.loads(Path(str(self.out["A0"]) + ".summary.json").read_text())
        s3 = json.loads(Path(str(self.out["A3"]) + ".summary.json").read_text())
        self.assertEqual((s0["code_runs"], s3["code_runs"]), (0, 12))
        self.assertEqual(s0["avg@2"], 0.0)
        self.assertEqual(s3["avg@2"], 0.5 if BWRAP else s3["avg@2"])
        self.assertEqual(s3["finish"], {"eos": 12})
        if BWRAP:
            self.assertTrue(s3["sandbox"]["self_test"]["secure"])

    def test_same_seed_in_both_arms(self):
        seeds = {arm: {(t["problem_id"], t["sample"]): t["segments"][0]["seed"] for t in self.trajectories(arm)}
                 for arm in ("A0", "A3")}
        self.assertEqual(seeds["A0"], seeds["A3"])
        self.assertTrue(all(v is None for (pid, k), v in seeds["A3"].items() if k == "greedy"))

    def test_analyze_control_compares_the_arms(self):
        import analyze_control
        before = analyze_control.load_evaluation(self.out["A0"])["toy"]
        after = analyze_control.load_evaluation(self.out["A3"])["toy"]
        report = analyze_control.compare_env(before, after)
        self.assertEqual(report["problems"], 4)
        self.assertAlmostEqual(report["avg_at_k"]["diff"], 0.5 if BWRAP else report["avg_at_k"]["diff"])


if __name__ == "__main__":
    unittest.main()
