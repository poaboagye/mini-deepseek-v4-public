"""Unit tests for the agent loop (agent/harness.py), with a scripted model and a fake interpreter: the exact text
inserted after a code call (Qwen2.5-Math's format), the call budget and what happens at it, the token cap, that the
setup without an interpreter sends no stop string, that inserted outputs never reach the graded text, the seeds, ToRA's
block rule, the fallback state rule, and the HTTP client against a local fake server.

Run from code/:  python -m unittest tests.test_agent_harness
"""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.harness import (ARMS, STOP_CODE, Completion, InfraError, call_seed, cumulative_program,  # noqa: E402
                           extract_last_program, http_completer, run_trajectory)
from agent.sandbox import Execution  # noqa: E402

PROMPT = "<|im_start|>user\nWhat is 2 cubed?<|im_end|>\n<|im_start|>assistant\n"
CODE_TURN = "Let me compute.\n```python\nprint(2 ** 3)\n```\n"


def tool(text: str) -> Completion:
    return Completion(text, "stop", STOP_CODE, 10, 5)


def final(text: str) -> Completion:
    return Completion(text, "stop", 151645, 10, 5)


class Scripted:
    """A fake model: returns the scripted completions in order and records every request."""

    def __init__(self, *completions):
        self.completions, self.requests = list(completions), []

    def __call__(self, prompt, max_tokens, params, stop):
        self.requests.append({"prompt": prompt, "max_tokens": max_tokens, "params": dict(params), "stop": list(stop)})
        return self.completions.pop(0)


class FakeExecutor:
    def __init__(self, observation="8", status="ok", error_type=None):
        self.result = Execution(observation, status, error_type, len(observation), 0.01, 0.01, "on")
        self.codes = []

    def __call__(self, code):
        self.codes.append(code)
        return self.result


def run(arm, model, executor=None, count=lambda s: len(s) // 4, seq_cap=3584, state="newest"):
    return run_trajectory(PROMPT, complete=model, count_tokens=count, execute=executor or FakeExecutor(),
                          arm=ARMS[arm], params={"temperature": 1.0}, seed_for=lambda call: 1000 + call,
                          seq_cap=seq_cap, state=state)


class TestExtraction(unittest.TestCase):
    def test_last_block(self):
        text = "```python\na = 1\n```\n```output\n1\n```\nthen\n```python\nb = 2\nprint(b)\n```\n"
        self.assertEqual(extract_last_program(text), "b = 2\nprint(b)\n")

    def test_unclosed_block_still_runs(self):
        self.assertEqual(extract_last_program("x\n```python\nprint(1)\n").strip(), "print(1)")

    def test_no_block(self):
        self.assertEqual(extract_last_program("no code here"), "")

    def test_cumulative_rule(self):
        history = [("import math\nx = 3\nprint(x)\nfor i in range(2):\n    print(i)\n", "ok"),
                   ("import sympy\nbad(", "error")]
        program = cumulative_program(history, "print(x + 1)\n")
        self.assertIn("import sympy", program)
        self.assertNotIn("bad(", program)
        self.assertIn("x = 3\npass\nfor i in range(2):\n    pass", program)
        self.assertTrue(program.endswith("print(x + 1)\n"))
        compile(program, "<test>", "exec")      # still valid Python (Qwen's deletion can leave an empty loop)


class TestLoop(unittest.TestCase):
    def test_no_interpreter_arm_sends_no_stop_and_runs_nothing(self):
        model = Scripted(final("```python\nprint(2 ** 3)\n```\n```output\n9\n```\nSo \\boxed{9}."))
        ex = FakeExecutor()
        t = run("A0", model, ex)
        self.assertEqual(model.requests[0]["stop"], [])
        self.assertEqual(ex.codes, [])
        self.assertEqual((t["finish"], t["runs"]), ("eos", 0))
        self.assertIn("\\boxed{9}", t["model_text"])

    def test_code_call_inserts_the_real_output_in_qwens_format(self):
        model = Scripted(tool(CODE_TURN), final("So the answer is \\boxed{8}."))
        ex = FakeExecutor("8")
        t = run("A3", model, ex)
        inserted = "\n```output\n8\n```\n"
        self.assertEqual(t["full_text"], CODE_TURN.rstrip() + inserted + "So the answer is \\boxed{8}.")
        self.assertEqual(model.requests[0]["stop"], [STOP_CODE])
        self.assertEqual(model.requests[1]["prompt"], PROMPT + CODE_TURN.rstrip() + inserted)
        self.assertEqual(ex.codes, ["print(2 ** 3)\n"])
        self.assertEqual((t["finish"], t["runs"], t["calls"]), ("eos", 1, 2))

    def test_inserted_output_is_never_graded(self):
        model = Scripted(tool(CODE_TURN), final("I am not sure."))
        t = run("A3", model, FakeExecutor("\\boxed{8}"))
        self.assertIn("\\boxed{8}", t["full_text"])
        self.assertNotIn("\\boxed", t["model_text"])

    def test_one_run_budget(self):
        model = Scripted(tool(CODE_TURN), tool("Check again.\n```python\nprint(8)\n```\n"))
        ex = FakeExecutor()
        t = run("A1", model, ex)
        self.assertEqual((t["finish"], t["runs"], len(ex.codes)), ("call_limit", 1, 1))

    def test_three_run_budget(self):
        model = Scripted(*[tool(CODE_TURN) for _ in range(4)])
        ex = FakeExecutor()
        t = run("A3", model, ex)
        self.assertEqual((t["finish"], t["runs"], len(ex.codes), t["calls"]), ("call_limit", 3, 3, 4))

    def test_token_cap(self):
        model = Scripted(Completion("a" * 40, "length", None, 10, 7))
        t = run("A3", model, seq_cap=100, count=lambda s: 60)
        self.assertEqual(model.requests[0]["max_tokens"], 40)
        self.assertEqual(t["finish"], "cap")

    def test_cap_reached_after_an_output(self):
        model = Scripted(tool(CODE_TURN))
        lengths = iter([50, 100])
        t = run("A3", model, count=lambda s: next(lengths, 100), seq_cap=100)
        self.assertEqual((t["finish"], t["runs"]), ("cap", 1))

    def test_seeds_per_call(self):
        model = Scripted(tool(CODE_TURN), final("\\boxed{8}"))
        run("A3", model)
        self.assertEqual([r["params"]["seed"] for r in model.requests], [1000, 1001])

    def test_empty_call_is_counted(self):
        model = Scripted(tool("I will run code.\n"), final("\\boxed{8}"))
        ex = FakeExecutor("Done")
        t = run("A3", model, ex)
        self.assertEqual((ex.codes, t["empty_calls"]), ([""], 1))

    def test_error_counts(self):
        model = Scripted(tool(CODE_TURN), final("\\boxed{8}"))
        t = run("A3", model, FakeExecutor("NameError: name 'x' is not defined", "error", "NameError"))
        self.assertEqual((t["errors"], t["name_errors"]), (1, 1))


class TestSeeds(unittest.TestCase):
    def test_stable_and_distinct(self):
        self.assertEqual(call_seed(0, "p", 3, 0), call_seed(0, "p", 3, 0))
        self.assertEqual(len({call_seed(0, "p", k, c) for k in range(16) for c in range(4)}), 64)
        self.assertNotEqual(call_seed(0, "p", 0, 0), call_seed(1, "p", 0, 0))


class _FakeServer(BaseHTTPRequestHandler):
    plan: list = []
    bodies: list = []

    def do_POST(self):  # noqa: N802 - the http.server API
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        code, payload = type(self).plan.pop(0)
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class TestHttpCompleter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeServer.plan, _FakeServer.bodies = [], []

    OK = {"choices": [{"text": "x", "finish_reason": "stop", "stop_reason": STOP_CODE}],
          "usage": {"prompt_tokens": 12, "completion_tokens": 3}}

    def test_request_and_answer(self):
        _FakeServer.plan = [(200, self.OK)]
        c = http_completer(self.url, "m")("hi", 50, {"temperature": 1.0, "seed": 7}, [STOP_CODE])
        self.assertEqual((c.text, c.finish_reason, c.stop_reason, c.prompt_tokens, c.completion_tokens),
                         ("x", "stop", STOP_CODE, 12, 3))
        body = _FakeServer.bodies[0]
        self.assertEqual((body["stop"], body["max_tokens"], body["seed"], body["stop_token_ids"]),
                         ([STOP_CODE], 50, 7, [151645, 151643]))

    def test_no_stop_key_without_an_interpreter(self):
        _FakeServer.plan = [(200, self.OK)]
        http_completer(self.url, "m")("hi", 50, {}, [])
        self.assertNotIn("stop", _FakeServer.bodies[0])

    def test_server_errors_are_retried(self):
        _FakeServer.plan = [(500, {"error": "busy"}), (200, self.OK)]
        c = http_completer(self.url, "m", backoff=0.01)("hi", 5, {}, [])
        self.assertEqual((c.text, len(_FakeServer.bodies)), ("x", 2))

    def test_bad_requests_are_not_retried(self):
        _FakeServer.plan = [(400, {"error": "bad"}), (200, self.OK)]
        with self.assertRaises(InfraError):
            http_completer(self.url, "m", backoff=0.01)("hi", 5, {}, [])
        self.assertEqual(len(_FakeServer.bodies), 1)


if __name__ == "__main__":
    unittest.main()
