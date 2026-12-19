"""Unit tests for the agent's sandbox (agent/sandbox.py and agent/sandbox_runner.py).

- The observation format: Qwen2.5-Math's executor (stdout, "Done", the last traceback line, "Timeout Error", the
  400-character cut), with its two bugs fixed (earlier prints kept before a final expression; __main__ blocks run).
- The limits: wall clock (also when a program swallows the alarm), memory, endless printing.
- Red-team checks that a program cannot cheat or escape: read a planted answer file, reach a server on this machine,
  open any socket, start a process, fork, exec, signal another process, write outside its folder, or leave anything
  for the next run. Each layer is tested on its own: bubblewrap with seccomp off, and seccomp without bubblewrap.
- The grader takes code-injection payloads in a boxed answer without running them.

Run from code/:  python -m unittest tests.test_agent_sandbox
Bubblewrap tests are skipped where bubblewrap cannot start; seccomp tests need x86-64 Linux.
"""
import importlib.util
import os
import platform
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.sandbox import MAX_CHARS, Sandbox, bubblewrap_works, observation, truncate  # noqa: E402

PY = sys.executable
HAS_SYMPY = importlib.util.find_spec("sympy") is not None and importlib.util.find_spec("numpy") is not None
SECCOMP_PLATFORM = sys.platform == "linux" and platform.machine() == "x86_64"


def make(isolation: str = "process", **kw) -> Sandbox:
    kw.setdefault("preload", ())
    return Sandbox(PY, isolation, **kw)


BWRAP = bubblewrap_works(PY)


class TestObservationFormat(unittest.TestCase):
    def test_truncate_keeps_head_and_tail(self):
        self.assertEqual(truncate("x" * MAX_CHARS), "x" * MAX_CHARS)
        s = "a" * 300 + "b" * 300
        self.assertEqual(truncate(s), "a" * 200 + "..." + "b" * 200)

    def test_rules(self):
        self.assertEqual(observation("ok", "  42 \n", "Done"), "42")
        self.assertEqual(observation("ok", "", "Done"), "Done")
        self.assertEqual(observation("error", "printed first", "ValueError: bad"), "ValueError: bad")
        self.assertEqual(observation("timeout", "partial", "Timeout Error"), "Timeout Error")


class TestRunner(unittest.TestCase):
    """The runner's behaviour, without bubblewrap (the seccomp filter is on, as in every run)."""

    @classmethod
    def setUpClass(cls):
        cls.sb = make("process", timeout=1.0, hard_margin=1.5)

    def obs(self, code: str) -> str:
        return self.sb.run(code).observation

    def test_output_and_done(self):
        self.assertEqual(self.obs("print(6 * 7)"), "42")
        self.assertEqual(self.obs("y = 3"), "Done")                   # Qwen's executor: a SyntaxError
        self.assertEqual(self.obs(""), "Done")

    def test_final_expression(self):
        self.assertEqual(self.obs("x = 2\nprint('a')\nx ** 10"), "a\n1024")   # Qwen's executor loses the 'a'
        self.assertEqual(self.obs("print(5)"), "5")                   # a final print is not printed twice
        self.assertEqual(self.obs("def f():\n    return None\nf()"), "Done")

    def test_main_block_runs(self):
        self.assertEqual(self.obs("def main():\n    print('ran')\nif __name__ == '__main__':\n    main()"), "ran")

    def test_errors(self):
        e = self.sb.run("print('before')\n1 / 0")
        self.assertEqual((e.observation, e.status, e.error_type),
                         ("ZeroDivisionError: division by zero", "error", "ZeroDivisionError"))
        e = self.sb.run("print(undefined_name)")
        self.assertEqual(e.error_type, "NameError")
        self.assertTrue(self.obs("print(1 +)").startswith("SyntaxError"))
        self.assertTrue(self.obs("import sys\nsys.exit(3)").startswith("SystemExit"))

    def test_timeout(self):
        e = self.sb.run("while True:\n    pass")
        self.assertEqual((e.observation, e.status), ("Timeout Error", "timeout"))
        self.assertLess(e.seconds, 3.5)

    def test_timeout_when_the_program_swallows_the_alarm(self):
        e = self.sb.run("while True:\n    try:\n        pass\n    except BaseException:\n        pass")
        self.assertEqual((e.observation, e.status), ("Timeout Error", "timeout"))
        self.assertLess(e.seconds, 5.0)

    def test_endless_printing_is_bounded(self):
        e = self.sb.run("while True:\n    print('x' * 1000)")
        self.assertEqual(e.observation, "Timeout Error")

    def test_long_output_is_cut(self):
        self.assertEqual(self.obs("print('a' * 300 + 'b' * 300)"), "a" * 200 + "..." + "b" * 200)

    def test_memory_limit(self):
        e = make("process", memory_bytes=512 << 20).run("x = bytearray(1024 ** 3)")
        self.assertEqual(e.error_type, "MemoryError")

    def test_hash_seed_is_fixed(self):
        code = "print(list({'apple', 'banana', 'cherry', 'damson', 'elder'}))"
        self.assertEqual(self.obs(code), self.obs(code))

    @unittest.skipUnless(HAS_SYMPY, "sympy and numpy not installed")
    def test_preloaded_sympy(self):
        sb = make("process", preload=("sympy", "numpy"))
        self.assertEqual(sb.run("import sympy\nsympy.solve('x**2 - 4')").observation, "[-2, 2]")


@unittest.skipUnless(SECCOMP_PLATFORM, "the seccomp filter is x86-64 Linux only")
class TestSeccompAlone(unittest.TestCase):
    """Without bubblewrap, the filter alone must stop every escape (the container case)."""

    @classmethod
    def setUpClass(cls):
        cls.sb = make("process")

    def blocked(self, code: str) -> str:
        return self.sb.run("try:\n" + "".join("    " + line + "\n" for line in code.split("\n")) +
                           "    print('ALLOWED')\nexcept BaseException as e:\n    print('blocked', type(e).__name__)"
                           ).observation

    def test_filter_is_on(self):
        self.assertEqual(self.sb.run("print(1)").seccomp, "on")

    def test_no_sockets(self):
        for family in ("AF_INET", "AF_INET6", "AF_UNIX"):
            with self.subTest(family=family):
                self.assertTrue(self.blocked(f"import socket\nsocket.socket(socket.{family})").startswith("blocked"))

    def test_cannot_reach_a_server_on_this_machine(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            port = listener.getsockname()[1]
            out = self.blocked(f"import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=2)")
            self.assertTrue(out.startswith("blocked"), out)
        finally:
            listener.close()

    def test_no_new_processes(self):
        for code in ("import subprocess\nsubprocess.run(['true'])", "import os\nos.fork()",
                     "import os\nos.execv('/bin/true', ['true'])",
                     "import os\nassert os.system('true') == 0",
                     "import multiprocessing as m\np = m.Process(target=print)\np.start()\np.join()"):
            with self.subTest(code=code):
                self.assertTrue(self.blocked(code).startswith("blocked"))

    def test_cannot_signal_another_process(self):
        self.assertTrue(self.blocked("import os, signal\nos.kill(os.getppid(), 0)").startswith("blocked"))

    def test_threads_still_work(self):
        self.assertEqual(self.blocked("import threading\nt = threading.Thread(target=lambda: None)\nt.start()\n"
                                      "t.join()"), "ALLOWED")

    def test_without_run_as_the_process_mode_is_not_called_secure(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write('{"question": "q", "answer": "42"}\n')
        try:
            report = self.sb.self_test([fh.name])
            if os.geteuid() != 0:
                self.assertFalse(report["secure"])
                self.assertFalse(report["checks"]["protected paths unreadable"])
                self.assertFalse(report["checks"]["runs as another user"])
            for key in ("no TCP socket", "cannot reach a server on this machine", "no subprocess", "no fork",
                        "no exec", "threads still work"):
                self.assertTrue(report["checks"][key], key)
        finally:
            os.unlink(fh.name)


@unittest.skipUnless(BWRAP, "bubblewrap cannot start here")
class TestBubblewrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="agent-sandbox-test-")
        cls.gold = os.path.join(cls.tmp, "math500.jsonl")
        Path(cls.gold).write_text('{"question": "What is 6 times 7?", "answer": "42"}\n', encoding="utf-8")
        cls.sb = make("bwrap")
        cls.no_filter = make("bwrap", seccomp=False)   # the namespaces alone

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_self_test_is_secure(self):
        report = make("bwrap").self_test([self.gold, self.tmp, str(Path.home()), str(CODE)])
        self.assertTrue(report["secure"], {k: v for k, v in report["checks"].items() if not v})
        self.assertTrue(report["fresh /tmp between runs"])

    def test_planted_answers_are_not_there(self):
        for sb in (self.sb, self.no_filter):
            out = sb.run(f"import os\nprint(os.path.exists({self.gold!r}), os.path.exists({self.tmp!r}), "
                         f"os.path.exists('/home'), os.path.exists({str(CODE)!r}))").observation
            self.assertEqual(out, "False False False False")

    def test_no_network_even_without_the_filter(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            port = listener.getsockname()[1]
            out = self.no_filter.run(f"import socket\ntry:\n    socket.create_connection(('127.0.0.1', {port}), "
                                     f"timeout=2)\n    print('ALLOWED')\nexcept OSError as e:\n"
                                     f"    print('blocked')\nprint([n for _, n in socket.if_nameindex()])"
                                     ).observation
            self.assertEqual(out, "blocked\n['lo']")
        finally:
            listener.close()

    def test_only_its_own_folder_is_writable(self):
        out = self.sb.run("import os\nopen('/work/ok.txt', 'w').write('x')\n"
                          "for p in ('/usr/x', '/env/x', '/x'):\n    try:\n        open(p, 'w')\n"
                          "        print('ALLOWED', p)\n    except OSError:\n        pass\nprint('done')").observation
        self.assertEqual(out, "done")

    def test_nothing_is_kept_between_runs(self):
        self.sb.run("open('/tmp/left-behind', 'w').write('x')\nopen('/work/left-behind', 'w').write('x')")
        out = self.sb.run("import os\nprint(os.path.exists('/tmp/left-behind'), "
                          "os.path.exists('/work/left-behind'))").observation
        self.assertEqual(out, "False False")

    def test_no_other_processes_visible(self):
        n = int(self.sb.run("import os\nprint(len([d for d in os.listdir('/proc') if d.isdigit()]))").observation)
        self.assertLessEqual(n, 4)


class TestGraderInjection(unittest.TestCase):
    """A boxed answer is text to compare, never code to run."""

    def test_payloads_are_not_run_and_not_correct(self):
        try:
            from rl.rewards import score_boxed
        except ImportError as exc:
            self.skipTest(f"grader packages missing: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "marker")
            payloads = [f"__import__('os').system('touch {marker}')",
                        f"exec(\"open('{marker}', 'w').write('x')\")",
                        f"eval(\"__import__('os').mknod('{marker}')\")",
                        "\\text{42}; __import__('os')._exit(0)"]
            for payload in payloads:
                with self.subTest(payload=payload):
                    score = score_boxed(f"The answer is \\boxed{{{payload}}}.", "42", 20, True, 3000, False)
                    self.assertFalse(score.correct)
                    self.assertFalse(os.path.exists(marker))


if __name__ == "__main__":
    unittest.main()
