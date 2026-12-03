"""Shell scripts that set pipefail must not pipe a command into a reader that exits early (grep -q, grep -m, head).

grep -q exits at its first match; the command writing into the pipe then dies on the closed pipe (SIGPIPE, exit
141), and pipefail turns the pipeline's yes into a failure. pod_setup.sh's NVLink check failed this way on the
8 x H100 pod, with NV18 between every GPU pair (2026-11-26); the rehearsal's single GPU never ran that line.
The safe form reads a captured output: topo=$(nvidia-smi topo -m); grep -q "NV1[0-9]" <<< "$topo".

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import re
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
EARLY_EXIT = re.compile(r"\|\s*(grep\s+(-[a-zA-Z]*[qm]|--quiet|--silent|--max-count)|head\b)")


def offending_lines(text: str) -> list[tuple[int, str]]:
    """The lines of a script that set pipefail and pipe into an early-exiting reader (comments ignored)."""
    if "pipefail" not in text:
        return []
    return [(n, line.strip()) for n, line in enumerate(text.splitlines(), 1)
            if EARLY_EXIT.search(line.split("#", 1)[0])]


class TestPipefailPipes(unittest.TestCase):
    def test_no_early_exiting_reader_under_pipefail(self):
        scripts = [p for p in sorted(CODE.rglob("*.sh")) if "third_party" not in p.parts]
        self.assertGreater(len(scripts), 10)  # the search still finds our scripts
        found = [f"{p.relative_to(CODE)}:{n}: {line}" for p in scripts
                 for n, line in offending_lines(p.read_text(encoding="utf-8"))]
        self.assertEqual(found, [])

    def test_the_pattern_is_caught(self):
        script = "set -euo pipefail\n"
        self.assertTrue(offending_lines(script + 'nvidia-smi topo -m | grep -q "NV1[0-9]" || fail "no NVLink"\n'))
        self.assertTrue(offending_lines(script + "nvidia-smi -L | grep -m1 H100\n"))
        self.assertTrue(offending_lines(script + "nvidia-smi topo -m | head -n 3\n"))
        self.assertFalse(offending_lines(script + 'grep -q "NV1[0-9]" <<< "$topo" || fail "no NVLink"\n'))
        self.assertFalse(offending_lines(script + "nvidia-smi topo -m | tee -a report.txt\n"))
        self.assertFalse(offending_lines('nvidia-smi topo -m | grep -q "NV1[0-9]"\n'))  # no pipefail: no race


if __name__ == "__main__":
    unittest.main()
