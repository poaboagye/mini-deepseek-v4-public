"""Our Megatron patch, megatron/training/wandb_utils.py: the W&B checkpoint artifact never stops training.

Rank 0 writes the checkpoint tracker file and the last rank logs the artifact, with no barrier between them; on the
8 x H100 pod the tracker was not there yet and "Path is not a file" ended the forced-even arm after its save
(2026-11-26; one GPU never showed it). The patched hook waits up to 10 s, adds the tracker only if present, and turns
any failure into a warning. Needs the Megatron checkout with our patch importable; skips otherwise.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", CODE / "third_party" / "Megatron-LM"))
sys.path[:0] = [str(MEGATRON)]

try:
    from megatron.training import wandb_utils
    AVAILABLE = hasattr(wandb_utils, "time")  # the patched module imports time
except Exception:  # pragma: no cover  (no checkout or missing packages)
    AVAILABLE = False


class FakeArtifact:
    def __init__(self, name, type, metadata):
        self.name, self.refs, self.files = name, [], []

    def add_reference(self, uri, checksum):
        self.refs.append(uri)

    def add_file(self, path):
        if not Path(path).is_file():
            raise ValueError(f"Path is not a file: {path!r}")  # wandb's own check (artifact.py)
        self.files.append(path)


class FakeRun:
    entity, project = "entity", "project"

    def __init__(self, fail=False):
        self.logged, self.fail = [], fail

    def log_artifact(self, artifact, aliases):
        if self.fail:
            raise RuntimeError("upload failed")
        self.logged.append((artifact, aliases))


class FakeWriter:
    Artifact = FakeArtifact

    def __init__(self, fail=False):
        self.run = FakeRun(fail)


@unittest.skipUnless(AVAILABLE, "Megatron checkout with our patch not importable")
class TestCheckpointArtifact(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.save = Path(self.tmp.name) / "save"
        self.ckpt = self.save / "iter_0000040"
        self.ckpt.mkdir(parents=True)
        self.tracker = self.save / "latest_checkpointed_iteration.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, writer):
        with mock.patch.object(wandb_utils, "get_wandb_writer", return_value=writer), \
                mock.patch.object(wandb_utils.time, "sleep") as sleep:
            wandb_utils.on_save_checkpoint_success(str(self.ckpt), str(self.tracker), str(self.save), 40)
        return sleep

    def test_a_missing_tracker_is_waited_for_then_left_out_without_raising(self):
        writer = FakeWriter()
        sleep = self.call(writer)
        self.assertEqual(sleep.call_count, 10)
        (artifact, aliases), = writer.run.logged
        self.assertEqual(artifact.files, [])
        self.assertEqual(aliases, ["iter_0000040"])

    def test_a_present_tracker_is_added_without_waiting(self):
        self.tracker.write_text("40")
        writer = FakeWriter()
        sleep = self.call(writer)
        self.assertEqual(sleep.call_count, 0)
        (artifact, _), = writer.run.logged
        self.assertEqual(artifact.files, [str(self.tracker)])
        self.assertEqual((self.save / "latest_wandb_artifact_path.txt").read_text(), "entity/project")

    def test_a_failing_upload_never_raises(self):
        self.tracker.write_text("40")
        self.call(FakeWriter(fail=True))  # the warning is printed; nothing is raised


if __name__ == "__main__":
    unittest.main()
