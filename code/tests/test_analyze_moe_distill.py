"""Tests for scripts/analyze_moe_distill.py on complete synthetic runs in the trainers' real log formats (no PyTorch).

Run:  python3 -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analyze_moe_distill", CODE / "scripts" / "analyze_moe_distill.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

RUN = "moe_distill_test"
GPU_CSV = ("timestamp, memory.used [MiB], utilization.gpu [%]\n"
           "2026/11/24 09:00:00.000, 4000 MiB, 99 %\n2026/11/24 09:05:00.000, 4100 MiB, 99 %\n")


def wrapper_lines(run_id, reserved):
    return (f"[run_deterministic] run_id={run_id} deterministic_algorithms=True CUBLAS_WORKSPACE_CONFIG=:4096:8 "
            f"seed_offset=0 torch=2.11\n", f"[run_deterministic] peak_cuda_mib allocated={reserved - 300} reserved={reserved}\n")


def train_log(n, start, end, aux=0.0, run_id=RUN, reserved=4800, bad_step=None):
    head, tail = wrapper_lines(run_id, reserved)
    lines = []
    for s in range(100, n + 1, 100):
        loss = "nan" if s == bad_step else f"{start - (start - end) * s / n:.4f}"
        # MiniMind train_pretrain.py / train_full_sft.py format
        lines.append(f"Epoch:[1/1]({s}/{n}), loss: {loss}, logits_loss: {loss}, aux_loss: {aux:.4f}, lr: 0.00050000, "
                     f"epoch_time: 1.0min")
    return head + "\n".join(lines) + "\n" + tail


def distill_log(ce_end, run_id=RUN):
    head, tail = wrapper_lines(run_id, 3000)
    # MiniMind train_distillation.py format (Logger line 112)
    lines = [f"Epoch:[1/1]({s}/625), loss: 3.0000, ce: {5 - (5 - ce_end) * s / 625:.4f}, aux_loss: 0.0000, "
             f"distill: 0.5000, learning_rate: 0.00050000, epoch_time: 1.000min" for s in range(50, 626, 25)]
    return head + "\n".join(lines) + "\n" + tail


def ci(mean, clusters=1100):
    both = {"mean": mean, "boot_lo": mean - 0.02, "boot_hi": mean + 0.02, "clusters": clusters, "n": 2000}
    return {"cluster": both, "per_sequence": dict(both, clusters=2000)}


def write_run(logs: Path, seeds=("0", "1", "2"), student_ce=None, bad_id_file=None, nan_moe=False):
    run_id = RUN
    (logs / "moe_distill_run.json").write_text(json.dumps({
        "run_id": run_id, "git_commit": "abc1234", "gpu": "GPU", "torch": "2.11", "distill_seeds": list(seeds),
        "pre_seeds": ["0"], "pretrain_micro_x_accum": [8, 16], "sft_micro_x_accum": [4, 4]}))
    prov = {"run_id": run_id}
    student_ce = student_ce or {"moeT": [3.00, 3.02, 3.01], "denseT": [3.05, 3.06, 3.04], "noT": [3.30, 3.28, 3.31]}
    for arm in ("moeT", "denseT", "noT"):
        for i, s in enumerate(seeds):
            tag = f"distill_{arm}_s{s}"
            (logs / f"minimind_{tag}.log").write_text(distill_log(student_ce[arm][i]))
            (logs / f"minimind_{tag}_gpu.csv").write_text(GPU_CSV)
    for model, start, end, aux in (("dense", 7.5, 5.1, 0.0), ("moe", 7.5, 5.0, 0.0005)):
        (logs / f"minimind_{model}_pretrain_det_s0.log").write_text(
            train_log(2500, start, end, aux, bad_step=1000 if (nan_moe and model == "moe") else None))
        (logs / f"minimind_{model}_sft_det_s0.log").write_text(train_log(5000, 4.0, end - 2.4, aux))
    models = {"teacher_moe": 0.60, "teacher_dense": 0.65}
    for arm in ("moeT", "denseT", "noT"):
        for i, s in enumerate(seeds):
            models[f"student_{arm}_s{s}"] = student_ce[arm][i]
        models[f"student_{arm}_s{seeds[0]}_fp16"] = student_ce[arm][0] + 0.0001
    kl = {}
    for i, s in enumerate(seeds):
        kl.update({f"teacher_moe || student_moeT_s{s}": 1.0, f"teacher_moe || student_noT_s{s}": 1.3,
                   f"teacher_dense || student_denseT_s{s}": 1.1, f"teacher_dense || student_noT_s{s}": 1.35})
    (logs / "heldout_distill.json").write_text(json.dumps({
        "provenance": prov, "compared_sequences": 2000, "clusters": 1100, "novel_sequences": 770,
        "sequences_truncated": 1977, "models": {k: {"ce_per_token": v} for k, v in models.items()}, "kl": kl,
        "compare": {f"student_moeT_s{s} - student_noT_s{s}": ci(-0.3) for s in seeds},
        "compare_novel": {f"student_moeT_s{s} - student_noT_s{s}": ci(-0.28, 400) for s in seeds}}))
    for stage, dense_ce, moe_ce in (("pretrain_det", 5.2, 5.1), ("sft_det", 2.8, 2.7)):
        (logs / f"heldout_{stage}_s0.json").write_text(json.dumps({
            "provenance": prov, "models": {"dense": {"ce_per_token": dense_ce}, "moe": {"ce_per_token": moe_ce}},
            "compare": {"moe - dense": ci(moe_ce - dense_ce)}, "compare_novel": {}}))
    (logs / "teacher_check.json").write_text(json.dumps({
        "provenance": prov, "models": {"teacher_moe": {"ce_per_token": 0.6}, "teacher_dense": {"ce_per_token": 0.65}}}))
    if bad_id_file:
        path = logs / bad_id_file
        path.write_text(path.read_text().replace(run_id, "some_other_run"))


class TestAnalyzeMoeDistill(unittest.TestCase):
    def run_analysis(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            write_run(logs, **kwargs)
            A.LOGS = logs
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                try:
                    code = A.main()
                except A.MixedRuns as err:
                    return 4, str(err)
            return code, out.getvalue()

    def test_clean_run_gives_every_verdict(self):
        code, out = self.run_analysis()
        self.assertEqual(code, 0, out)
        for key in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
            self.assertIn(f"{key}: HELD", out)
        self.assertIn("(descriptive)", out)                       # one pretraining seed
        self.assertIn("with no effect: 0.125, one-sided; descriptive", out)  # paired by seed, 3 seeds: 1/2^3
        self.assertIn("weight 0, not used", out)                  # the no-teacher arm's distill term

    def test_overlap_between_arms_fails_the_claim_rule(self):
        ce = {"moeT": [3.00, 3.02, 3.40], "denseT": [3.05, 3.06, 3.04], "noT": [3.30, 3.28, 3.31]}
        code, out = self.run_analysis(student_ce=ce)
        self.assertIn("P4: DID NOT HOLD", out)
        self.assertIn("moeT students vs no-teacher students: not complete", out)

    def test_a_file_from_another_run_stops_the_analysis(self):
        for name in ("minimind_distill_noT_s1.log", "heldout_distill.json"):
            code, out = self.run_analysis(bad_id_file=name)
            self.assertEqual(code, 4, out)
            self.assertIn("does not match", out)

    def test_nan_in_the_moe_log_is_caught(self):
        code, out = self.run_analysis(nan_moe=True)
        self.assertIn("P1: DID NOT HOLD", out)
        self.assertIn("diverged True", out)

    def test_patterns_match_real_log_lines(self):
        if not (CODE.parent / "logs" / "minimind_pretrain_dense_smoke.log").exists():
            self.skipTest("needs the project's logs/ folder, which is not in the public repo")
        real = (CODE.parent / "logs" / "minimind_pretrain_dense_smoke.log").read_text().splitlines()
        line = next(x for x in real if "logits_loss" in x)
        self.assertIsNotNone(A.TRAIN.search(line))
        nan_line = "Epoch:[1/1](100/2500), loss: nan, logits_loss: nan, aux_loss: 0.0000, lr: 0.0005, epoch_time: 1min"
        self.assertTrue(any(v != v for v in (float(x) for x in A.TRAIN.search(nan_line).groups()[2:])))
        distill = ("Epoch:[1/1](50/625), loss: 4.1234, ce: 4.5678, aux_loss: 0.0000, distill: 0.9876, "
                   "learning_rate: 0.00049800, epoch_time: 3.250min")
        self.assertEqual(A.DISTILL.search(distill).groups()[3], "4.5678")


if __name__ == "__main__":
    unittest.main()
