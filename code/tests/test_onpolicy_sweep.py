"""Tests for scripts/analyze_onpolicy_sweep.py: the measures and the selection rule as written in the approved plan.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import analyze_onpolicy_sweep as S  # noqa: E402


def m(K=0.01, C=0.10, L=60.0, A=0, complete=True, mismatch=0):
    return {"K": K, "C": C, "L": L, "A": A, "complete": complete, "steps": 60 if complete else 12,
            "mismatch_alert_steps": mismatch}


SAFE, FAST, NEAR = m(), m(C=0.38), m(K=0.08)


class TestRule(unittest.TestCase):
    def test_runs_the_three_base_rates_first(self):
        self.assertEqual(S.decide({}), ("RUN", "1e-7", 0))
        self.assertEqual(S.decide({("1e-7", 0): SAFE}), ("RUN", "3e-7", 0))

    def test_highest_rate_that_is_not_too_fast(self):
        self.assertEqual(S.decide({("1e-7", 0): SAFE, ("3e-7", 0): SAFE, ("1e-6", 0): FAST}), ("CHOSEN", "3e-7"))

    def test_each_limit_makes_a_rate_too_fast(self):
        for bad in (m(K=0.11), m(C=0.31), m(L=19.0), m(A=1)):
            self.assertTrue(S.too_fast(bad))
            self.assertEqual(S.decide({("1e-7", 0): SAFE, ("3e-7", 0): SAFE, ("1e-6", 0): bad}), ("CHOSEN", "3e-7"))
        for edge in (m(K=0.1), m(C=0.30), m(L=20.0)):      # the limits themselves are allowed ("above", "below")
            self.assertFalse(S.too_fast(edge))

    def test_edge_extends_upwards_at_most_twice(self):
        base = {("1e-7", 0): SAFE, ("3e-7", 0): SAFE, ("1e-6", 0): SAFE}
        self.assertEqual(S.decide(base), ("RUN", "3e-6", 0))
        self.assertEqual(S.decide({**base, ("3e-6", 0): FAST}), ("CHOSEN", "1e-6"))
        self.assertEqual(S.decide({**base, ("3e-6", 0): SAFE}), ("RUN", "1e-5", 0))
        self.assertEqual(S.decide({**base, ("3e-6", 0): SAFE, ("1e-5", 0): SAFE}), ("CHOSEN", "1e-5"))

    def test_close_call_needs_a_second_seed(self):
        base = {("1e-7", 0): SAFE, ("3e-7", 0): NEAR, ("1e-6", 0): FAST}
        self.assertEqual(S.decide(base), ("RUN", "3e-7", 1))
        self.assertEqual(S.decide({**base, ("3e-7", 1): NEAR}), ("CHOSEN", "3e-7"))   # near, but not too fast
        self.assertEqual(S.decide({**base, ("3e-7", 1): FAST}), ("CHOSEN", "1e-7"))   # fails: next lower rate
        for near in (m(K=0.076), m(C=0.226), m(L=24.9)):
            self.assertTrue(S.near_limit(near))
        self.assertFalse(S.near_limit(m(K=0.075, C=0.225, L=25.0)))

    def test_next_lower_rate_is_checked_the_same_way(self):
        base = {("1e-7", 0): NEAR, ("3e-7", 0): NEAR, ("1e-6", 0): FAST, ("3e-7", 1): FAST}
        self.assertEqual(S.decide(base), ("RUN", "1e-7", 1))
        self.assertEqual(S.decide({**base, ("1e-7", 1): FAST}), ("STOP", "no rate passes with both seeds"))

    def test_stops(self):
        self.assertEqual(S.decide({("1e-7", 0): FAST, ("3e-7", 0): FAST, ("1e-6", 0): FAST}), ("STOP", "no rate passes"))
        self.assertEqual(S.decide({("1e-7", 0): m(complete=False)})[0], "STOP")
        self.assertEqual(S.decide({("1e-7", 0): m(mismatch=10)})[0], "STOP")
        self.assertEqual(S.decide({("1e-7", 0): m(mismatch=9)}), ("RUN", "3e-7", 0))


def step(i, kl=0.01, length=50, clipped=(0.0, 0.2, 0.4), alerts=(), solve=0.1, sl=1e-6):
    mbs = [{"k": k, "clipped_token_fraction": c} for k, c in enumerate(clipped)]
    return {"step": i, "first_minibatch_kl": kl, "response_len_median": length, "minibatches": mbs, "alerts": list(alerts),
            "updates": len(mbs), "solve_rate": solve, "reward_mean": solve, "seconds": 10.0,
            "reserved_peak_mib": 5000, "suspended_seconds": 0.0, "sampler_learner": {"tok_abs_mean": sl}}


class TestMeasures(unittest.TestCase):
    def test_hand_computed(self):
        rows = [{"run_header": True, "engine": "ours", "args": {"seed": 0, "learning_rate": 3e-7}}]
        rows += [step(i, kl=0.05 if i <= 50 else 0.2, length=50 if i <= 30 else 15) for i in range(1, 61)]
        rows.insert(3, {"gate": "sft_to_rl", "at_step": 1})                       # gate and probe lines are not steps
        rows.insert(4, {"probe_updates": 10, "at_step": 4, "probe_k3_mean": 1e-4})
        r = S.measures(rows)
        self.assertEqual((r["steps"], r["complete"], r["updates"]), (60, True, 180))
        self.assertAlmostEqual(r["K"], 0.2)                    # the last 10 steps all at 0.2
        self.assertAlmostEqual(r["C"], (0.2 + 0.4) / 2)        # later mini-batches only (k >= 1)
        self.assertEqual(r["L"], 15)
        self.assertEqual(r["A"], 0)
        self.assertEqual(r["probe_k3"][10], 1e-4)
        self.assertTrue(S.too_fast(r))

    def test_steps_without_updates_and_crash_alerts(self):
        rows = [step(i) for i in range(1, 61)]
        rows[5].update(first_minibatch_kl=None, minibatches=[], updates=0)
        rows[7]["alerts"] = ["grad_norm_spike_10x", "kl_above_0.1"]
        rows[9]["alerts"] = [S.MISMATCH_ALERT]
        r = S.measures(rows)
        self.assertEqual((r["C_steps"], r["A"], r["mismatch_alert_steps"]), (59, 1, 1))
        self.assertAlmostEqual(r["K"], 0.01)

    def test_end_to_end_on_log_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            for lr, clipped in (("1e-7", (0.0, 0.05)), ("3e-7", (0.0, 0.15)), ("1e-6", (0.0, 0.45))):
                lines = [{"run_header": True}] + [step(i, clipped=clipped) for i in range(1, 61)]
                (logs / f"minimind_gspo_{S.tag(lr, 0)}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            self.assertEqual(S.decide(S.collect(logs)), ("CHOSEN", "3e-7"))


if __name__ == "__main__":
    unittest.main()
