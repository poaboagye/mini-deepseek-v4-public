"""Tests for step 3: rl/minimind_gspo.split_training_tiers and withhold_template (arm W's training set), and the
checks, tests, stop rule, claims and predictions of scripts/analyze_step3.py, including an end-to-end run of the
analysis on synthetic log files. Every rule here has a case in which it must fail.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import analyze_step3 as S  # noqa: E402
from rl.curriculum_data import Item  # noqa: E402
from rl.minimind_gspo import split_training_tiers, withhold_template  # noqa: E402
from rl.stats import paired_ci  # noqa: E402

QUESTIONS = {"What is N + N?": "What is {a} + {b}?", "What is N - N?": "What is {a} - {b}?",
             "What is N + N - N?": "What is {a} + {b} - {c}?", "What is N times N?": "What is {a} times {b}?"}


class TestTrainingSet(unittest.TestCase):
    def tiers(self, n=40):
        forms = list(QUESTIONS.values())
        warm = [Item(forms[i % 4].format(a=10 + i, b=3, c=1), "1", True, "generated", "warmup") for i in range(n)]
        return {"warmup": warm, "easy": [Item("Tom has 3 apples and buys 2 more. How many?", "5", True, "m", "easy")]}

    def test_withhold_removes_exactly_one_type_and_refuses_a_typo(self):
        kept, removed = withhold_template(self.tiers(), S.MUL)
        self.assertEqual(removed, {"warmup": 10, "easy": 0})
        self.assertTrue(all("times" not in it.question for it in kept["warmup"]))
        with self.assertRaises(ValueError):
            withhold_template(self.tiers(), "What is N x N?")

    def test_the_held_out_set_is_split_before_withholding(self):
        held_a, train_a, _ = split_training_tiers(self.tiers(), 8)
        held_w, train_w, removed = split_training_tiers(self.tiers(), 8, S.MUL)
        self.assertEqual(held_a, held_w)                         # the same held-out set for every arm
        self.assertTrue(any("times" in it.question for it in held_w))
        self.assertFalse(any("times" in it.question for it in train_w["warmup"]))
        self.assertEqual(len(train_a["warmup"]) - len(train_w["warmup"]), removed["warmup"])
        none, train_all, _ = split_training_tiers(self.tiers(), 0)  # evaluation off: no held-out set
        self.assertEqual((none, len(train_all["warmup"])), ([], 40))


def ev(step, counts, sha="abc", samples=8):
    return {"eval_step": step, "eval_correct_per_problem": counts, "eval_samples": samples, "eval_problems": len(counts),
            "eval_seed": 4321, "eval_set_sha256": sha, "eval_accuracy": sum(counts) / (samples * len(counts))}


def make_run(base, final, arm="A", seed=0, commit="c1"):
    lr, _, withheld = S.ARMS[arm]
    header = {"run_header": True, "git_dirty": False, "git_commit": commit, "engine": "ours",
              "train_sampling": dict(S.UNTRANSFORMED), "eval_sampling": dict(S.EVAL_SAMPLING),
              "args": {"learning_rate": float(lr), "seed": seed, "withhold_template": withheld, "deterministic": "on",
                       "steps": 300}}
    return {"header": [header], "steps": [{"step": i} for i in range(1, 301)],
            "eval": [ev(0, base), ev(0, base), ev(300, final)], "probe": []}


def answers(n):
    return [{"response": f"answer {i}"} for i in range(n)]


BASE, GAIN = [0] * 20, [2] * 20


class TestChecks(unittest.TestCase):
    def setUp(self):
        self.ref0 = ev(0, BASE)
        self.sets = {0: [answers(160), answers(160)]}

    def test_a_valid_run_passes_every_check(self):
        self.assertEqual(S.checks(make_run(BASE, GAIN), self.sets, "A", 0, self.ref0, "c1"),
                         {"K1": True, "K2": True, "K3": True})

    def test_each_check_can_fail(self):
        def broken(edit, key, arm="A", sets=None, arm_commit="c1"):
            run = make_run(BASE, GAIN, arm)
            edit(run)
            self.assertFalse(S.checks(run, sets or self.sets, arm, 0, self.ref0, arm_commit)[key], key)
        broken(lambda r: r["eval"].__setitem__(1, ev(0, [1] * 20)), "K1")
        broken(lambda r: None, "K1", sets={0: [answers(160), answers(159) + [{"response": "different"}]]})
        broken(lambda r: r["eval"].__setitem__(0, ev(0, BASE, sha="other")), "K2")
        broken(lambda r: r["eval"].__setitem__(0, {**ev(0, BASE), "eval_seed": 1}), "K2")
        broken(lambda r: r["eval"].__setitem__(0, ev(0, BASE, samples=4)), "K2")
        broken(lambda r: r["header"][0].__setitem__("eval_sampling", dict(S.UNTRANSFORMED)), "K2")
        for field, value in (("git_dirty", True), ("engine", None), ("train_sampling", dict(S.EVAL_SAMPLING))):
            broken(lambda r, f=field, v=value: r["header"][0].__setitem__(f, v), "K3")
        for field, value in (("learning_rate", 3e-7), ("seed", 1), ("withhold_template", S.MUL),
                             ("deterministic", "off"), ("steps", 299)):
            broken(lambda r, f=field, v=value: r["header"][0]["args"].__setitem__(f, v), "K3")
        broken(lambda r: r["steps"].pop(), "K3")
        broken(lambda r: r["header"][0]["args"].__setitem__("withhold_template", ""), "K3", arm="W")
        broken(lambda r: None, "K3", arm_commit="c0")                  # another commit than the arm's first run


class TestLearningTest(unittest.TestCase):
    def test_hand_computed_and_the_pass_rule(self):
        t = S.learning_test(make_run(BASE, GAIN), valid=True)
        self.assertAlmostEqual(t["mean"], 2 / 8)
        self.assertTrue(t["passes"])
        self.assertEqual((t["correct_before"], t["correct_after"], t["answers"]), (0, 40, 160))
        self.assertFalse(S.learning_test(make_run(BASE, GAIN), valid=False)["passes"])   # a failed check
        self.assertFalse(S.learning_test(make_run(BASE, BASE), valid=True)["passes"])    # no change

    def test_a_positive_mean_is_not_enough(self):
        # One problem goes from 0 to 8 of 8, nineteen do not move: the mean change is +0.05, but a resample misses
        # that problem about 36% of the time, so the interval's lower end is 0 and the run does not pass.
        t = S.learning_test(make_run(BASE, [8] + [0] * 19), valid=True)
        self.assertAlmostEqual(t["mean"], 0.05)
        self.assertEqual(t["boot_lo"], 0.0)
        self.assertFalse(t["passes"])

    def test_the_interval_is_run_3bs_10000_resamples_with_seed_0(self):
        # 200 problems with varied changes, so that other resample counts or seeds give other intervals (checked:
        # on 20 problems the possible values are too coarse to tell them apart).
        final = [(i * 7 + 1) % 9 for i in range(200)]
        diffs = [f / 8 for f in final]
        t = S.learning_test(make_run([0] * 200, final), valid=True)
        interval = lambda ci: (ci["boot_lo"], ci["boot_hi"])
        self.assertEqual((t["boot_lo"], t["boot_hi"]), interval(paired_ci(diffs, resamples=10_000, seed=0)))
        for resamples, seed in ((1_000, 0), (10_000, 1), (1_000, 1)):
            self.assertNotEqual((t["boot_lo"], t["boot_hi"]), interval(paired_ci(diffs, resamples=resamples, seed=seed)))

    def test_a_run_without_step_300_does_not_pass(self):
        run = make_run(BASE, GAIN)
        run["eval"].pop()
        t = S.learning_test(run, valid=True)
        self.assertFalse(t["passes"])
        self.assertIsNone(t["mean"])


def result(passes, mean=0.02, mul=(0.01, -0.01, 0.03), two_op=(0.0, -0.01, 0.01), valid=True):
    rows = [{"type": S.MUL, "change": mul[0], "boot_lo": mul[1], "boot_hi": mul[2]},
            {"type": S.TWO_OP, "change": two_op[0], "boot_lo": two_op[1], "boot_hi": two_op[2]}]
    return {"test": {"passes": passes and valid, "mean": mean, "valid": valid}, "types": rows}


class TestStopRule(unittest.TestCase):
    def test_reasons(self):
        ok = {"A": 0, "mismatch_alert_steps": 9}
        self.assertIsNone(S.stop_reason(ok))
        self.assertIn("crash", S.stop_reason({**ok, "A": 1}))
        self.assertIn("mismatch", S.stop_reason({**ok, "mismatch_alert_steps": 10}))
        self.assertEqual(S.stop_reason(None, failed="out of memory"), "out of memory")


class TestClaims(unittest.TestCase):
    def test_headline_claim_needs_all_three_seeds_and_no_stop(self):
        three = {("A", s): result(True) for s in (0, 1, 2)}
        c = S.claims(three, {})
        self.assertTrue(c["A_claim"] and c["W_may_run"])
        self.assertFalse(S.claims(three, {"A": "crash"})["A_claim"] or S.claims(three, {"A": "crash"})["W_may_run"])
        two = {**three, ("A", 2): result(False, mean=-0.01)}
        c = S.claims(two, {})
        self.assertFalse(c["A_claim"])
        self.assertTrue(c["A_partial"] and c["W_may_run"])
        one = {**two, ("A", 1): result(False)}
        self.assertFalse(S.claims(one, {})["W_may_run"])
        incomplete = {("A", 0): result(True), ("A", 1): result(True)}               # only 2 runs exist
        self.assertFalse(S.claims(incomplete, {})["A_claim"] or S.claims(incomplete, {})["W_may_run"])

    def test_transfer_claim_needs_three_valid_w_seeds_with_a_times_b_passing(self):
        base = {("A", s): result(True, mul=(0.05, 0.01, 0.09)) for s in (0, 1, 2)}
        w_pass = {("W", s): result(True, mul=(0.03, 0.005, 0.06)) for s in (0, 1, 2)}
        c = S.claims({**base, **w_pass}, {})
        self.assertTrue(c["transfer_claim"])
        self.assertAlmostEqual(c["A_minus_W_mul_change"], 0.05 - 0.03)
        w_two = {**w_pass, ("W", 2): result(True, mul=(0.01, -0.02, 0.04))}
        self.assertFalse(S.claims({**base, **w_two}, {})["transfer_claim"])
        w_invalid = {**w_pass, ("W", 1): result(True, mul=(0.03, 0.005, 0.06), valid=False)}   # failed a check
        c = S.claims({**base, **w_invalid}, {})
        self.assertEqual(c["W_mul_passes"], 2)
        self.assertFalse(c["transfer_claim"])
        self.assertFalse(S.claims({**base, **w_pass}, {"W": "crash"})["transfer_claim"])


class TestPredictions(unittest.TestCase):
    def setUp(self):
        self.results = {("A", s): result(True) for s in (0, 1, 2)}
        self.health = {k: {"mismatch_alert_steps": 0, "K": 0.05} for k in self.results}
        self.ok = {k: {"K1": True, "K2": True, "K3": True} for k in self.results}

    def grade(self, results=None, health=None, k4=True):
        results, health = results or self.results, health or self.health
        return S.predictions(results, health, S.claims(results, {}), self.ok, k4=k4)

    def test_grades_and_their_failures(self):
        p = self.grade()
        self.assertTrue(p["P1"] and p["P2"] and p["P3"] and p["P6"] and p["P7"])
        self.assertIsNone(p["P4"])
        self.assertIsNone(p["P8"])
        zero = {k: result(True, mean=0.0) for k in self.results}
        self.assertFalse(self.grade(zero)["P2"])                                      # > 0, not >= 0
        moved = {**self.results, ("A", 1): result(True, two_op=(0.03, 0.01, 0.05))}
        self.assertFalse(self.grade(moved)["P3"])
        self.assertFalse(self.grade(health={**self.health, ("A", 0): {"mismatch_alert_steps": 1, "K": 0.05}})["P6"])
        self.assertFalse(self.grade(k4=False)["P7"])
        with_b = {**self.results, ("B", 0): result(False)}
        self.assertTrue(self.grade(with_b, {**self.health, ("B", 0): {"mismatch_alert_steps": 0, "K": 0.12}})["P4"])
        self.assertFalse(self.grade(with_b, {**self.health, ("B", 0): {"mismatch_alert_steps": 0, "K": 0.05}})["P4"])
        self.assertFalse(self.grade(with_b, {**self.health, ("B", 0): {"mismatch_alert_steps": 0, "K": 0.05}})["P5"])

    def test_p8_needs_two_of_three_w_seeds_without_a_detectable_effect(self):
        flat, up = (0.0, -0.01, 0.02), (0.05, 0.01, 0.09)
        for mul_rows, expected in (((flat, flat, up), True), ((flat, up, up), False)):
            w = {("W", s): result(True, mul=m) for s, m in zip((0, 1, 2), mul_rows)}
            self.assertEqual(self.grade({**self.results, **w})["P8"], expected)

    def test_partial_data_is_not_graded(self):
        self.assertEqual(set(S.predictions({}, {}, S.claims({}, {}), {}, False).values()), {None})   # no runs at all
        two = {("A", 0): result(True), ("A", 1): result(True)}
        p = S.predictions(two, {k: self.health[k] for k in two}, S.claims(two, {}), self.ok, k4=True)
        self.assertIsNone(p["P1"])
        self.assertIsNone(p["P2"])
        self.assertIsNone(p["P3"])


# ---- end to end: synthetic log files, the real loaders and analysis ----------------------------------------------
TYPES = list(QUESTIONS)              # 4 types; 2 problems each in the synthetic held-out set
PROBLEMS, SAMPLES = 8, 4


def write_run(logs: Path, tag: str, header: dict, counts_by_step: dict[int, list[int]], alerts_at=None,
              texts_step0="step0 answer", t1=False):
    """A synthetic run: header, steps, evaluations (step 0 twice) and every answer, as the trainer writes them."""
    rows = [{"run_header": True, **header}]
    steps = 0 if t1 else 300
    for i in range(1, steps + 1):
        rows.append({"step": i, "first_minibatch_kl": 0.01, "response_len_median": 60, "minibatches": [],
                     "alerts": list(alerts_at.get(i, [])) if alerts_at else [], "updates": 1, "solve_rate": 0.02,
                     "reward_mean": 0.0, "seconds": 10.0, "reserved_peak_mib": 5000, "suspended_seconds": 0.0,
                     "sampler_learner": {"tok_abs_mean": 1e-6}})
    answers = []
    for step in sorted(counts_by_step):
        for _ in range(2 if step == 0 else 1):
            counts = counts_by_step[step]
            rows.append(ev(step, counts, samples=SAMPLES))
            for p in range(PROBLEMS):
                question = QUESTIONS[TYPES[p // 2]].format(a=10 + p, b=3, c=1)
                for s in range(SAMPLES):
                    text = f"{texts_step0} {p} {s}" if step == 0 else f"step {step} answer {p} {s}"
                    answers.append({"eval_step": step, "problem": p, "sample": s, "question": question, "gold": "1",
                                    "numeric": True, "correct": s < counts[p], "tokens": 5, "response": text})
    (logs / f"minimind_gspo_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (logs / f"minimind_gspo_{tag}_eval_answers.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))


def header_for(arm, seed, commit="c1", t1_weights=None):
    lr, _, withheld = S.ARMS[arm] if arm in S.ARMS else ("1e-7", None, "")
    h = {"git_dirty": False, "git_commit": commit, "engine": "ours", "train_sampling": dict(S.UNTRANSFORMED),
         "eval_sampling": dict(S.EVAL_SAMPLING),
         "args": {"learning_rate": float(lr), "seed": seed, "withhold_template": withheld, "deterministic": "on",
                  "steps": 300}}
    if t1_weights:
        h["eval_sampling"] = dict(S.UNTRANSFORMED)
        h["args"] = {**h["args"], "steps": 0, "from_weight": t1_weights}
    return h


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self.tmp.name)
        flat = [0] * PROBLEMS
        mid = [0, 0, 1, 1, 0, 0, 0, 0]
        up = [2, 2, 2, 2, 2, 2, 2, 2]
        self.counts = {0: flat, 50: mid, 100: mid, 150: mid, 200: mid, 250: mid, 300: up}
        write_run(self.logs, S.RUN3B, {"git_dirty": False}, self.counts)
        for seed in (0, 1, 2):
            write_run(self.logs, S.tag("A", seed), header_for("A", seed), self.counts)

    def tearDown(self):
        self.tmp.cleanup()

    def test_three_passing_seeds_make_the_claim_and_types_come_from_step_300(self):
        d = S.load_everything(self.logs)
        self.assertTrue(d["k4"] and d["k4_equals_run3b"])
        c = S.claims(d["results"], d["stopped"])
        self.assertTrue(c["A_claim"])
        rows = {r["type"]: r for r in d["results"][("A", 0)]["types"]}
        self.assertEqual(rows["What is N + N?"]["correct_after"], 4)       # step 300 (2 + 2), not step 50 (0)
        self.assertEqual(S.main(["--w_condition"], logs=self.logs), 0)
        self.assertEqual(S.main(["--out", str(self.logs / "out.json")], logs=self.logs), 0)
        self.assertTrue(json.loads((self.logs / "out.json").read_text())["claims"]["A_claim"])

    def test_k4_failure_invalidates_every_run(self):
        write_run(self.logs, S.tag("A", 1), header_for("A", 1), self.counts, texts_step0="a different step0")
        d = S.load_everything(self.logs)
        self.assertFalse(d["k4"])
        self.assertTrue(all(not r["test"]["valid"] and not r["test"]["passes"] for r in d["results"].values()))
        self.assertEqual(S.main(["--w_condition"], logs=self.logs), S.EXIT_NO)

    def test_stop_rule_and_its_exit_codes(self):
        write_run(self.logs, S.tag("A", 2), header_for("A", 2), self.counts, alerts_at={7: ["grad_norm_spike_10x"]})
        self.assertEqual(S.main(["--stop_check", "A", "2"], logs=self.logs), S.EXIT_NO)
        self.assertEqual(S.main(["--stop_check", "A", "0"], logs=self.logs), 0)
        d = S.load_everything(self.logs)
        self.assertIn("A", d["stopped"])
        self.assertFalse(S.claims(d["results"], d["stopped"])["A_claim"])
        self.assertEqual(S.main(["--w_condition"], logs=self.logs), S.EXIT_NO)

    def test_an_incomplete_run_is_reported_not_crashed_on(self):
        (self.logs / f"minimind_gspo_{S.tag('A', 2)}_eval_answers.jsonl").unlink()
        d = S.load_everything(self.logs)
        self.assertIn(("A", 2), d["incomplete"])
        self.assertFalse(S.claims(d["results"], d["stopped"])["A_claim"])
        self.assertEqual(S.main(["--w_condition"], logs=self.logs), S.EXIT_NO)

    def test_temperature_1_evaluations_are_checked(self):
        write_run(self.logs, "step3_t1_step0", header_for("A", 0, t1_weights="full_sft"), {0: self.counts[0]}, t1=True)
        write_run(self.logs, "step3_t1_A_s0", header_for("A", 0, t1_weights="gspo_step3_A_s1_s300"),
                  {0: self.counts[300]}, t1=True)                                   # the wrong weights
        d = S.load_everything(self.logs)
        self.assertTrue(all(d["t1_checks"]["step0"].values()))
        self.assertFalse(d["t1_checks"]["A_s0"]["weights"])


if __name__ == "__main__":
    unittest.main()
