"""Tests for scripts/analyze_item13.py (item 13; lab notebook 2026-11-24, "Plan: item 13"), on synthetic logs.

Each rule must be able to fail:
- neutrality and replay fail on one changed training value, or on a missing or extra line, and ignore time, memory
  and bookkeeping;
- every header check, the cap and full-length rollouts invalidate a probe;
- the references come from the right steps;
- the fit rule draws the line at the right size;
- the decision follows the plan;
- predictions are graded only on valid data.
Torch-free.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))

import analyze_item13 as a13  # noqa: E402

COMMIT = "abc1234"
ARGS = {"from_weight": "full_sft", "batch_size": 16, "lr_warmup_updates": 5, "adjust_every": 20,
        "start_tier": "warmup", "engine": "ours", "temperature": 1.0, "top_k": 0, "top_p": 1.0, "deterministic": "on",
        "learning_rate": 1e-7, "seed": 0, "eval_every": 50, "eval_samples": 8, "use_moe": 0, "withhold_template": ""}


def header(steps, tag, extra_args=None, **fields):
    args = {**ARGS, "steps": steps, "tag": tag, **(extra_args or {})}
    return {"run_header": True, "args": args, "git_commit": COMMIT, "git_dirty": False,
            "deterministic_algorithms": True, "cuda_alloc_conf": None, "alloc_conf": None, "params": 63_912_192,
            "policy_vs_ref_max_abs_diff": 0.0, **fields}


def step(n, **fields):
    return {"step": n, "reward_mean": 0.5 + n / 1000, "kl": n / 100, "updates": 1 if n % 3 == 0 else 0,
            "alerts": [], "seconds": 10.0 + n % 3, "rollout_seconds": 9.1, "gen_tokens_per_s": 1500.0,
            "suspended_seconds": 0.0, "rollout_peak_mib": 3390, "train_peak_mib": 3080, "reserved_peak_mib": 5510,
            "response_len_max": 256, "minibatches": [{"k": 0, "rows": 8, "tokens": 100}], **fields}


def run_lines(steps, head, eval_at=()):
    lines = [head]
    lines += [{"eval_step": 0, "eval_accuracy": 0.008, "eval_correct_per_problem": [1, 0], "eval_seconds": 120.0},
              {"eval_step": 0, "eval_accuracy": 0.008, "eval_correct_per_problem": [1, 0], "eval_seconds": 121.0}]
    lines.append({"gate": "sft_to_rl", "at_step": 1, "batch_invariance_abs_max": 0.0})
    for u, at in ((0, 1), (1, 1), (2, 1), (5, 3), (10, 6), (20, 12), (40, 25), (80, 50)):
        if at <= steps:
            lines.append({"probe_updates": u, "at_step": at, "probe_k3_mean": u * 1e-4, "probe_seconds": 0.4})
    lines += [step(n) for n in range(1, steps + 1)]
    for s in eval_at:
        lines.append({"eval_step": s, "eval_accuracy": 0.01, "eval_correct_per_problem": [1, 1], "eval_seconds": 118.0})
    return lines


def step3_lines(tag):
    """Step 3's references: even steps have a 16-answer mini-batch, odd steps 8; every 7th step stopped short of the
    cap and has peaks that must be ignored. Expected references: rollout 3395, update_8 3080, update_16 4785."""
    head = header(300, tag, {"save_eval_answers": True, "save_eval_weights": True, "save_weight": "gspo_" + tag})
    lines = run_lines(40, head)
    for line in lines:
        if "reward_mean" not in line:
            continue
        n = line["step"]
        full = n % 7 != 0
        line["response_len_max"] = 256 if full else 200
        line["rollout_peak_mib"] = (3395 if n == 5 else 3390) if full else 4500
        if n % 2 == 0:
            line["minibatches"] = [{"k": 0, "rows": 16, "tokens": 100}, {"k": 1, "rows": 8, "tokens": 90}]
            line["train_peak_mib"] = 4785 if full else 9999
        else:
            line["train_peak_mib"] = ({1: 3000, 3: 3200}.get(n, 3080)) if full else 9999
    return lines


def probe_json(model="moe", savings="all", cap=5380, rollout=(3400, 4900), updates=None, oom_at=None,
               warm_oom=False, after=(3400, 5300), first_oom=False, after_oom=False, reached=True, **over):
    free, ckpt, alloc = a13.SAVING_FLAGS[savings]
    updates = updates or {8: (3090, 5000), 16: (4790, 5300), 24: (5000, 5320), 32: (5100, 5340)}
    full = {"longest_answer": 256, "reached_cap": True, "attempts": 1}
    phases = [{"phase": "warmup_update_8", "oom": warm_oom, "peak_allocated_mib": 3000, "peak_reserved_mib": 5600}]
    if not warm_oom:
        phases.append({"phase": "warmup_rollout", "oom": False, "peak_allocated_mib": 3000, "peak_reserved_mib": 4000,
                       "value": {"longest_answer": 2, "reached_cap": True, "attempts": 1}})
        phases.append({"phase": "rollout", "oom": first_oom, "peak_allocated_mib": rollout[0],
                       "peak_reserved_mib": rollout[1],
                       "value": None if first_oom else (full if reached else
                                                        {"longest_answer": 200, "reached_cap": False, "attempts": 3})})
        for rows, (al, re) in updates.items():
            oom = oom_at is not None and rows >= oom_at
            phases.append({"phase": f"update_{rows}", "rows": rows, "oom": oom, "peak_allocated_mib": al,
                           "peak_reserved_mib": re, "checkpointed_forwards": 8 if ckpt else 0})
            if oom:
                break
        phases.append({"phase": "rollout_after_updates", "oom": after_oom, "peak_allocated_mib": after[0],
                       "peak_reserved_mib": after[1], "value": None if after_oom else full})
    d = {"probe": "item13_memory", "git_commit": COMMIT, "git_dirty": False, "device": "cuda",
         "args": {"use_moe": 1 if model == "moe" else 0, "free_grads": free, "grad_checkpoint": ckpt, "gen_len": 256,
                  "prompts": 16, "generations": 8, "rows": "8,16,24,32", "from_weight": "full_sft"},
         "cuda_alloc_conf": alloc, "alloc_conf": None, "deterministic_algorithms": True,
         "params": 198_400_000 if model == "moe" else 63_912_192, "checkpointed_blocks": 8 if ckpt else 0,
         "model_training": False, "capture_experts": model == "moe", "free_at_start_mib": 5670, "total_mib": 5806,
         "cap_mib": cap, "phases": phases}
    d.update(over)
    return d


def write_run(logs, tag, lines):
    (logs / f"minimind_gspo_{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def step_line(lines, n):
    return next(x for x in lines if x.get("step") == n and "reward_mean" in x)


DENSE_UPDATES = {8: (3080, 5000), 16: (4785, 5300), 24: (5000, 5320), 32: (5100, 5340)}


class Logs:
    """A temporary logs/ folder with step 3's runs and a complete, passing item-13 batch; tests break one thing."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        for tag in a13.STEP3_RUNS:
            write_run(self.path, tag, step3_lines(tag))
        ref = step3_lines("step3_A_s0")
        self.m1_off = run_lines(30, header(30, "item13_m1_off", {"free_grads": False, "grad_checkpoint": False}),
                                eval_at=(30,))
        for line in self.m1_off:        # the replay: step 3's A seed 0 has the same lines for steps 1-30
            if "reward_mean" in line:
                line.update(step_line(ref, line["step"]))
        self.m1_on = copy.deepcopy(self.m1_off)
        self.m1_on[0] = header(30, "item13_m1_on", {"free_grads": True, "grad_checkpoint": True},
                               cuda_alloc_conf=a13.EXPANDABLE, checkpointed_blocks=8)
        for line in self.m1_on[1:]:           # time, memory and bookkeeping differ, nothing else
            for k in ("seconds", "rollout_peak_mib", "train_peak_mib", "reserved_peak_mib", "eval_seconds",
                      "probe_seconds"):
                if k in line:
                    line[k] = line[k] * 0.8
            if "reward_mean" in line:
                line["checkpointed_forwards"] = 8 * line["updates"]
        moe_head = lambda tag, ckpt: header(10, tag, {"use_moe": 1, "free_grads": True, "grad_checkpoint": ckpt,
                                                      "eval_every": 0}, cuda_alloc_conf=a13.EXPANDABLE,
                                            params=198_400_000, **({"checkpointed_blocks": 8} if ckpt else {}))
        self.m3 = [run_lines(10, moe_head(t, True)) for t in a13.M3_RUNS]
        self.m3c = run_lines(10, moe_head(a13.M3_NO_CHECKPOINT, False))
        for lines, ckpt in ((self.m3[0], True), (self.m3[1], True), (self.m3c, False)):
            for line in lines:
                if "reward_mean" in line:
                    line["expert_load"] = [[10, 9, 8, 7]] * 8
                    if ckpt:
                        line["checkpointed_forwards"] = 8 * line["updates"]
        self.probes = {(m, s): probe_json(m, s) for m in a13.MODELS for s in a13.SAVINGS}
        self.probes[("moe", "none")] = probe_json("moe", "none", oom_at=8)
        # dense: freeing the gradients lowers the rollout (3395 -> 3150); checkpointing lowers the update (3080 -> 2000)
        self.probes[("dense", "none")] = probe_json("dense", "none", rollout=(3395, 4900), updates=DENSE_UPDATES)
        for s in ("free", "free_exp"):
            self.probes[("dense", s)] = probe_json("dense", s, rollout=(3150, 4900), updates=DENSE_UPDATES)
        self.probes[("dense", "all")] = probe_json("dense", "all", rollout=(3150, 4900),
                                                   updates={**DENSE_UPDATES, 8: (2000, 4000)})

    def write(self):
        write_run(self.path, a13.M1_OFF, self.m1_off)
        write_run(self.path, a13.M1_ON, self.m1_on)
        for tag, lines in zip(a13.M3_RUNS, self.m3):
            write_run(self.path, tag, lines)
        if self.m3c is not None:
            write_run(self.path, a13.M3_NO_CHECKPOINT, self.m3c)
        for (m, s), d in self.probes.items():
            if d is not None:
                (self.path / f"item13_probe_{m}_{s}.json").write_text(json.dumps(d))
        return a13.analyse(self.path)


class PassingBatch(unittest.TestCase):
    def test_everything_passes(self):
        res = Logs().write()
        m1 = res["m1"]
        self.assertTrue(m1["valid"], m1)
        self.assertTrue(m1["neutrality"]["pass"])
        self.assertTrue(m1["replay"]["pass"], m1["replay"])
        self.assertTrue(m1["replay"]["same_configuration"])
        self.assertTrue(res["probe_validity"]["pass"], res["probe_validity"])
        self.assertTrue(res["m3"]["pass"], res["m3"])
        self.assertTrue(res["m3"]["moe_checkpointing_neutral"])
        self.assertTrue(res["decision"].startswith("step 4: step 3's configuration with the savings"), res["decision"])
        self.assertEqual(res["predictions"], {"Q1": True, "Q2": True, "Q3": True, "Q4": True})

    def test_references_come_from_the_right_steps(self):
        res = Logs().write()
        self.assertEqual(res["probe_validity"]["references"], {"rollout": 3395, "update_8": 3080, "update_16": 4785})


class M1(unittest.TestCase):
    def test_one_training_value_differs(self):
        logs = Logs()
        step_line(logs.m1_on, 20)["kl"] += 1e-12
        res = logs.write()
        self.assertFalse(res["m1"]["neutrality"]["pass"])
        self.assertIn("changed the training values", res["decision"])
        self.assertFalse(res["predictions"]["Q2"])

    def test_a_minibatch_value_differs(self):
        logs = Logs()
        step_line(logs.m1_on, 7)["minibatches"][0]["tokens"] += 1
        self.assertFalse(logs.write()["m1"]["neutrality"]["pass"])

    def test_a_line_missing_or_extra(self):
        logs = Logs()
        logs.m1_on = [x for x in logs.m1_on if x.get("probe_updates") != 20]
        self.assertFalse(logs.write()["m1"]["neutrality"]["pass"])
        logs = Logs()
        logs.m1_on.append({"probe_updates": 999, "at_step": 30, "probe_k3_mean": 0.0})
        self.assertFalse(logs.write()["m1"]["neutrality"]["pass"])

    def test_the_two_step0_evaluations_are_compared_separately(self):
        for index in (1, 2):           # the first, then the second step-0 evaluation (the seed check)
            logs = Logs()
            logs.m1_on[index] = {**logs.m1_on[index], "eval_correct_per_problem": [0, 0]}
            self.assertFalse(logs.write()["m1"]["neutrality"]["pass"], index)

    def test_probe_lines_at_the_same_step_are_compared_separately(self):
        logs = Logs()
        next(x for x in logs.m1_on if x.get("probe_updates") == 1)["probe_k3_mean"] = 7.0   # at_step 1, as 0 and 2
        self.assertFalse(logs.write()["m1"]["neutrality"]["pass"])

    def test_time_memory_and_bookkeeping_are_ignored(self):
        logs = Logs()
        step_line(logs.m1_on, 4)["gen_tokens_per_s"] = 1.0
        step_line(logs.m1_on, 5)["alerts"] = ["machine_suspended_during_step"]
        self.assertTrue(logs.write()["m1"]["neutrality"]["pass"])
        step_line(logs.m1_on, 5)["alerts"] = ["kl_above_0.1"]
        self.assertFalse(logs.write()["m1"]["neutrality"]["pass"])

    def test_no_lines_is_no_pass(self):
        self.assertFalse(a13.agree({}, {}, [])["pass"])

    def test_incomplete_run(self):
        logs = Logs()
        logs.m1_on = [x for x in logs.m1_on if not ("reward_mean" in x and x["step"] > 12)]
        res = logs.write()
        self.assertTrue(res["decision"].startswith("incomplete"), res["decision"])
        self.assertIsNone(res["predictions"]["Q2"])

    def test_checkpointing_must_have_run(self):
        logs = Logs()
        for line in logs.m1_on:
            if "reward_mean" in line:
                line["checkpointed_forwards"] = 0
        res = logs.write()
        self.assertFalse(res["m1"]["checkpointing_ran"])
        self.assertIn("did not run as planned", res["decision"])
        self.assertIsNone(res["predictions"]["Q2"])

    def test_memory_must_be_lower(self):
        logs = Logs()
        for line in logs.m1_on:
            if "reward_mean" in line:
                line["train_peak_mib"] = 9999
        res = logs.write()
        self.assertFalse(res["m1"]["memory_lower"])
        self.assertIn("did not run as planned", res["decision"])

    def test_each_header_check_can_fail(self):
        breakers = {
            "savings_off": lambda l: l.m1_off[0].update(cuda_alloc_conf=a13.EXPANDABLE),
            "savings_on": lambda l: l.m1_on[0].pop("checkpointed_blocks"),
            "clean_same_commit": lambda l: l.m1_on[0].update(git_commit="fff0000"),
            "deterministic": lambda l: l.m1_on[0].update(deterministic_algorithms=False),
            "dense": lambda l: l.m1_off[0]["args"].update(use_moe=1),
        }
        for name, breaker in breakers.items():
            logs = Logs()
            breaker(logs)
            res = logs.write()
            self.assertFalse(res["m1"]["headers"][name], name)
            self.assertFalse(res["m1"]["headers_pass"], name)
            self.assertIn("did not run as planned", res["decision"], name)
        logs = Logs()
        logs.m1_on[0]["alloc_conf"] = "garbage"
        self.assertFalse(logs.write()["m1"]["headers"]["savings_on"])

    def test_replay_lines(self):
        for change in ("step 30", "first step-0 evaluation", "second step-0 evaluation", "gate", "probe at step 25"):
            logs = Logs()
            for lines in (logs.m1_off, logs.m1_on):
                if change == "step 30":
                    step_line(lines, 30)["reward_mean"] += 0.25
                elif change.endswith("step-0 evaluation"):
                    i = 1 if change.startswith("first") else 2
                    lines[i] = {**lines[i], "eval_correct_per_problem": [0, 1]}
                elif change == "gate":
                    next(x for x in lines if "gate" in x)["batch_invariance_abs_max"] = 1e-6
                else:
                    next(x for x in lines if x.get("probe_updates") == 40)["probe_k3_mean"] = 9.0
            res = logs.write()
            self.assertTrue(res["m1"]["neutrality"]["pass"], change)
            self.assertFalse(res["m1"]["replay"]["pass"], change)

    def test_replay_checks_the_configuration(self):
        logs = Logs()
        logs.m1_off[0]["args"]["learning_rate"] = 3e-7
        self.assertFalse(logs.write()["m1"]["replay"]["same_configuration"])


class Probes(unittest.TestCase):
    def test_each_header_check_invalidates_the_probe(self):
        breakers = {
            "model": {"params": 63_912_192}, "savings": {"cuda_alloc_conf": None}, "setup": {"device": "cpu"},
            "clean_commit": {"git_dirty": True}, "no_failure": {"failed": True},
        }
        for name, over in breakers.items():
            logs = Logs()
            logs.probes[("moe", "all")] = probe_json("moe", "all", **over)
            res = logs.write()
            self.assertFalse(res["fit_table"]["moe_all"]["header"][name], name)
            self.assertFalse(res["fit_table"]["moe_all"]["valid"], name)
            self.assertIn("did not run as planned", res["decision"], name)
            self.assertIsNone(res["predictions"]["Q3"], name)

    def test_more_header_checks(self):
        cases = [{"model_training": True}, {"capture_experts": False}, {"checkpointed_blocks": 0},
                 {"alloc_conf": "x"}, {"git_commit": "fff0000"}]
        for over in cases:
            logs = Logs()
            logs.probes[("moe", "all")] = probe_json("moe", "all", **over)
            self.assertFalse(logs.write()["fit_table"]["moe_all"]["valid"], over)
        for key, value in (("grad_checkpoint", False), ("rows", "8,16,24"), ("use_moe", 0), ("gen_len", 128)):
            logs = Logs()
            p = probe_json("moe", "all")
            p["args"][key] = value
            logs.probes[("moe", "all")] = p
            self.assertFalse(logs.write()["fit_table"]["moe_all"]["valid"], key)

    def test_the_cap_must_have_held(self):
        logs = Logs()
        logs.probes[("moe", "all")] = probe_json("moe", "all", after=(3400, 5381))   # above the 5380 cap
        self.assertFalse(logs.write()["fit_table"]["moe_all"]["valid"])
        logs = Logs()
        logs.probes[("moe", "all")] = probe_json("moe", "all", cap=None)
        self.assertFalse(logs.write()["fit_table"]["moe_all"]["valid"])

    def test_warmup_is_not_held_to_the_cap(self):
        res = Logs().write()     # the warm-up reserves 5600, above the cap, by design (the cap comes after it)
        self.assertTrue(res["fit_table"]["moe_all"]["valid"])

    def test_rollouts_must_reach_full_length(self):
        logs = Logs()
        logs.probes[("moe", "all")] = probe_json("moe", "all", reached=False)
        res = logs.write()
        self.assertFalse(res["fit_table"]["moe_all"]["fits"]["8"])
        self.assertFalse(res["predictions"]["Q4"])

    def test_probe_far_from_the_trainer(self):
        logs = Logs()
        logs.probes[("dense", "none")] = probe_json("dense", "none", rollout=(3395, 4900),
                                                    updates={**DENSE_UPDATES, 8: (3400, 5000)})   # 10% off
        res = logs.write()
        self.assertFalse(res["probe_validity"]["pass"])
        self.assertIn("probe disagrees", res["decision"])
        self.assertEqual(res["predictions"], {"Q1": None, "Q2": True, "Q3": None, "Q4": None})

    def test_tolerance_is_relative_to_the_trainer(self):
        logs = Logs()            # |2932 - 3080| = 148 <= 5% of 3080 (154), but > 5% of 2932 (146.6)
        logs.probes[("dense", "none")] = probe_json("dense", "none", rollout=(3395, 4900),
                                                    updates={**DENSE_UPDATES, 8: (2932, 5000)})
        self.assertTrue(logs.write()["probe_validity"]["pass"])

    def test_validity_uses_the_first_rollout(self):
        logs = Logs()
        logs.probes[("dense", "none")] = probe_json("dense", "none", rollout=(3395, 4900), after=(5000, 5300),
                                                    updates=DENSE_UPDATES)
        self.assertTrue(logs.write()["probe_validity"]["pass"])

    def test_the_dense_rollout_must_reach_the_cap(self):
        logs = Logs()
        logs.probes[("dense", "none")] = probe_json("dense", "none", rollout=(3395, 4900), reached=False,
                                                    updates=DENSE_UPDATES)
        self.assertFalse(logs.write()["probe_validity"]["pass"])


class SavingsEffective(unittest.TestCase):
    def test_passing(self):
        res = Logs().write()
        self.assertTrue(res["savings_effective"]["pass"], res["savings_effective"])

    def test_free_grads_without_effect(self):
        logs = Logs()
        logs.probes[("dense", "free")] = probe_json("dense", "free", rollout=(3395, 4900), updates=DENSE_UPDATES)
        res = logs.write()
        self.assertFalse(res["savings_effective"]["free_grads_lower_rollout"])
        self.assertIn("did not lower", res["decision"])

    def test_checkpointing_without_effect(self):
        logs = Logs()
        logs.probes[("dense", "all")] = probe_json("dense", "all", rollout=(3150, 4900), updates=DENSE_UPDATES)
        res = logs.write()
        self.assertFalse(res["savings_effective"]["checkpoint_lower_update"])
        self.assertIn("did not lower", res["decision"])

    def test_moe_probe_must_have_captured_experts(self):
        logs = Logs()
        p = probe_json("moe", "all")
        next(x for x in p["phases"] if x["phase"] == "rollout")["value"]["expert_ids"] = False
        logs.probes[("moe", "all")] = p
        self.assertFalse(logs.write()["fit_table"]["moe_all"]["header"]["model"])


class Fit(unittest.TestCase):
    def test_line_between_24_and_32(self):
        logs = Logs()
        logs.probes[("moe", "all")] = probe_json("moe", "all", oom_at=32)
        res = logs.write()
        self.assertEqual(res["fit_table"]["moe_all"]["largest_fitting"], 24)
        self.assertIn("up to 24 answers only", res["decision"])
        self.assertFalse(res["predictions"]["Q3"])
        self.assertTrue(res["predictions"]["Q4"])

    def test_rollout_after_the_updates_decides_only_32(self):
        logs = Logs()
        logs.probes[("moe", "all")] = probe_json("moe", "all", after_oom=True)
        res = logs.write()
        fit = res["fit_table"]["moe_all"]["fits"]
        self.assertTrue(fit["24"])
        self.assertFalse(fit["32"])
        self.assertTrue(res["predictions"]["Q4"])     # Q4 is about the first rollout

    def test_first_rollout_out_of_memory(self):
        logs = Logs()
        logs.probes[("moe", "all")] = probe_json("moe", "all", first_oom=True)
        res = logs.write()
        self.assertFalse(res["fit_table"]["moe_all"]["fits"]["8"])
        self.assertFalse(res["predictions"]["Q4"])

    def test_out_of_memory_ends_the_sizes(self):
        p = probe_json("moe", "all", oom_at=24)
        self.assertTrue(a13.fits(p, 16))
        self.assertFalse(a13.fits(p, 24))
        self.assertFalse(a13.fits(p, 32))
        self.assertIsNone(a13.fits(None, 32))

    def test_warmup_out_of_memory(self):
        self.assertFalse(a13.fits(probe_json(warm_oom=True), 8))

    def test_sets_that_fit_are_listed(self):
        logs = Logs()
        logs.probes[("moe", "free")] = probe_json("moe", "free", oom_at=16)
        res = logs.write()
        self.assertIn("free_exp, all", res["decision"])
        self.assertNotIn(" free,", res["decision"])


class M3(unittest.TestCase):
    def test_each_run_check_can_fail(self):
        breakers = {
            "moe": lambda h: h.update(params=63_912_192), "savings": lambda h: h.update(cuda_alloc_conf=None),
            "clean": lambda h: h.update(git_dirty=True),
            "reference_equal": lambda h: h.update(policy_vs_ref_max_abs_diff=1e-3),
            "deterministic": lambda h: h.update(deterministic_algorithms=False),
        }
        for name, breaker in breakers.items():
            logs = Logs()
            breaker(logs.m3[1][0])
            res = logs.write()
            self.assertFalse(res["m3"]["runs"][1][name], name)
            self.assertFalse(res["m3"]["pass"], name)
            self.assertIn("M3 failed", res["decision"], name)

    def test_step_checks(self):
        cases = {
            "complete": lambda l: l.m3[1].pop(),
            "no_crash_alert": lambda l: step_line(l.m3[1], 2).update(alerts=["nonfinite_loss"]),
            "expert_load_every_step": lambda l: step_line(l.m3[1], 5).pop("expert_load"),
            "checkpointing_ran": lambda l: step_line(l.m3[1], 6).update(checkpointed_forwards=0),
        }
        for name, breaker in cases.items():
            logs = Logs()
            breaker(logs)
            res = logs.write()
            self.assertFalse(res["m3"]["runs"][1][name], name)
            self.assertFalse(res["m3"]["pass"], name)

    def test_runs_must_be_identical(self):
        logs = Logs()
        step_line(logs.m3[1], 4)["kl"] += 1e-9
        self.assertFalse(logs.write()["m3"]["identical"]["pass"])

    def test_m3c(self):
        logs = Logs()
        step_line(logs.m3c, 4)["kl"] += 1e-9
        self.assertFalse(logs.write()["m3"]["moe_checkpointing_neutral"])
        logs = Logs()
        logs.m3c = [x for x in logs.m3c if not ("reward_mean" in x and x["step"] > 3)]   # ran out of memory
        self.assertIsNone(logs.write()["m3"]["moe_checkpointing_neutral"])
        logs = Logs()
        logs.m3c = None
        self.assertIsNone(logs.write()["m3"]["moe_checkpointing_neutral"])


class Predictions(unittest.TestCase):
    def test_no_data_is_not_applicable(self):
        tmp = tempfile.TemporaryDirectory()
        res = a13.analyse(Path(tmp.name))
        self.assertEqual(res["predictions"], {"Q1": None, "Q2": None, "Q3": None, "Q4": None})
        self.assertTrue(res["decision"].startswith("incomplete"))

    def test_q1_counts_every_phase(self):
        for over in ({"warm_oom": True}, {"first_oom": True}, {"after_oom": True}, {"oom_at": 32}):
            logs = Logs()
            logs.probes[("moe", "none")] = probe_json("moe", "none", **over)
            self.assertTrue(logs.write()["predictions"]["Q1"], over)
        logs = Logs()
        logs.probes[("moe", "none")] = probe_json("moe", "none")
        self.assertFalse(logs.write()["predictions"]["Q1"])

    def test_q1_counts_an_out_of_memory_in_the_first_update(self):
        logs = Logs()
        logs.probes[("moe", "none")] = probe_json("moe", "none", warm_oom=True)   # no rollout is measured at all
        res = logs.write()
        self.assertTrue(res["predictions"]["Q1"])
        self.assertEqual(res["fit_table"]["moe_none"]["largest_fitting"], 0)


if __name__ == "__main__":
    unittest.main()
