"""The arithmetic-curriculum RL environment, without any Megatron import: tiers, exclusions, the dev split, sampling,
scoring and the solve-rate controller. rl/megatron_agent.py wraps it as a Megatron RL agent.

Everything here reuses code tested on the laptop (Phase 0):
  - tiers: data/curriculum/{warmup,easy,medium,hard}.jsonl, as rl.curriculum_data.Item rows (built by
    scripts/build_curriculum.py);
  - the controller: rl.curriculum_data.TieredCurriculum (mixing position; every 50 steps, half a tier harder above a
    solve rate of 0.8, easier below 0.1);
  - the reward: rl.rewards.score_response (1[correct] + 0.1 * 1[format] + the overlong penalty, 1,024 max / 256 cache).

Decisions applied:
  - 11a: the 9 hard-tier problems in rl/latex_flagged.json are dropped from training;
  - 5: a fixed 2% of every tier, chosen by hash, is the dev split; it is never trained on, and the in-run decisions
    (the abort check of spec section 7) read it;
  - 19: the prompt is the question + "\\n", exactly the SFT user turn (Megatron's identity template).
The solve rate is the share of correct answers, judged by correctness alone (no format bonus, no length penalty).

The control run (Ideas Backlog row 33, 2026-11-30) runs the same core on PocketRL's data with its prompt and reward:
prompt_mode "qwen-math" and reward_mode "boxed" (rl.rewards.score_boxed). The defaults are the main run's.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from rl.curriculum_data import TIER_ORDER, Item, TieredCurriculum, question_hash, split_by_hash
from rl.rewards import RewardConfig, Score, score_boxed, score_response

LATEX_FLAGGED = Path(__file__).resolve().parent / "latex_flagged.json"


def load_tier(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as handle:
        return [Item(**json.loads(line)) for line in handle if line.strip()]


def flagged_hashes(file_name: str, path: Path = LATEX_FLAGGED) -> set[str]:
    """Question hashes of the problems decision 11a excludes from `file_name` (e.g. "hard.jsonl")."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {entry["question_sha1"] for entry in data.get(file_name, [])}


QWEN_MATH_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
PROMPT_MODES = ("sft", "qwen-math")
REWARD_MODES = ("ours", "boxed")


def prompt_for(question: str, mode: str = "sft") -> str:
    """The RL and evaluation prompt.

    "sft": the SFT user turn (decision 19). "qwen-math": PocketRL's qwen-math prompt, verbatim (pocketrl/data.py
    prompt_tokens at commit 82ffdcc5), for the control run; through our identity chat template the Qwen tokenizer reads
    its <|im_start|> and <|im_end|> as its special tokens, as PocketRL's tokenizer.encode does.
    """
    if mode == "sft":
        return question + "\n"
    if mode == "qwen-math":
        return (f"<|im_start|>system\n{QWEN_MATH_SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    raise ValueError(f"prompt mode must be one of {PROMPT_MODES}, got {mode!r}")


def gold_of(golden: dict) -> Fraction | str:
    return Fraction(golden["answer"]) if golden["numeric"] else golden["answer"]


@dataclass(frozen=True)
class RolloutRecord:
    """One training rollout, as the step statistics need it."""
    group: int
    problem_id: str
    tier: str
    correct: bool
    reward: float
    tokens: int
    answer: str | None  # the extracted final answer, for answers per group
    mean_neg_logp: float | None  # mean -log pi of the sampled tokens (the sampler's own log-probs)
    response_sha1: str | None = None  # the response text's hash, for distinct texts per group


def group_advantages(records: list["RolloutRecord"], filter_by_correctness: bool = True) -> list[float]:
    """Megatron's GRPO advantages for a step's rollouts, in the records' order (rl_utils.py,
    calculate_grpo_advantages): (r - mean_g) / (1e-4 + std_g) with the population std of the group's rewards; with
    --grpo-filter-groups-by-correctness (gspo.sh), a group whose answers are all correct or all wrong gets 0."""
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(r.group, []).append(i)
    out = [0.0] * len(records)
    for members in groups.values():
        rewards = [records[i].reward for i in members]
        mean = sum(rewards) / len(rewards)
        std = (sum((x - mean) ** 2 for x in rewards) / len(rewards)) ** 0.5
        n_correct = sum(records[i].correct for i in members)
        no_signal = filter_by_correctness and n_correct in (0, len(members))
        for i in members:
            out[i] = 0.0 if no_signal else (records[i].reward - mean) / (1e-4 + std)
    return out


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def step_summary(records: list[RolloutRecord]) -> dict:
    """The rollout-side metrics of the metrics reference (GSPO, every step) for one step's rollouts."""
    groups: dict[int, list[RolloutRecord]] = {}
    for r in records:
        groups.setdefault(r.group, []).append(r)
    n_groups = len(groups)
    n_correct = [sum(r.correct for r in g) for g in groups.values()]
    mixed = [g for g, c in zip(groups.values(), n_correct) if 0 < c < len(g)]
    lengths = [float(r.tokens) for r in records]
    right_len = [float(r.tokens) for g in mixed for r in g if r.correct]
    wrong_len = [float(r.tokens) for g in mixed for r in g if not r.correct]
    rewards = [r.reward for r in records]
    mean_reward = sum(rewards) / len(rewards) if rewards else None
    spreads = [r.mean_neg_logp for r in records if r.mean_neg_logp is not None]
    summary = {
        "rollouts": len(records), "groups": n_groups,
        "solve_rate": sum(r.correct for r in records) / len(records) if records else None,
        "group_coverage": sum(c > 0 for c in n_correct) / n_groups if n_groups else None,
        "all_correct_share": sum(c == len(g) for g, c in zip(groups.values(), n_correct)) / n_groups if n_groups else None,
        "mixed_group_share": len(mixed) / n_groups if n_groups else None,
        "reward_mean": mean_reward,
        "reward_std": (sum((x - mean_reward) ** 2 for x in rewards) / len(rewards)) ** 0.5 if rewards else None,
        "length_mean": sum(lengths) / len(lengths) if lengths else None,
        "length_p50": _quantile(lengths, 0.5), "length_p99": _quantile(lengths, 0.99),
        "length_max": max(lengths) if lengths else None,
        "mixed_correct_length_p50": _quantile(right_len, 0.5), "mixed_wrong_length_p50": _quantile(wrong_len, 0.5),
        "answers_per_group": (sum(len({r.answer for r in g}) for g in groups.values()) / n_groups) if n_groups else None,
        "distinct_texts_per_group": ((sum(len({r.response_sha1 for r in g}) for g in groups.values()) / n_groups)
                                     if n_groups and all(r.response_sha1 for r in records) else None),
        "answer_spread": sum(spreads) / len(spreads) if spreads else None,
        "tiers": {t: sum(r.tier == t for r in records) for t in sorted({r.tier for r in records})},
    }
    summary["groups_skipped_share"] = (None if summary["mixed_group_share"] is None
                                       else 1.0 - summary["mixed_group_share"])
    a, b = summary["mixed_correct_length_p50"], summary["mixed_wrong_length_p50"]
    summary["mixed_wrong_minus_correct_length"] = (b - a) if a is not None and b is not None else None
    return summary


@dataclass
class CurriculumCore:
    curriculum_dir: Path
    start_tier: str = "easy"
    dev_fraction: float = 0.02
    rollouts_per_step: int = 512  # prompts per step x group size: one controller record per training step
    steps_per_adjust: int = 50
    seed: int = 1234
    reward: RewardConfig = field(default_factory=RewardConfig)
    exclusions: Path = LATEX_FLAGGED
    # Megatron's --grpo-filter-groups-by-correctness, so the logged advantages are the ones its loss uses (the
    # rehearsal's learning test ran with it off and logged advantages recomputed with it on: all 0, 2026-11-26).
    filter_by_correctness: bool = True
    # The control run (module docstring): PocketRL's prompt and reward. max_new_tokens and zero_on_truncation are read
    # by the boxed reward only: an answer that has not ended within max_new_tokens tokens scores 0 in training.
    prompt_mode: str = "sft"
    reward_mode: str = "ours"
    max_new_tokens: int = 3000
    zero_on_truncation: bool = True

    def __post_init__(self) -> None:
        if self.prompt_mode not in PROMPT_MODES:
            raise ValueError(f"prompt_mode must be one of {PROMPT_MODES}, got {self.prompt_mode!r}")
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {self.reward_mode!r}")
        self.curriculum_dir = Path(self.curriculum_dir)
        tiers = {name: load_tier(self.curriculum_dir / f"{name}.jsonl") for name in TIER_ORDER
                 if (self.curriculum_dir / f"{name}.jsonl").exists()}
        if "hard" in tiers:
            drop = flagged_hashes("hard.jsonl", self.exclusions)
            before = len(tiers["hard"])
            tiers["hard"] = [it for it in tiers["hard"] if question_hash(it.question) not in drop]
            self.excluded = before - len(tiers["hard"])
        else:
            self.excluded = 0
        self.train_tiers: dict[str, list[Item]] = {}
        self.dev_tiers: dict[str, list[Item]] = {}
        for name, items in tiers.items():
            train, dev = split_by_hash(items, test_fraction=self.dev_fraction, salt="dev")
            self.train_tiers[name], self.dev_tiers[name] = train, dev
        self.curriculum = TieredCurriculum(self.train_tiers, start_tier=self.start_tier)
        self.rng = random.Random(self.seed)
        self._step_correct: list[bool] = []
        self._step_records: list[RolloutRecord] = []
        self.steps_recorded = 0
        self.last_step_advantages: list[float] = []  # the last complete step's, in rollout order
        self._dev_cursor = 0
        self._next_group = 0

    # --- problems -----------------------------------------------------------------------------------------------
    def dev_items(self) -> list[Item]:
        """The fixed dev split, all tiers, in a stable order."""
        return [it for name in TIER_ORDER for it in self.dev_tiers.get(name, [])]

    def next_problem(self, validation: bool = False) -> tuple[str, dict]:
        """(prompt, golden) for one group. Validation walks the dev split in order, so repeated passes match."""
        if validation:
            items = self.dev_items()
            item = items[self._dev_cursor % len(items)]
            self._dev_cursor += 1
        else:
            item = self.curriculum.sample(1, self.rng)[0]
        prompt, golden = self.prompt_and_golden(item, self.prompt_mode)
        if not validation:  # one get_prompt per group: the G rollouts of a group share this golden dict
            golden["group_id"] = self._next_group
            self._next_group += 1
        return prompt, golden

    @staticmethod
    def prompt_and_golden(item: Item, prompt_mode: str = "sft") -> tuple[str, dict]:
        golden = {"question": item.question, "answer": item.answer, "numeric": item.numeric,
                  "source": item.source, "tier": item.tier, "problem_id": question_hash(item.question)}
        return prompt_for(item.question, prompt_mode), golden

    # --- scoring and the controller -------------------------------------------------------------------------------
    def score(self, response: str, golden: dict, num_tokens: int, ended: bool = True) -> Score:
        """ended: the answer stopped at its end token (not at the sequence cap); read by the boxed reward only, which
        also needs it within max_new_tokens tokens. For an answer longer than that, response is its first
        max_new_tokens tokens' text (the agent's job)."""
        if self.reward_mode == "boxed":
            return score_boxed(response, golden["answer"], num_tokens, ended and num_tokens <= self.max_new_tokens,
                               self.max_new_tokens, self.zero_on_truncation)
        return score_response(response, gold_of(golden), num_tokens, self.reward, answer_mode="tags")

    def observe(self, correct: bool) -> None:
        """Count one scored training rollout. Every rollouts_per_step rollouts the step's solve rate goes to the
        controller; every steps_per_adjust steps the controller moves."""
        self._step_correct.append(bool(correct))
        if len(self._step_correct) == self.rollouts_per_step:
            self.curriculum.record(sum(self._step_correct) / len(self._step_correct))
            self._step_correct.clear()
            self.steps_recorded += 1
            if self.steps_recorded % self.steps_per_adjust == 0:
                self.curriculum.adjust()

    def observe_rollout(self, record: RolloutRecord) -> dict | None:
        """observe() plus the step statistics: returns the step's summary when the step's last rollout arrives."""
        self._step_records.append(record)
        before = self.steps_recorded
        self.observe(record.correct)
        if self.steps_recorded == before:
            return None
        summary = step_summary(self._step_records)
        summary.update(step=self.steps_recorded, tier_position=self.curriculum.position)
        self.last_step_advantages = group_advantages(self._step_records, self.filter_by_correctness)  # rollout order
        self._step_records = []
        return summary

    def state(self) -> dict:
        """What the RL checkpoint must keep (spec section 3.12): the controller, the pending step, the sampler's RNG
        and the dev cursor. JSON-serialisable."""
        version, internal, gauss = self.rng.getstate()
        return {"position": self.curriculum.position, "history": [list(h) for h in self.curriculum.history],
                "rates": list(self.curriculum._rates), "steps_recorded": self.steps_recorded,
                "pending": list(self._step_correct), "dev_cursor": self._dev_cursor,
                "next_group": self._next_group, "rng": [version, list(internal), gauss]}

    def load_state(self, state: dict) -> None:
        """Restore what state() wrote, after a restart from an RL checkpoint."""
        self.curriculum.position = float(state["position"])
        self.curriculum.history = [tuple(h) for h in state["history"]]
        self.curriculum._rates = list(state["rates"])
        self.steps_recorded = int(state["steps_recorded"])
        self._step_correct = [bool(x) for x in state["pending"]]
        self._dev_cursor = int(state["dev_cursor"])
        self._next_group = int(state.get("next_group", 0))
        version, internal, gauss = state["rng"]
        self.rng.setstate((version, tuple(internal), gauss))
