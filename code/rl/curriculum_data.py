"""Tiered RL curriculum built from existing datasets (plan decision 3, REVISED-CLAUDE-CODE-INSTRUCTIONS.md).

Tiers, easiest first:
  warmup  generated pure arithmetic from rl.curriculum (fallback, used only if 'easy' solves < 10%)
  easy    MAWPS (MU-NLPC/Calc-mawps, contains AddSub + MultiArith) + MultiArith (ChilleD/MultiArith)
  medium  ASDiv (EleutherAI/asdiv, CC BY-NC 4.0) + SVAMP (ChilleD/SVAMP, built from ASDiv)
  hard    MATH levels 1-3 (EleutherAI/hendrycks_math, train) + GSM8K train (openai/gsm8k)
Held-out eval, never trained on: GSM8K test + MATH test.

Every training question is deduplicated across sources (normalised text) and decontaminated against the
held-out sets: an exact normalised match or any shared 10-gram of normalised words removes it.
Numeric answers are stored as canonical strings ("145", "7/2"); MATH answers keep their LaTeX.

Every Hugging Face dataset is loaded at a pinned revision (REVISIONS), the one our curriculum was built from on
2026-11-23, so a rebuild reads the same data (pinned 2026-11-24 for reproducibility).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Iterable

from .rewards import extract_boxed, gsm8k_gold, parse_number

MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus")
TIER_ORDER = ("warmup", "easy", "medium", "hard")
NGRAM = 10
# Hugging Face dataset revisions (commit ids) our curriculum was built from; a rebuild with these reproduces
# MyModel/data/curriculum byte for byte (checked against code/reproducibility/inputs.sha256).
REVISIONS = {
    "ChilleD/MultiArith": "144d44c3fb87c0b9097ac9593c789e716a282e3e",
    "ChilleD/SVAMP": "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef",
    "EleutherAI/asdiv": "8f95807222d87b4c688c3c22a6ba2801e1fa03e2",
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "MU-NLPC/Calc-mawps": "38c10053efeafd20ab6ff4e08c3ec17de26c19b7",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
}


@dataclass(frozen=True)
class Item:
    question: str
    answer: str      # canonical number string, or LaTeX for non-numeric MATH answers
    numeric: bool
    source: str
    tier: str


def canonical_number(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _numeric_item(question: str, raw_answer: str | None, source: str, tier: str) -> Item | None:
    value = parse_number(raw_answer)
    question = " ".join(question.split())
    if value is None or not question:
        return None
    return Item(question, canonical_number(value), True, source, tier)


# --- one normaliser per dataset schema (pure functions, unit-tested offline) ---------------------------
def from_mawps(rec: dict) -> Item | None:
    return _numeric_item(rec["question"], rec["result"], "mawps", "easy")


def from_multiarith(rec: dict) -> Item | None:
    return _numeric_item(rec["question"], rec["final_ans"], "multiarith", "easy")


def from_asdiv(rec: dict) -> Item | None:
    return _numeric_item(f"{rec['body']} {rec['question']}", rec["answer"], "asdiv", "medium")


def from_svamp(rec: dict) -> Item | None:
    question = rec.get("question_concat") or f"{rec['Body']} {rec['Question']}"
    return _numeric_item(question, str(rec["Answer"]), "svamp", "medium")


def from_gsm8k(rec: dict, tier: str = "hard") -> Item | None:
    return Item(" ".join(rec["question"].split()), canonical_number(gsm8k_gold(rec["answer"])), True, "gsm8k", tier)


def math_level(rec: dict) -> int | None:
    match = re.fullmatch(r"Level (\d)", rec.get("level", "").strip())
    return int(match.group(1)) if match else None


def from_math(rec: dict, tier: str = "hard") -> Item | None:
    answer = extract_boxed(rec["solution"])
    if not answer:
        return None
    value = parse_number(answer) if re.fullmatch(r"-?\d+(?:\.\d+)?", answer) else None
    if value is not None:
        return Item(" ".join(rec["problem"].split()), canonical_number(value), True, "math", tier)
    return Item(" ".join(rec["problem"].split()), answer, False, "math", tier)


# --- deduplication and decontamination ------------------------------------------------------------------
def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def question_hash(question: str) -> str:
    """SHA-1 of the normalised question: a stable id for excluding a problem (decision 11a), shared by the RL agent
    and the evaluation runner."""
    import hashlib
    return hashlib.sha1(normalise(question).encode("utf-8")).hexdigest()


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = normalise(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def clean_training_items(items: Iterable[Item], held_out: Iterable[Item]) -> tuple[list[Item], dict[str, int]]:
    """Drop duplicates (first occurrence wins) and anything overlapping the held-out questions."""
    held = list(held_out)
    held_exact = {normalise(item.question) for item in held}
    held_grams: set[tuple[str, ...]] = set()
    for item in held:
        held_grams |= ngrams(item.question)
    kept, seen = [], set()
    counts = {"duplicate": 0, "contaminated": 0, "kept": 0}
    by_source: dict[str, int] = {}
    for item in items:
        key = normalise(item.question)
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        if key in held_exact or ngrams(item.question) & held_grams:
            counts["contaminated"] += 1
            by_source[item.source] = by_source.get(item.source, 0) + 1
            continue
        kept.append(item)
        counts["kept"] += 1
    counts["contaminated_by_source"] = by_source
    return kept, counts


# --- loading from the Hugging Face Hub (needs network the first time; cached afterwards) ----------------
def _rows(name: str, config: str | None = None, splits: Iterable[str] | None = None) -> list[dict]:
    from datasets import load_dataset  # imported lazily so the pure functions work without `datasets`
    ds = load_dataset(name, config, revision=REVISIONS[name])  # KeyError for an unpinned dataset, on purpose
    rows: list[dict] = []
    for split in (splits or ds.keys()):
        rows.extend(ds[split])
    return rows


def _convert(rows: Iterable[dict], fn: Callable[[dict], Item | None]) -> list[Item]:
    return [item for item in map(fn, rows) if item is not None]


def split_by_hash(items: list[Item], test_fraction: float = 0.2, salt: str = "asdiv") -> tuple[list[Item], list[Item]]:
    """Deterministic train/test split for datasets published without one (ASDiv): a question goes to test
    when the hash of its normalised text falls below test_fraction. Same result on every rebuild."""
    import hashlib
    train, test = [], []
    for item in items:
        digest = hashlib.sha1(f"{salt}:{normalise(item.question)}".encode()).hexdigest()
        (test if int(digest[:8], 16) / 2**32 < test_fraction else train).append(item)
    return train, test


def _with_tier(items: list[Item], tier: str) -> list[Item]:
    from dataclasses import replace
    return [replace(item, tier=tier) for item in items]


def load_asdiv() -> tuple[list[Item], list[Item]]:
    """ASDiv ships one 2,305-problem split; hold out 20% by hash."""
    return split_by_hash(_convert(_rows("EleutherAI/asdiv"), from_asdiv))


def load_held_out() -> dict[str, list[Item]]:
    """Held-out eval sets at every difficulty tier. None of these is ever trained on."""
    math_test = []
    for subject in MATH_SUBJECTS:
        math_test += _convert(_rows("EleutherAI/hendrycks_math", subject, ["test"]), lambda r: from_math(r, "eval_hard"))
    return {
        "mawps_test": _with_tier(_convert(_rows("MU-NLPC/Calc-mawps", splits=["test"]), from_mawps), "eval_easy"),
        "multiarith_test": _with_tier(_convert(_rows("ChilleD/MultiArith", splits=["test"]), from_multiarith), "eval_easy"),
        "asdiv_test": _with_tier(load_asdiv()[1], "eval_medium"),
        "svamp_test": _with_tier(_convert(_rows("ChilleD/SVAMP", splits=["test"]), from_svamp), "eval_medium"),
        "gsm8k_test": _convert(_rows("openai/gsm8k", "main", ["test"]), lambda r: from_gsm8k(r, "eval_hard")),
        "math_test": math_test,
    }


def load_training_tiers(held_out: dict[str, list[Item]], max_math_level: int = 3) -> tuple[dict[str, list[Item]], dict]:
    """Training tiers from TRAIN splits only (MAWPS validation is left unused); decontaminated against all held-out sets."""
    raw: dict[str, list[Item]] = {
        "easy": _convert(_rows("MU-NLPC/Calc-mawps", splits=["train"]), from_mawps)
                + _convert(_rows("ChilleD/MultiArith", splits=["train"]), from_multiarith),
        "medium": load_asdiv()[0] + _convert(_rows("ChilleD/SVAMP", splits=["train"]), from_svamp),
        "hard": [],
    }
    for subject in MATH_SUBJECTS:
        rows = [r for r in _rows("EleutherAI/hendrycks_math", subject, ["train"])
                if (level := math_level(r)) is not None and level <= max_math_level]
        raw["hard"] += _convert(rows, from_math)
    raw["hard"] += _convert(_rows("openai/gsm8k", "main", ["train"]), from_gsm8k)
    all_held = [item for items in held_out.values() for item in items]
    # Clean easiest tier first, so a question shared by two tiers stays in the easier one.
    ordered = [item for tier in ("easy", "medium", "hard") for item in raw[tier]]
    kept, counts = clean_training_items(ordered, all_held)
    tiers = {tier: [item for item in kept if item.tier == tier] for tier in ("easy", "medium", "hard")}
    report = {"raw": {t: len(v) for t, v in raw.items()}, "cleaning": counts,
              "kept": {t: len(v) for t, v in tiers.items()}}
    return tiers, report


# --- the tier-mixing controller ----------------------------------------------------------------------------
@dataclass
class TieredCurriculum:
    """Samples from tiers by a mixing position; every 50 RL steps, adjust() moves it by `step`.

    position 1.0 = all 'easy' (with a warmup tier at index 0); 1.5 = half easy, half medium; etc.
    Solve rate above harder_above moves one step harder; below easier_below moves one step easier.
    """
    tiers: dict[str, list[Item]]
    start_tier: str = "easy"
    step: float = 0.5
    harder_above: float = 0.8
    easier_below: float = 0.1
    position: float = field(init=False)
    _rates: list[float] = field(default_factory=list, init=False)
    history: list[tuple[float, float, float]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.names = [name for name in TIER_ORDER if self.tiers.get(name)]
        if self.start_tier not in self.names:
            raise ValueError(f"start tier {self.start_tier!r} has no items")
        self.position = float(self.names.index(self.start_tier))

    def mix(self) -> dict[str, float]:
        lower = int(self.position)
        frac = self.position - lower
        weights = {name: 0.0 for name in self.names}
        weights[self.names[lower]] = 1.0 - frac
        if frac > 0:
            weights[self.names[lower + 1]] = frac
        return weights

    def record(self, solve_rate: float) -> None:
        if not 0.0 <= solve_rate <= 1.0:
            raise ValueError("solve_rate must be in [0, 1]")
        self._rates.append(solve_rate)

    def adjust(self) -> float:
        if not self._rates:
            return self.position
        mean_rate = sum(self._rates) / len(self._rates)
        old = self.position
        if mean_rate > self.harder_above:
            self.position = min(self.position + self.step, len(self.names) - 1.0)
        elif mean_rate < self.easier_below:
            self.position = max(self.position - self.step, 0.0)
        self.history.append((old, mean_rate, self.position))
        self._rates.clear()
        return self.position

    def sample(self, n: int, rng: random.Random) -> list[Item]:
        weights = self.mix()
        names = [name for name, w in weights.items() if w > 0]
        probs = [weights[name] for name in names]
        return [rng.choice(self.tiers[rng.choices(names, probs)[0]]) for _ in range(n)]


def warmup_items(n: int = 2000, seed: int = 0) -> list[Item]:
    """Generated pure-arithmetic problems (levels 1-2 of rl.curriculum) as the fallback warm-up tier."""
    from .curriculum import make_problem
    rng = random.Random(seed)
    items = {}
    while len(items) < n:
        problem = make_problem(rng.choice([1, 2]), rng)
        items[problem.question] = Item(problem.question, str(problem.answer), True, "generated", "warmup")
    return list(items.values())
