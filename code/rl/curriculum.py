"""Arithmetic word problems with adjustable difficulty, and the solve-rate controller (plan decision 3).

Levels:
  1  two-number addition / subtraction            "What is 23 + 47?"
  2  three numbers, or one multiplication          "What is 58 + 27 - 19?", "What is 34 times 7?"
  3  one-step word problems                        "Each pencil costs $3. How much do 9 pencils cost?"
  4  two-step word problems                        "A store sells 12 apples at $3 each and 8 oranges at $2 each. ..."
  5  three-step word problems (towards GSM8K)      packs, give-aways, halves, wages minus spending

Controller (from the plan): every 50 RL steps, look at the solve rate since the last check;
above 0.8 move one level harder, below 0.1 move one level easier; 0.3-0.7 is the target zone.
All answers are non-negative integers computed in code.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

NAMES = ["Ava", "Ben", "Chen", "Dara", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jade", "Kofi", "Lena"]
ITEMS = ["apple", "orange", "pencil", "book", "marble", "sticker", "cookie", "card", "shell", "stamp"]
MIN_LEVEL, MAX_LEVEL = 1, 5


@dataclass(frozen=True)
class Problem:
    question: str
    answer: int
    level: int
    template: str


def _level1(rng: random.Random) -> Problem:
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    if rng.random() < 0.5:
        return Problem(f"What is {a} + {b}?", a + b, 1, "add2")
    a, b = max(a, b), min(a, b)
    return Problem(f"What is {a} - {b}?", a - b, 1, "sub2")


def _level2(rng: random.Random) -> Problem:
    if rng.random() < 0.5:
        a, b = rng.randint(20, 99), rng.randint(10, 99)
        c = rng.randint(1, a + b)
        return Problem(f"What is {a} + {b} - {c}?", a + b - c, 2, "add_sub3")
    a, b = rng.randint(11, 99), rng.randint(2, 9)
    return Problem(f"What is {a} times {b}?", a * b, 2, "mul")


def _level3(rng: random.Random) -> Problem:
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.randrange(4)
    if kind == 0:
        a, b = rng.randint(5, 60), rng.randint(2, 40)
        return Problem(f"{name} has {a} {item}s and buys {b} more. How many {item}s does {name} have now?",
                       a + b, 3, "buy_more")
    if kind == 1:
        a = rng.randint(10, 80)
        b = rng.randint(1, a - 1)
        return Problem(f"{name} had {a} {item}s and gave away {b}. How many {item}s are left?", a - b, 3, "give_away")
    if kind == 2:
        price, n = rng.randint(2, 15), rng.randint(2, 12)
        return Problem(f"Each {item} costs ${price}. How much do {n} {item}s cost in dollars?", price * n, 3, "unit_price")
    friends, each = rng.randint(2, 9), rng.randint(2, 12)
    return Problem(f"{name} shares {friends * each} {item}s equally among {friends} friends. "
                   f"How many {item}s does each friend get?", each, 3, "share")


def _level4(rng: random.Random) -> Problem:
    name = rng.choice(NAMES)
    kind = rng.randrange(3)
    if kind == 0:
        item1, item2 = rng.sample(ITEMS, 2)
        a, p1, b, p2 = rng.randint(2, 15), rng.randint(1, 9), rng.randint(2, 15), rng.randint(1, 9)
        return Problem(f"A store sells {a} {item1}s at ${p1} each and {b} {item2}s at ${p2} each. "
                       f"What is the total cost in dollars?", a * p1 + b * p2, 4, "two_items")
    if kind == 1:
        item = rng.choice(ITEMS)
        n, price = rng.randint(2, 9), rng.randint(2, 12)
        money = n * price + rng.randint(1, 50)
        return Problem(f"{name} had ${money}. {name} bought {n} {item}s at ${price} each. "
                       f"How many dollars does {name} have left?", money - n * price, 4, "change")
    per_day, days, extra = rng.randint(5, 30), rng.randint(2, 7), rng.randint(1, 40)
    return Problem(f"{name} reads {per_day} pages a day for {days} days and then reads {extra} more pages. "
                   f"How many pages did {name} read in total?", per_day * days + extra, 4, "pages")


def _level5(rng: random.Random) -> Problem:
    name = rng.choice(NAMES)
    kind = rng.randrange(3)
    if kind == 0:
        item = rng.choice(ITEMS)
        packs, per = rng.randint(2, 8), rng.randint(3, 12)
        give = rng.randint(1, packs * per - 1)
        more = rng.randint(1, 20)
        return Problem(f"{name} buys {packs} packs of {item}s with {per} {item}s in each pack. "
                       f"{name} gives {give} {item}s to a friend and then buys {more} more. "
                       f"How many {item}s does {name} have now?", packs * per - give + more, 5, "packs")
    if kind == 1:
        trays, per = rng.randint(2, 8), rng.randint(6, 24)
        total = trays * per
        sold = rng.randint(1, total - 2)
        if (total - sold) % 2:
            sold += 1
        return Problem(f"A baker makes {trays} trays of {per} cookies. The baker sells {sold} cookies in the morning "
                       f"and half of the remaining cookies in the afternoon. How many cookies are left?",
                       (total - sold) // 2, 5, "baker_half")
    wage, hours, days = rng.randint(8, 25), rng.randint(2, 8), rng.randint(2, 6)
    earned = wage * hours * days
    spent = rng.randint(1, earned - 1)
    return Problem(f"{name} earns ${wage} per hour and works {hours} hours a day for {days} days. "
                   f"{name} spends ${spent} on food. How many dollars does {name} have left?",
                   earned - spent, 5, "wages")


_GENERATORS = {1: _level1, 2: _level2, 3: _level3, 4: _level4, 5: _level5}


def make_problem(level: int, rng: random.Random) -> Problem:
    if level not in _GENERATORS:
        raise ValueError(f"level must be {MIN_LEVEL}..{MAX_LEVEL}, got {level}")
    return _GENERATORS[level](rng)


def fixed_eval_set(per_level: int = 100, seed: int = 1234) -> list[Problem]:
    """A fixed, held-out arithmetic eval set: per_level unique problems at every level."""
    rng = random.Random(seed)
    problems: list[Problem] = []
    for level in range(MIN_LEVEL, MAX_LEVEL + 1):
        seen: set[str] = set()
        while len(seen) < per_level:
            problem = make_problem(level, rng)
            if problem.question not in seen:
                seen.add(problem.question)
                problems.append(problem)
    return problems


@dataclass
class Curriculum:
    """Solve-rate controller. Call record() once per RL step and adjust() every 50 steps."""
    level: int = MIN_LEVEL
    harder_above: float = 0.8
    easier_below: float = 0.1
    _rates: list[float] = field(default_factory=list)
    history: list[tuple[int, float, int]] = field(default_factory=list)  # (old level, mean rate, new level)

    def record(self, solve_rate: float) -> None:
        if not 0.0 <= solve_rate <= 1.0:
            raise ValueError("solve_rate must be in [0, 1]")
        self._rates.append(solve_rate)

    def adjust(self) -> int:
        if not self._rates:
            return self.level
        mean_rate = sum(self._rates) / len(self._rates)
        old = self.level
        if mean_rate > self.harder_above:
            self.level = min(self.level + 1, MAX_LEVEL)
        elif mean_rate < self.easier_below:
            self.level = max(self.level - 1, MIN_LEVEL)
        self.history.append((old, mean_rate, self.level))
        self._rates.clear()
        return self.level

    def sample(self, n: int, rng: random.Random, exclude: set[str] | None = None) -> list[Problem]:
        """n training problems at the current level, skipping any question in exclude (e.g. the eval set)."""
        problems: list[Problem] = []
        while len(problems) < n:
            problem = make_problem(self.level, rng)
            if exclude is None or problem.question not in exclude:
                problems.append(problem)
        return problems
