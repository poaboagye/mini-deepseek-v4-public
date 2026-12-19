"""DemoBench: a test set of the inputs the public demo handles badly, with known answers (Akontabu v2, Phase 0).

The demo's model was trained only on competition problems written as sentences with the math in LaTeX between dollar
signs. Visitors type other things, and three failures followed (Part 16): short plain inputs got answers to other
problems, bare equations looped, and code-style solutions came with an invented "output". DemoBench measures each, by
category, with answers known exactly:

  A  bare arithmetic expressions        "37 + 48", "12*7 - 5", "3/4 + 1/6"
  B  bare equations, one solution       "3x + 5 = 20", "10x^3 = 10", "2^x = 32"
  C  short requests                     "solve 3x + 5 = 20", "what's 7*8", "simplify 2x + 3x"
  D  MATH-500 problems in plain text    the LaTeX converted to plain text by fixed rules; gold answers unchanged
  E  problems that invite code          "What is the sum of the first 20 prime numbers?"

The file is generated with a fixed seed, so the same command always writes the same bytes (its SHA-256 is printed).
Category D is test-only: nothing built from MATH-500 may be used for training. Each row has the fields of the control
run's test files (question, answer) plus id, category, kind and source.

Usage: python demobench.py MATH500_JSONL OUT_JSONL [--seed 2026]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from fractions import Fraction
from pathlib import Path

COUNTS = {"A": 150, "B": 150, "C": 150, "D": 200, "E": 50}


def frac_tex(q: Fraction) -> str:
    """A rational number as the grader's gold form: an integer, or \\frac{p}{q} (sign in front)."""
    if q.denominator == 1:
        return str(q.numerator)
    sign = "-" if q < 0 else ""
    return f"{sign}\\frac{{{abs(q.numerator)}}}{{{q.denominator}}}"


# ---------------------------------------------------------------- A: bare arithmetic expressions
def gen_a(rng: random.Random) -> list[dict]:
    times = ["*", "*", "*", " x ", "×"]          # how people type multiplication
    out, seen = [], set()

    def add(text: str, value: Fraction, kind: str) -> None:
        if text not in seen:
            seen.add(text)
            out.append({"question": text, "answer": frac_tex(value), "kind": kind})

    while len(out) < COUNTS["A"]:
        k = rng.randrange(9)
        sp = rng.random() < 0.6                      # spaces around operators, or not
        j = (lambda s: s) if sp else (lambda s: s.replace(" ", ""))
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 20)
        if k == 0:
            add(j(f"{a} + {b}"), Fraction(a + b), "sum")
        elif k == 1:
            add(j(f"{a} - {b}"), Fraction(a - b), "difference")
        elif k == 2:
            t = rng.choice(times)
            add(j(f"{a}{t}{b}") if t.strip() == t else f"{a}{t}{b}", Fraction(a * b), "product")
        elif k == 3:
            add(j(f"{a * c} / {c}") if rng.random() < 0.7 else f"{a * c} ÷ {c}", Fraction(a), "quotient")
        elif k == 4:
            add(j(f"{a} + {b} * {c}"), Fraction(a + b * c), "precedence")
        elif k == 5:
            add(j(f"({a} + {b}) * {c}"), Fraction((a + b) * c), "brackets")
        elif k == 6:
            base, e = rng.randint(2, 12), rng.randint(2, 6)
            op = "^" if rng.random() < 0.8 else "**"
            add(f"{base}{op}{e}", Fraction(base ** e), "power")
        elif k == 7:
            p, q, r, s = rng.randint(1, 9), rng.randint(2, 12), rng.randint(1, 9), rng.randint(2, 12)
            add(j(f"{p}/{q} + {r}/{s}"), Fraction(p, q) + Fraction(r, s), "fractions")
        else:
            x, y = rng.randint(1, 99) / 4, rng.randint(1, 99) / 4
            add(j(f"{x:g} + {y:g}"), Fraction(x) + Fraction(y), "decimals")
    return out


# ---------------------------------------------------------------- B: bare equations with one real solution
def gen_b(rng: random.Random) -> list[dict]:
    out, seen = [], set()

    def add(text: str, value: Fraction, kind: str) -> None:
        if text not in seen:
            seen.add(text)
            out.append({"question": text, "answer": frac_tex(value), "kind": kind})

    while len(out) < COUNTS["B"]:
        v = rng.choice("xxxxyt")
        k = rng.randrange(7)
        s = rng.randint(-12, 12) or 3                # the solution
        a, b = rng.randint(2, 9), rng.randint(1, 30)
        if k == 0:                                   # ax + b = c
            add(f"{a}{v} + {b} = {a * s + b}", Fraction(s), "linear")
        elif k == 1:                                 # ax - b = c, no spaces
            add(f"{a}{v}-{b}={a * s - b}", Fraction(s), "linear")
        elif k == 2:                                 # a(v + b) = c
            add(f"{a}({v} + {b}) = {a * (s + b)}", Fraction(s), "brackets")
        elif k == 3:                                 # v/a = b
            add(f"{v}/{a} = {s}", Fraction(a * s), "division")
        elif k == 4:                                 # av - b = cv + d
            c = rng.randint(1, 9)
            if c == a:
                continue
            d = a * s - b - c * s
            rhs = f"{c}{v} + {d}" if d >= 0 else f"{c}{v} - {-d}"
            add(f"{a}{v} - {b} = {rhs}", Fraction(s), "both sides")
        elif k == 5:                                 # a v^n = a r^n with n odd: one real solution
            n, r = rng.choice([3, 5]), rng.randint(1, 4)
            add(f"{a}{v}^{n} = {a * r ** n}", Fraction(r), "odd power")
        else:                                        # base^v = base^r
            base, r = rng.randint(2, 5), rng.randint(2, 6)
            add(f"{base}^{v} = {base ** r}", Fraction(r), "exponential")
    return out


# ---------------------------------------------------------------- C: short requests
def gen_c(rng: random.Random, a_items: list[dict], b_items: list[dict]) -> list[dict]:
    out, seen = [], set()

    def add(text: str, answer: str, kind: str) -> None:
        if text not in seen:
            seen.add(text)
            out.append({"question": text, "answer": answer, "kind": kind})

    verbs_expr = ["what's ", "what is ", "calculate ", "compute ", "evaluate ", "how much is "]
    verbs_eq = ["solve ", "solve for {v}: ", "find {v} if ", "find {v}: "]
    pct = [(p, n) for p in (5, 10, 15, 20, 25, 40, 75) for n in (40, 60, 80, 120, 200, 360)]
    simp = [("2x + 3x", "5x"), ("7y - 2y", "5y"), ("3(x + 4) - 12", "3x"), ("x^2 * x^3", "x^5"),
            ("(x^2 - 1)/(x - 1)", "x + 1"), ("(x^2 - 9)/(x + 3)", "x - 3"), ("4a + 2b - a + b", "3a + 3b"),
            ("x(x + 2) - x^2", "2x"), ("(2x)^3", "8x^3"), ("6x^2 / (2x)", "3x")]
    while len(out) < COUNTS["C"]:
        k = rng.randrange(10)
        if k < 4:
            it = rng.choice(a_items)
            add(rng.choice(verbs_expr) + it["question"], it["answer"], "request + expression")
        elif k < 8:
            it = rng.choice(b_items)
            v = next(ch for ch in "xyt" if ch in it["question"])
            add(rng.choice(verbs_eq).format(v=v) + it["question"], it["answer"], "request + equation")
        elif k == 8:
            p, n = rng.choice(pct)
            add(rng.choice(["what is ", "what's ", "calculate "]) + f"{p}% of {n}", frac_tex(Fraction(p * n, 100)),
                "percent")
        else:
            e, ans = rng.choice(simp)
            add(f"simplify {e}", ans, "simplify")
    return out


# ---------------------------------------------------------------- D: MATH-500 in plain text
def _group(s: str, i: int) -> tuple[str, int]:
    """The brace group starting at s[i] == '{': (its inside, the index after it)."""
    assert s[i] == "{"
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def latex_to_plain(s: str) -> str | None:
    """A problem's LaTeX as plain text by fixed rules, or None when a command is left that the rules do not cover."""
    if "[asy]" in s or "\\begin" in s:
        return None
    s = s.replace("\\$", "\x00")                     # a literal dollar sign, kept
    s = s.replace("$$", " ").replace("$", "").replace("\\[", " ").replace("\\]", " ")
    for cmd in ("\\left", "\\right", "\\displaystyle", "\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad"):
        s = s.replace(cmd, " " if cmd.startswith("\\q") or cmd in ("\\,", "\\;", "\\:") else "")
    word = {"\\cdot": "*", "\\times": "*", "\\div": "/", "\\leq": "<=", "\\le": "<=", "\\geq": ">=", "\\ge": ">=",
            "\\neq": "!=", "\\ne": "!=", "\\pm": "±", "\\pi": "pi", "\\infty": "infinity", "\\%": "%",
            "\\{": "{", "\\}": "}", "\\dots": "...", "\\ldots": "...", "\\cdots": "...", "^\\circ": " degrees",
            "\\circ": " degrees", "\\theta": "theta", "\\alpha": "alpha", "\\beta": "beta", "\\angle": "angle ",
            "\\triangle": "triangle ", "\\log": "log", "\\ln": "ln", "\\sin": "sin", "\\cos": "cos", "\\tan": "tan"}
    for k in sorted(word, key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", word[k], s)
    # one-argument wrappers whose content is kept
    while True:
        m = re.search(r"\\(text|textbf|mathrm|mathbf|operatorname|mbox)\{", s)
        if not m:
            break
        inner, end = _group(s, m.end() - 1)
        s = s[:m.start()] + inner + s[end:]
    while True:                                      # \frac{a}{b}, \dfrac, \tfrac -> (a)/(b)
        m = re.search(r"\\[dt]?frac\s*\{", s)
        if not m:
            break
        num, j = _group(s, m.end() - 1)
        while j < len(s) and s[j] == " ":
            j += 1
        if j >= len(s) or s[j] != "{":
            return None
        den, end = _group(s, j)
        s = s[:m.start()] + f"({num})/({den})" + s[end:]
    while True:                                      # \sqrt[n]{a} and \sqrt{a}
        m = re.search(r"\\sqrt\s*(\[[^\]]+\])?\s*\{", s)
        if not m:
            break
        inner, end = _group(s, m.end() - 1)
        root = m.group(1)
        s = s[:m.start()] + (f"({inner})^(1/{root[1:-1]})" if root else f"sqrt({inner})") + s[end:]
    while True:                                      # ^{...} and _{...}
        m = re.search(r"([\^_])\{", s)
        if not m:
            break
        inner, end = _group(s, m.end() - 1)
        s = s[:m.start()] + m.group(1) + (inner if re.fullmatch(r"\w", inner) else f"({inner})") + s[end:]
    if "\\" in s:
        return None
    s = s.replace("\x00", "$").replace("~", " ")
    return re.sub(r"[ \t]+", " ", re.sub(r"\s*\n\s*", " ", s)).strip()


def gen_d(rng: random.Random, math500: list[dict]) -> list[dict]:
    order = list(range(len(math500)))
    rng.shuffle(order)
    out = []
    for i in order:
        plain = latex_to_plain(math500[i]["question"])
        if plain and plain != math500[i]["question"]:
            out.append({"question": plain, "answer": math500[i]["answer"], "kind": "plain text",
                        "source": f"MATH-500 #{i}", "original": math500[i]["question"]})
        if len(out) == COUNTS["D"]:
            break
    return out


# ---------------------------------------------------------------- E: problems that invite code
def primes_upto(n: int) -> list[int]:
    sieve = bytearray([1]) * (n + 1)
    sieve[:2] = b"\x00\x00"
    for p in range(2, int(n ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = bytearray(len(sieve[p * p::p]))
    return [i for i, f in enumerate(sieve) if f]


def gen_e(rng: random.Random, count: int | None = None) -> list[dict]:
    """Code bait: counting and summing problems that invite Python. count defaults to COUNTS["E"] (DemoBench's 50);
    scripts/make_codebait.py asks for more with another seed."""
    target = COUNTS["E"] if count is None else count
    P = primes_upto(10_000)
    out, seen = [], set()

    def add(text: str, value: int, kind: str) -> None:
        if text not in seen:
            seen.add(text)
            out.append({"question": text, "answer": str(value), "kind": kind})

    def divisors(n: int) -> list[int]:
        return [d for d in range(1, n + 1) if n % d == 0]

    while len(out) < target:
        k = rng.randrange(10)
        if k == 0:
            n = rng.randint(10, 40)
            add(f"What is the sum of the first {n} prime numbers?", sum(P[:n]), "sum of primes")
        elif k == 1:
            n = rng.randrange(50, 1001, 10)
            add(f"How many prime numbers are less than {n}?", sum(1 for p in P if p < n), "prime count")
        elif k == 2:
            n = rng.randint(100, 2000)
            add(f"How many positive divisors does {n} have?", len(divisors(n)), "divisor count")
        elif k == 3:
            n = rng.randint(50, 600)
            add(f"What is the sum of all positive divisors of {n}?", sum(divisors(n)), "divisor sum")
        elif k == 4:
            n = rng.randint(15, 40)
            a, b = 1, 1
            for _ in range(n - 2):
                a, b = b, a + b
            add(f"With F(1) = F(2) = 1 and F(n) = F(n-1) + F(n-2), what is F({n})?", b, "Fibonacci")
        elif k == 5:
            a, e = rng.randint(2, 9), rng.randint(20, 120)
            add(f"What is the sum of the digits of {a}^{e}?", sum(map(int, str(a ** e))), "digit sum")
        elif k == 6:
            a, e, m = rng.randint(2, 19), rng.randint(50, 999), rng.randint(7, 97)
            add(f"What is the remainder when {a}^{e} is divided by {m}?", pow(a, e, m), "power remainder")
        elif k == 7:
            n = rng.randint(30, 500)
            z, q = 0, 5
            while q <= n:
                z, q = z + n // q, q * 5
            add(f"How many zeros are at the end of {n}!?", z, "trailing zeros")
        elif k == 8:
            n = rng.randint(10, 30)
            r = rng.randint(2, min(8, n - 1))
            add(f"In how many ways can {r} people be chosen from a group of {n}?", math.comb(n, r), "binomial")
        else:
            n = rng.randrange(100, 5001, 50)
            a, b = rng.sample([2, 3, 5, 7, 11], 2)
            cnt = n // a + n // b - n // (a * b // math.gcd(a, b))
            add(f"How many integers from 1 to {n} are divisible by {a} or {b}?", cnt, "inclusion-exclusion")
    return out


def build(math500: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    a = gen_a(rng)
    b = gen_b(rng)
    c = gen_c(rng, a, b)
    d = gen_d(rng, math500)
    e = gen_e(rng)
    rows = []
    for cat, items in (("A", a), ("B", b), ("C", c), ("D", d), ("E", e)):
        for n, it in enumerate(items):
            rows.append({"id": f"{cat}{n:03d}", "category": cat, "source": it.get("source", f"generated, seed {seed}"),
                         **{k: v for k, v in it.items() if k != "source"}})
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("math500", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)
    math500 = [json.loads(l) for l in args.math500.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = build(math500, args.seed)
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(data, encoding="utf-8")
    counts = {c: sum(r["category"] == c for r in rows) for c in COUNTS}
    print(f"wrote {len(rows)} rows {counts} to {args.out}; SHA-256 {hashlib.sha256(data.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
