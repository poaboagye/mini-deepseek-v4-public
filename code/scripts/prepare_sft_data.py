"""Build the math SFT set: one checked solution per question from OpenMathInstruct-2's augmented_gsm8k rows.

Source: nvidia/OpenMathInstruct-2 at Hub revision 469216e3 (CC BY 4.0), fetched and SHA-256-checked by
code/scripts/download_openmathinstruct2.sh. Its augmented_gsm8k rows are new questions that Llama-3.1-405B-Instruct
wrote from GSM8K training questions. The teacher sampled 32 solutions per new question; the majority answer became
expected_answer, with no minimum vote (Toshniwal et al., 2024, arXiv:2410.01560, Sec. 3 and App. C.1), and the
released rows are the solutions that reached it. So the number of rows per question ("votes") is the size of the
majority out of 32: the teacher's own confidence in the label.

Plan: REVISED-CLAUDE-CODE-INSTRUCTIONS.md, Hour 7.25-7.75 (math SFT data in the <think>/<answer> format, one
template for SFT, RL and eval). Lab notebook: "2026-11-25 · SFT data".

Question filters, in this order (every drop is counted in manifest.json; examples in audit_examples.json):
  1. one expected answer per question, parsing as exactly one number with our reward parser (rl.rewards);
  2. votes >= --min-votes (default 16: at least half of the teacher's 32 samples agreed);
  3. question longer than --max-question-tokens (the dataset card's advice, 1,024 Llama tokens);
  4. exact or 10-gram overlap with any held-out test question or any RL curriculum question, using
     rl.curriculum_data.clean_training_items, the rule our RL curriculum was built with (it also drops repeats);
  5. number-masked 10-gram overlap with a held-out test question: the same wording with different numbers;
  6. embedding near-duplicate of a held-out test question, using multi-qa-MiniLM-L6-cos-v1 (the retriever the
     dataset's authors used for their own decontamination). A question is dropped if its cosine to its nearest
     test question is >= --embed-drop, or >= --embed-drop-same-answer when both have the same answer. The authors
     decontaminated against GSM8K, MATH, AMC 2023 and AIME 2024 test sets only; steps 5 and 6 also cover MAWPS,
     MultiArith, ASDiv and SVAMP, whose style their GSM8K augmentation prompt imitates.
Solution checks (a question with no passing solution is dropped):
  0. the dataset authors' own SFT rules, in their order (NeMo-Skills docs/releases/openmathinstruct2/dataset.md and
     training/data_preparation_utils, commit bcf059af55c2, audited before reuse; see the lab notebook): cut the text
     after the line holding the final \\boxed{} (their TrimSolutions), then drop solutions under 200 characters;
     then drop unfinished ones, ending in a letter or a comma (the teacher's text was cut off, as in "Rachel is
     \\boxed{6} years ol", or lacks closing punctuation);
  a. exactly one balanced \\boxed{...}, whose value equals the expected answer;
  b. no <think>/<answer> tags or <|special|> tokens in the text;
  c. the light LaTeX converts to plain text ($...$, \\times, \\cdot, \\div, \\frac{a}{b}, \\text{...}, \\%, \\$);
     any other LaTeX rejects the solution, and so does a LaTeX mixed number (9\\frac{1}{3}, which would read as
     9 * 1/3 once rewritten). A $ opens math only when the text up to the next $ on its line holds a digit and no
     English word; any other $ is a currency sign and stays ("The sofa is $300.");
  d. no machine floats (a decimal with 8 or more digits after the point, such as 0.6666666666666666);
  e. no rounding or approximation wording, and no "can't have a fraction of ..." patching of an ill-posed question;
  f. every arithmetic equation written in the solution is exactly true in Fraction arithmetic: a step that holds
     only after rounding (40 * 2/3 = 26.67) or not at all (12 * 3 = 38) rejects the solution. A leading bare number
     that differs from the next value is a label or a coefficient, not a claim, and is skipped
     ("attendees in 2022 = 2415 - 1550 = 865"), as is a final number glued to a letter ("9 * 15 = 3x"). The
     arithmetic is read as a person reads it (build 3's blind label check): currency is dropped, "x" and implicit
     multiplication are made explicit ("(2/3) x 160", "(2/3)(739)"), clock times and a full stop after a number end a
     run, sentence punctuation and unbalanced brackets are trimmed, and a line starting with "=" continues the line
     before it. A second reading also drops unit words and per-units ("880 minutes / 60", "$1000/month") but may only
     report a rounded step, never a false one: in build 4 a single reading turned true algebra ("gives x - 8 = 12")
     and mixed units ("4 hours + 30 minutes") into false flags;
  g. no computed value that differs from a decimal label but rounds to it ("she read 11/3 hours … 3.67 hours" with
     the label 3.67), including a division said in words ("divide $1180 by 3 to get $393.33", for labels with two or
     more decimals): the label would then be a rounding, and our checker compares exactly.
A question is dropped when at least half of its solutions were rejected for rounding (e, f's rounded steps, g): the
teacher itself had to round, so the question has no exact answer (--max-rounding-share).
The shortest passing solution in Llama 3.2 tokens (ties broken by SHA-1 of the text) is kept, written as
    <think>\\n{solution with \\boxed{X} replaced by X}\\n</think>\\n<answer>{X}</answer>
and dropped if it exceeds --max-response-tokens (default 768, where the RL soft length penalty starts). Every kept
example is asserted to score correct, with the format bonus, under rl.rewards.score_response. One question in 50
(by SHA-1 of the question) goes to the validation file. spot_check.json holds seeded random samples of the kept
examples and of each filter's drops, for manual review; dropped_questions.jsonl lists every dropped question with
its reason. Lab notebook, build 1: the inspection of its drops is why rules c, d and f read as they do.

Usage (from MyModel/code):
  python3 scripts/prepare_sft_data.py \\
      --input-dir ../data/sft/openmathinstruct2/469216e3f46f4dacf476b382e192485ea51a143e \\
      --curriculum-dir ../data/curriculum --tokenizer ../data/tokenizer/llama-3.2/tokenizer.json --out-dir ../data/sft
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.curriculum_data import NGRAM, Item, clean_training_items, normalise  # noqa: E402
from rl.rewards import format_ok, parse_number, score_response  # noqa: E402

SOURCE = "augmented_gsm8k"
COLUMNS = ["problem", "generated_solution", "expected_answer", "problem_source"]
EMBED_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
EMBED_REVISION = "b207367332321f8e44f96e224ef15bc607f4dbf0"
RL_TIERS = ("warmup", "easy", "medium", "hard")
VALID_MODULUS = 50     # one question in 50 (2%) goes to the validation file
AUDIT_EXAMPLES = 20    # examples kept per drop reason in audit_examples.json
POOL = 400             # candidates kept per reason for the spot-check samples


# --- text conversion ----------------------------------------------------------------------------------------------
def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def replace_boxed(text: str) -> tuple[str, list[str]] | None:
    """Replace every \\boxed{X} with X (nested braces handled); None if a \\boxed{ is unbalanced."""
    out, contents, i = [], [], 0
    while (start := text.find("\\boxed{", i)) >= 0:
        j, depth = start + len("\\boxed{"), 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth:
            return None
        inner = text[start + len("\\boxed{"):j - 1]
        out += [text[i:start], inner]
        contents.append(inner.strip())
        i = j
    out.append(text[i:])
    return "".join(out), contents


_FRAC = re.compile(r"\\[dt]?frac\{\s*(-?[\d.,]+)\s*\}\{\s*(-?[\d.,]+)\s*\}")
_TEXTCMD = re.compile(r"\\(?:text|mathrm|textbf|mbox)\{([^{}]*)\}")
_SIMPLE = [(re.compile(r"\\times(?![A-Za-z])"), "*"), (re.compile(r"\\cdot(?![A-Za-z])"), "*"),
           (re.compile(r"\\div(?![A-Za-z])"), "/"), (re.compile(r"\\left(?![A-Za-z])"), ""),
           (re.compile(r"\\right(?![A-Za-z])"), ""), (re.compile(r"\\%"), "%"), (re.compile(r"\\[,;!]"), ""),
           (re.compile(r"\\[()]"), ""), (re.compile(r"\^\{(\d+)\}"), r"^\1")]


_LATEX_CMD = re.compile(r"\\[A-Za-z]+")


def _is_math(segment: str) -> bool:
    """Text between two $ is math when it holds a digit and no English word once LaTeX commands are removed."""
    bare = _LATEX_CMD.sub("", _TEXTCMD.sub("", segment))
    return bool(re.search(r"\d", bare)) and not re.search(r"[A-Za-z]", bare)


def _strip_math_delimiters(line: str) -> str:
    """Remove the $...$ around inline math and keep every other $ as a currency sign.

    The teacher writes money as a lone $ ("The sofa is $300.") on the same lines as $...$ math, so a $ opens math
    only when the text up to the next $ on the line is math (build 1 rejected 16% of solutions by assuming otherwise)."""
    out, i = [], 0
    while (j := line.find("$", i)) >= 0:
        k = line.find("$", j + 1)
        if k >= 0 and _is_math(line[j + 1:k]):
            out += [line[i:j], line[j + 1:k]]
            i = k + 1
        else:
            out.append(line[i:j + 1])
            i = j + 1
    out.append(line[i:])
    return "".join(out)


def to_plain(text: str) -> str | None:
    """Light LaTeX to plain text: math delimiters removed, simple commands rewritten; None if other LaTeX remains."""
    if re.search(r"\d\s*\\[dt]?frac", text):
        return None   # a mixed number: 9\frac{1}{3} is 9 1/3, but rewritten as "9(1/3)" it would read as 9 * 1/3
    text = text.replace("\\$", "\x00").replace("$$", "$")     # an escaped dollar is a literal dollar sign
    text = "\n".join(_strip_math_delimiters(line) for line in text.split("\n"))
    text = _FRAC.sub(r"(\1/\2)", text)            # parenthesised so 6 / \frac{1}{2} keeps its meaning
    text = _TEXTCMD.sub(r"\1", text)
    for pattern, replacement in _SIMPLE:
        text = pattern.sub(replacement, text)
    text = text.replace("\x00", "$")
    if "\\" in text or "{" in text or "}" in text:
        return None
    text = re.sub(r"[ \t]{2,}", " ", text)        # e.g. "5 \text{ miles}" would leave two spaces
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# Rounding as a verb ("we round this number to 26"), not the noun ("each round of the game", "a round trip").
_ROUNDING = re.compile(
    r"\b(?:rounded|rounding|approximately|approximate|approx)\b|≈"
    r"|\bround(?:s|ed|ing)?\s+(?:(?:up|down|off|it|this|that|these|those|the|to|our|them|each|its|his|her|their)\b"
    r"|\$?\d[\d.,]*\s+(?:to|up|down)\b)"  # also "we can round 9.6 to 10", but not "in round 2, she scored"
    r"|\bnearest\s+(?:whole|integer|dollar|cent|tenth|hundredth)\b"
    r"|\b(?:can[’']t|cannot|can not|couldn[’']t|could not)\s+(?:[A-Za-z]+\s+){1,3}?(?:a |an )?"
    r"(?:fraction|part|portion)\b",       # "can't have / cannot discard / can't throw away a fraction of ..."
    re.IGNORECASE)


# --- exact checking of the arithmetic written in a solution ---------------------------------------------------------
_SPAN = re.compile(r"[0-9.()+\-*/= ,]+")
_TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|\.\d+|[()+\-*/])")
_LITERAL = re.compile(r"-?\d+(?:\.(\d+))?")


def parse_arithmetic(text: str) -> Fraction | None:
    """Exact value of an expression of numbers, + - * / and parentheses; None if it is anything else."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text).strip()
    tokens, pos = [], 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match:
            return None
        tokens.append(match.group(1))
        pos = match.end()
    index = 0

    def peek():
        return tokens[index] if index < len(tokens) else None

    def take():
        nonlocal index
        index += 1
        return tokens[index - 1]

    def factor():
        tok = peek()
        if tok in ("-", "+"):
            take()
            value = factor()
            return None if value is None else (-value if tok == "-" else value)
        if tok == "(":
            take()
            value = expr()
            if value is None or peek() != ")":
                return None
            take()
            return value
        if tok is None or tok in "()+-*/":
            return None
        return Fraction(take())

    def term():
        value = factor()
        while value is not None and peek() in ("*", "/"):
            op, right = take(), factor()
            if right is None or (op == "/" and right == 0):
                return None
            value = value * right if op == "*" else value / right
        return value

    def expr():
        value = term()
        while value is not None and peek() in ("+", "-"):
            op, right = take(), term()
            if right is None:
                return None
            value = value + right if op == "+" else value - right
        return value

    result = expr()
    return result if result is not None and index == len(tokens) else None


_PER_UNIT = re.compile(r"/[A-Za-z]+\b")                                       # "$1000/month" -> "$1000"
# Unit words between a number and an operator ("880 minutes / 60" -> "880 / 60"). Words of one letter are variables
# ("gives x - 8 = 12"), never units (build 4 ate them and flagged true algebra as false).
_UNIT_WORDS = re.compile(r"(?<=\d)((?:\s+[A-Za-z][A-Za-z'’-]+)+)(?=\s*[*/+\-=])")


def arithmetic_view(line: str, strip_units: bool = False) -> str:
    """A line as the arithmetic a reader sees: currency removed, implicit or "x" multiplication made explicit,
    clock times and sentence-ending full stops breaking a run, and, with strip_units, unit words and per-units
    removed. Build 3's label check found rounded steps hidden by units ("880 minutes / 60 = 14.67 hours",
    "$1000/month / 30 days/month = $33.33/day") and by notation ("(2/3) x 160", "(2/3)(739)")."""
    line = line.replace("$", "").replace("×", "*").replace("÷", "/")
    line = re.sub(r"\b\d{1,2}:\d{2}\b", " clock ", line)      # "8:55 + 25 minutes = 9:20" is not arithmetic
    line = re.sub(r"(?<=\d)\.(?=\s|$)", " | ", line)           # "of 230. 2/3 * 230" is two runs, not one
    if strip_units:
        line = _PER_UNIT.sub("", line)
        line = _UNIT_WORDS.sub("", line)
    line = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])", " * ", line)
    line = re.sub(r"\)\s*\(", ")*(", line)
    line = re.sub(r"(?<=\d)\(", "*(", line)
    return re.sub(r"\)(?=\d)", ")*", line)


def join_continued_equations(text: str) -> str:
    """Join a line that starts with "=" to the line before it: "x = (2/3)(739)\\n= 493" is one chain."""
    return re.sub(r"\n[ \t]*(?==)", " ", text)


def clean_side(side: str) -> str:
    """One side of an equation without sentence punctuation or unbalanced brackets: "(32 / 3" -> "32 / 3",
    "8 (" -> "8", ". 100 / 3" (after "i.e.") -> "100 / 3". A leading ".5" keeps its point."""
    side = re.sub(r"^[.,\s]+(?!\d)", "", side.strip()).strip().rstrip(".,").strip()   # also "i.e., 400 * 2/3"
    while side.startswith("(") and side.count("(") > side.count(")"):
        side = side[1:].strip()
    while side.endswith(")") and side.count(")") > side.count("("):
        side = side[:-1].strip()
    while side.endswith("("):
        side = side[:-1].strip()
    return side


def check_equations(text: str) -> tuple[int, int, int]:
    """(chains checked, chains true only after rounding, chains false) for the arithmetic equations in text.

    Two readings: the text as written, which may report a false or a rounded step, and the text with unit words
    removed, which may report only a rounded step. A run that needs its units removed ("880 minutes / 60 = 14.67")
    can reveal a hidden rounding but cannot fake an error, as mixed units would ("4 hours + 30 minutes = 4.5 hours");
    build 4 used one reading and flagged true steps as false."""
    raw = _check_equations_view(text, strip_units=False)
    units = _check_equations_view(text, strip_units=True)
    return max(raw[0], units[0]), max(raw[1], units[1]), raw[2]


def _check_equations_view(text: str, strip_units: bool) -> tuple[int, int, int]:
    """(chains checked, chains true only after rounding, chains false) for the arithmetic equations in text.

    A chain is a run like "(1.5 * 2) + 12 = 3 + 12 = 15" with only numbers and operators between the equals signs;
    words, units, % and : break runs, and a run that starts with an operator (cut out of a sentence) or holds no
    operator is not checked. "True after rounding" means within half a unit of the last decimal written."""
    checked = rounded = wrong = 0
    for line in join_continued_equations(text).splitlines():
        line = arithmetic_view(line, strip_units)
        for match in _SPAN.finditer(line):
            span = match.group(0)
            if "=" not in span:
                continue
            sides = [clean_side(s) for s in span.split("=")]
            if sides and not sides[0]:
                sides = sides[1:]
            if sides and not sides[-1]:
                sides = sides[:-1]
            # A number glued to a letter is a coefficient, not a result: "9 * 15 = 3x" does not claim 135 = 3.
            if sides and match.end() < len(line) and line[match.end()].isalpha() and span[-1:].isdigit():
                sides = sides[:-1]
            if len(sides) < 2 or not all(sides) or sides[0][0] in "+-*/":
                continue
            if not any(op in side for side in sides for op in "+-*/"):
                continue
            values = [parse_arithmetic(side) for side in sides]
            if any(v is None for v in values):
                continue
            # A leading bare number that differs from the next value is a label cut out of the sentence
            # ("attendees in 2022 = 2415 - 1550 = 865") or a coefficient ("15 = (1/3)x"), not a claim: skip it.
            while len(values) >= 2 and _LITERAL.fullmatch(sides[0].replace(",", "")) and values[0] != values[1]:
                sides, values = sides[1:], values[1:]
            if len(sides) < 2 or not any(op in side for side in sides for op in "+-*/"):
                continue
            checked += 1
            status = "ok"
            for (a, sa), (b, sb) in zip(zip(values, sides), zip(values[1:], sides[1:])):
                if a == b:
                    continue
                places = [len(m.group(1) or "") for s in (sa, sb) if (m := _LITERAL.fullmatch(s.replace(",", "")))]
                if places and abs(a - b) <= Fraction(1, 2 * 10 ** max(places)):
                    status = "rounded" if status == "ok" else status
                else:
                    status = "wrong"
            rounded += status == "rounded"
            wrong += status == "wrong"
    return checked, rounded, wrong


_TAGS = ("<think", "</think", "<answer", "</answer", "<|")
_FLOAT_ARTIFACT = re.compile(r"\d\.\d{8,}")   # a machine float such as 0.6666666666666666
# The dataset authors' SFT recipe drops solutions under 200 characters "to avoid the models from generating extremely
# short solutions" (NeMo-Skills docs/releases/openmathinstruct2/dataset.md, commit bcf059af55c2).
MIN_SOLUTION_CHARS = 200
# A question is dropped when at least this share of the teacher's solutions were rejected for rounding: the teacher
# itself had to round, so the question has no exact answer (build 4's inspection: "130.5 pages -> 131", "the hawks can
# only eat whole squirrels -> 68"). Machine floats are style, not rounding, so they do not count.
ROUNDING_REASONS = {"rounding_language", "equation_rounded", "label_is_rounded"}
MAX_ROUNDING_SHARE = 0.5


def trim_after_answer_line(text: str) -> str:
    """Cut everything after the line holding the last \\boxed{...}, as NeMo-Skills' TrimSolutions does.

    Reimplemented (NeMo-Skills is Apache-2.0; its four test cases are reused in our tests): find the last \\boxed{,
    match braces, keep the rest of that line. Unbalanced or absent boxes leave the text unchanged."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return text
    j, depth = start + len("\\boxed{"), 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    if depth:
        return text
    newline = text.find("\n", j)
    return text if newline < 0 else text[:newline]


def rounds_to_label(plain: str, gold: Fraction) -> bool:
    """True when the working computes a value that differs from a decimal label but rounds to it.

    Build 1 kept "So on average she read 11/3 hours. Thus, Emily spent 3.67 hours" with the label 3.67: no equation
    and no rounding word, so the other checks missed it, but under our exact checker 11/3 != 3.67."""
    label = answer_text(gold)
    if "." not in label:
        return False
    places = len(label.split(".")[1])
    tolerance = Fraction(1, 2 * 10 ** places)
    for line in join_continued_equations(plain).splitlines():
        for strip_units in (False, True):
            for span in _SPAN.findall(arithmetic_view(line, strip_units)):
                for side in span.split("="):
                    side = clean_side(side)
                    if not side or side[0] in "+*/":
                        continue
                    value = parse_arithmetic(side)
                    if value is not None and value != gold and abs(value - gold) <= tolerance:
                        return True
    if places >= 2:
        # Division in words ("we divide $1180 by 3 to get $393.33"): two numbers of the text whose quotient rounds
        # to the label without equalling it. Only for labels with 2+ decimals, where a chance match is unlikely.
        numbers = sorted({Fraction(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", plain)})[:60]
        for a in numbers:
            for b in numbers:
                if b and a != b and (q := a / b) != gold and abs(q - gold) <= tolerance:
                    return True
    return False


def check_solution(solution: str, gold: Fraction, min_chars: int = MIN_SOLUTION_CHARS) -> tuple[str | None, str]:
    """(plain think text, "ok") when the solution passes every check, else (None, the first failing check)."""
    solution = trim_after_answer_line(solution)       # the authors' order: trim, then the length rule
    if len(solution) < min_chars:
        return None, "too_short"
    if solution.rstrip()[-1:].isalpha() or solution.rstrip().endswith(","):
        return None, "unfinished"   # cut off mid-word ("Rachel is \boxed{6} years ol"), or no closing punctuation
    replaced = replace_boxed(solution)
    if replaced is None:
        return None, "boxed_unbalanced"
    text, boxed = replaced
    if len(boxed) != 1:
        return None, "boxed_count"
    if parse_number(boxed[0]) != gold:
        return None, "boxed_mismatch"
    if any(tag in solution for tag in _TAGS):
        return None, "tag_in_text"
    plain = to_plain(text)
    if plain is None:
        return None, "latex"
    if _FLOAT_ARTIFACT.search(plain):
        return None, "float_artifact"
    if _ROUNDING.search(plain):
        return None, "rounding_language"
    _, rounded, wrong = check_equations(plain)
    if wrong:
        return None, "equation_wrong"
    if rounded:
        return None, "equation_rounded"
    if rounds_to_label(plain, gold):
        return None, "label_is_rounded"
    return plain, "ok"


def answer_text(value: Fraction) -> str:
    """Canonical <answer> text: "14", "14.5" for a terminating decimal, else "n/d"."""
    if value.denominator == 1:
        return str(value.numerator)
    d = value.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return f"{value.numerator}/{value.denominator}"
    with localcontext() as ctx:
        ctx.prec = 60
        text = format(Decimal(value.numerator) / Decimal(value.denominator), "f")
    return text.rstrip("0").rstrip(".")


def make_response(think: str, answer: str) -> str:
    """The one response format for SFT, RL and eval (rl/rewards.py)."""
    return f"<think>\n{think}\n</think>\n<answer>{answer}</answer>"


# --- contamination ----------------------------------------------------------------------------------------------
def masked_ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    """10-grams of normalised words with every number replaced by N (same wording, different numbers)."""
    words = ["N" if w.isdigit() else w for w in normalise(text).split()]
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def plain_ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = normalise(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def build_index(protected: dict[str, list[Item]], gram_fn) -> tuple[dict[str, set[str]], dict[tuple, dict[str, str]]]:
    """Exact normalised questions per set name, and gram -> {set name: one protected question with that gram}."""
    exact: dict[str, set[str]] = {}
    grams: dict[tuple, dict[str, str]] = defaultdict(dict)
    for name, items in protected.items():
        exact[name] = {normalise(it.question) for it in items}
        for it in items:
            for gram in gram_fn(it.question):
                grams[gram].setdefault(name, it.question)
    return exact, grams


def overlaps(question: str, exact: dict[str, set[str]], grams: dict, gram_fn) -> dict[str, str]:
    """{set name: matching protected question (or "exact")} for every protected set the question overlaps."""
    hits = {name: "exact" for name, qs in exact.items() if normalise(question) in qs}
    for gram in gram_fn(question):
        for name, other in grams.get(gram, {}).items():
            hits.setdefault(name, other)
    return hits


def embedding_drop(cosine: float, same_answer: bool, drop: float, drop_same_answer: float) -> bool:
    return cosine >= drop or (same_answer and cosine >= drop_same_answer)


def embed(texts: list[str], model_name: str, revision: str, batch_size: int = 256):
    """L2-normalised mean-pooled embeddings (the model card's recipe), float32, on the GPU when there is one."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision, use_safetensors=True).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], padding=True, truncation=True, max_length=512,
                            return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            chunks.append(torch.nn.functional.normalize(pooled, dim=-1))
    return torch.cat(chunks), device


def nearest(queries, keys, chunk: int = 8192) -> tuple[list[float], list[int]]:
    import torch
    best, where = [], []
    for i in range(0, queries.size(0), chunk):
        sims = queries[i:i + chunk] @ keys.T
        values, index = sims.max(dim=1)
        best += values.tolist()
        where += index.tolist()
    return best, where


# --- I/O ----------------------------------------------------------------------------------------------------------
def iter_rows(path: Path):
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=COLUMNS, filters=[("problem_source", "=", SOURCE)])
    data = table.to_pydict()
    yield from zip(data["problem"], data["generated_solution"], data["expected_answer"])


def load_items(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as handle:
        return [Item(**json.loads(line)) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("pyarrow", "tokenizers", "torch", "transformers", "numpy"):
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = "absent"
    return out


def stats(values: list[int]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {"n": len(values), "mean": round(statistics.mean(values), 1), "median": statistics.median(values),
            "p90": ordered[int(0.9 * (len(ordered) - 1))], "max": ordered[-1], "total": sum(values)}


# --- the pipeline -------------------------------------------------------------------------------------------------
def prepare(input_dir: Path, curriculum_dir: Path, tokenizer_path: Path, out_dir: Path, min_votes: int = 16,
            max_question_tokens: int = 1024, max_response_tokens: int = 768, embed_model: str | None = EMBED_MODEL,
            embed_revision: str = EMBED_REVISION, embed_drop: float = 0.90, embed_drop_same_answer: float = 0.80,
            seed: int = 0, min_solution_chars: int = MIN_SOLUTION_CHARS,
            max_rounding_share: float = MAX_ROUNDING_SHARE, log=print) -> dict:
    from tokenizers import Tokenizer
    started = time.time()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    n_tokens = lambda texts: [len(e.ids) for e in tokenizer.encode_batch(texts, add_special_tokens=False)]  # noqa: E731

    files = sorted(input_dir.glob("train-*.parquet"))
    sums_path = input_dir / "SHA256SUMS"
    if sums_path.exists():  # the download script's checksums; re-verified here so the manifest certifies its inputs
        expected = dict(line.split()[::-1] for line in sums_path.read_text().splitlines() if line.strip())
        for path in files:
            if sha256_file(path) != expected.get(path.name):
                raise ValueError(f"SHA-256 mismatch for {path.name}")
        log(f"verified SHA-256 of {len(files)} input files")

    # 0. Group the augmented_gsm8k rows by question.
    groups: dict[str, dict] = {}
    rows = 0
    for path in files:
        for problem, solution, expected in iter_rows(path):
            rows += 1
            group = groups.setdefault(problem, {"answers": set(), "solutions": []})
            group["answers"].add(expected)
            group["solutions"].append(solution)
    log(f"{rows:,} {SOURCE} rows, {len(groups):,} questions")

    waterfall: Counter = Counter()
    audit: dict[str, list] = defaultdict(list)
    pools: dict[str, list] = defaultdict(list)
    dropped: list[dict] = []

    def drop(reason: str, example: dict) -> None:
        waterfall[reason] += 1
        dropped.append({"id": sha1(example["question"])[:16], "reason": reason,
                        **{k: v for k, v in example.items() if k != "solution"}})
        if len(audit[reason]) < AUDIT_EXAMPLES:
            audit[reason].append(example)
        if len(pools[reason]) < POOL:
            pools[reason].append(example)

    order = sorted(groups, key=sha1)   # a fixed, content-defined order (SHA-1 order is effectively random)
    vote_histogram = Counter(len(groups[q]["solutions"]) for q in order)

    # 1-2. One numeric answer, enough votes.
    survivors: list[str] = []
    gold: dict[str, Fraction] = {}
    for q in order:
        group = groups[q]
        votes = len(group["solutions"])
        values = {parse_number(a) for a in group["answers"]}
        example = {"question": q, "answers": sorted(group["answers"]), "votes": votes,
                   "solution": group["solutions"][0]}
        if None in values:
            drop("answer_not_one_number", example)
        elif len(values) > 1:
            drop("conflicting_answers", example)
        elif votes < min_votes:
            drop("low_votes", example)
        else:
            survivors.append(q)
            gold[q] = values.pop()

    # 3. Question length.
    question_tokens = dict(zip(survivors, n_tokens(survivors)))
    kept_q = []
    for q in survivors:
        if question_tokens[q] > max_question_tokens:
            drop("question_too_long", {"question": q, "tokens": question_tokens[q]})
        else:
            kept_q.append(q)
    survivors = kept_q
    log(f"after answer, vote and length filters: {len(survivors):,} questions")

    # 4. Exact or 10-gram overlap with test or RL questions (the curriculum's own rule), attributed per set.
    tests = {p.stem: load_items(p) for p in sorted(curriculum_dir.glob("*_test.jsonl"))}
    rl = {t: load_items(curriculum_dir / f"{t}.jsonl") for t in RL_TIERS if (curriculum_dir / f"{t}.jsonl").exists()}
    if not tests:
        raise ValueError(f"no *_test.jsonl files in {curriculum_dir}")
    protected = {**tests, **{f"rl_{t}": items for t, items in rl.items()}}
    items = [Item(q, answer_text(gold[q]), True, "openmathinstruct2_" + SOURCE, "sft") for q in survivors]
    cleaned, clean_counts = clean_training_items(items, [it for v in protected.values() for it in v])
    cleaned_set = {it.question for it in cleaned}
    exact_idx, gram_idx = build_index(protected, plain_ngrams)
    overlap_by_set: Counter = Counter()
    seen: set[str] = set()
    kept_q = []
    for q in survivors:
        key = normalise(q)
        duplicate = key in seen
        seen.add(key)
        if q in cleaned_set:
            kept_q.append(q)
            continue
        if duplicate:
            drop("duplicate_question", {"question": q})
            continue
        hits = overlaps(q, exact_idx, gram_idx, plain_ngrams)
        overlap_by_set.update(hits.keys())
        drop("overlap_exact_or_10gram", {"question": q, "matches": hits})
    if len(kept_q) != clean_counts["kept"]:
        raise AssertionError("per-set attribution disagrees with clean_training_items")
    survivors = kept_q

    # 5. Number-masked 10-grams against the test sets.
    _, mgrams = build_index(tests, masked_ngrams)
    masked_by_set: Counter = Counter()
    kept_q = []
    for q in survivors:
        hits = overlaps(q, {}, mgrams, masked_ngrams)   # exact matches were already removed in step 4
        if hits:
            masked_by_set.update(hits.keys())
            drop("overlap_masked_10gram", {"question": q, "matches": hits})
        else:
            kept_q.append(q)
    survivors = kept_q
    log(f"after n-gram decontamination: {len(survivors):,} questions")

    # 6. Embedding near-duplicates of test questions.
    embed_info = {"model": None}
    nearest_test: dict[str, tuple[float, str, str, bool]] = {}
    if embed_model:
        test_list = [(name, it) for name, its in tests.items() for it in its]
        vectors, device = embed([it.question for _, it in test_list] + survivors, embed_model, embed_revision)
        cos, where = nearest(vectors[len(test_list):], vectors[:len(test_list)])
        embed_by_set: Counter = Counter()
        kept_q = []
        for q, c, w in zip(survivors, cos, where):
            name, it = test_list[w]
            same = it.numeric and parse_number(it.answer) == gold[q]
            nearest_test[q] = (round(c, 4), name, it.question, same)
            if embedding_drop(c, same, embed_drop, embed_drop_same_answer):
                embed_by_set[name] += 1
                drop("embedding_near_duplicate", {"question": q, "test_set": name, "test_question": it.question,
                                                  "cosine": round(c, 4), "same_answer": same})
            else:
                kept_q.append(q)
        survivors = kept_q
        cos_kept = sorted(nearest_test[q][0] for q in survivors)
        embed_info = {"model": embed_model, "revision": embed_revision, "device": device, "drop": embed_drop,
                      "drop_same_answer": embed_drop_same_answer, "dropped_by_test_set": dict(embed_by_set),
                      "kept_nearest_cosine_quantiles": {p: cos_kept[int(p / 100 * (len(cos_kept) - 1))]
                                                        for p in (50, 90, 99, 100)} if cos_kept else {}}
        log(f"after embedding decontamination: {len(survivors):,} questions")

    # a-e. Solution checks; keep the shortest passing solution of each question.
    solution_reasons: Counter = Counter()
    examples_kept: list[dict] = []
    batch: list[str] = []

    def flush(batch_questions: list[str]) -> None:
        candidates = []   # (question, response)
        for q in batch_questions:
            answer = answer_text(gold[q])
            passing, rounding = [], 0
            for solution in groups[q]["solutions"]:
                think, reason = check_solution(solution, gold[q], min_solution_chars)
                solution_reasons[reason] += 1
                rounding += reason in ROUNDING_REASONS
                if think is None:
                    if len(pools["solution_" + reason]) < POOL:
                        pools["solution_" + reason].append({"question": q, "solution": solution})
                else:
                    passing.append(make_response(think, answer))
            votes = len(groups[q]["solutions"])
            if rounding >= max_rounding_share * votes:
                drop("rounding_question", {"question": q, "rounding_solutions": rounding, "votes": votes,
                                           "solution": groups[q]["solutions"][0]})
                continue
            if not passing:
                drop("no_passing_solution", {"question": q, "solution": groups[q]["solutions"][0]})
                continue
            candidates += [(q, r, len(passing)) for r in passing]
        lengths = n_tokens([r for _, r, _ in candidates])
        best: dict[str, tuple] = {}
        for (q, response, n_pass), length in zip(candidates, lengths):
            key = (length, sha1(response))
            if q not in best or key < best[q][0]:
                best[q] = (key, response, n_pass)
        for q in batch_questions:
            if q not in best:
                continue
            (length, _), response, n_pass = best[q]
            if length > max_response_tokens:
                drop("response_too_long", {"question": q, "tokens": length})
                continue
            examples_kept.append({"id": sha1(q)[:16], "question": q, "response": response,
                                  "answer": answer_text(gold[q]), "votes": len(groups[q]["solutions"]),
                                  "passing_solutions": n_pass, "question_tokens": question_tokens[q],
                                  "response_tokens": length, "source": f"nvidia/OpenMathInstruct-2:{SOURCE}"})

    for q in survivors:
        batch.append(q)
        if len(batch) == 2000:
            flush(batch)
            batch = []
    if batch:
        flush(batch)

    # Every kept example must score correct, with the format bonus, under our own reward function.
    for ex in examples_kept:
        score = score_response(ex["response"], parse_number(ex["answer"]), num_tokens=ex["response_tokens"])
        if not (score.correct and score.format_ok and format_ok(ex["response"])):
            raise AssertionError(f"kept example fails our reward check: {ex['id']}")

    # Split and write.
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "valid": []}
    for ex in examples_kept:
        splits["valid" if int(ex["id"][:8], 16) % VALID_MODULUS == 0 else "train"].append(ex)
    for name, exs in splits.items():
        with (out_dir / f"sft_{name}.jsonl").open("w", encoding="utf-8") as handle:
            for ex in exs:
                handle.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Seeded samples for manual review.
    rng = random.Random(seed)
    sample = lambda xs, k: rng.sample(xs, min(k, len(xs)))  # noqa: E731
    non_integer = [ex for ex in examples_kept if "." in ex["answer"] or "/" in ex["answer"]]
    top_kept = sorted(((nearest_test[ex["question"]], ex["question"]) for ex in examples_kept
                       if ex["question"] in nearest_test), reverse=True)[:10]
    spot = {
        "seed": seed,
        "kept": sample(examples_kept, 50),
        "kept_non_integer_answer": sample(non_integer, 10),
        "low_votes": sample(pools["low_votes"], 10),
        **{key: sample(pools[key], 10) for key in ("solution_equation_wrong", "solution_equation_rounded",
                                                    "solution_rounding_language", "solution_latex",
                                                    "overlap_exact_or_10gram", "overlap_masked_10gram",
                                                    "embedding_near_duplicate")},
        "embedding_closest_kept": [{"question": q, "cosine": c, "test_set": name, "test_question": tq,
                                    "same_answer": same} for (c, name, tq, same), q in top_kept],
    }
    (out_dir / "spot_check.json").write_text(json.dumps(spot, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "audit_examples.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "dropped_questions.jsonl").open("w", encoding="utf-8") as handle:
        for row in dropped:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    answers = Counter("integer" if ex["answer"].lstrip("-").isdigit() else "fraction" if "/" in ex["answer"]
                      else "decimal" for ex in examples_kept)
    manifest = {
        "source": {"dataset": "nvidia/OpenMathInstruct-2", "subset": SOURCE, "licence": "CC-BY-4.0",
                   "teacher": "Llama-3.1-405B-Instruct", "paper": "arXiv:2410.01560",
                   "revision_dir": input_dir.name,
                   "inputs": sums_path.read_text().splitlines() if sums_path.exists() else [p.name for p in files]},
        "parameters": {"min_votes": min_votes, "max_question_tokens": max_question_tokens,
                       "max_response_tokens": max_response_tokens, "min_solution_chars": min_solution_chars,
                       "max_rounding_share": max_rounding_share,
                       "ngram": NGRAM, "valid_modulus": VALID_MODULUS, "seed": seed},
        "protected_sets": {name: len(v) for name, v in protected.items()},
        "rows": rows, "questions": len(groups),
        "vote_histogram": {str(k): vote_histogram[k] for k in sorted(vote_histogram)},
        "question_drops": dict(waterfall),
        "overlap_exact_or_10gram_by_set": dict(overlap_by_set),
        "overlap_masked_10gram_by_set": dict(masked_by_set),
        "clean_training_items_counts": {k: v for k, v in clean_counts.items() if k != "contaminated_by_source"},
        "embedding": embed_info,
        "solution_checks": dict(solution_reasons),
        "kept": {"train": len(splits["train"]), "valid": len(splits["valid"]), "answers": dict(answers),
                 "question_tokens": stats([ex["question_tokens"] for ex in examples_kept]),
                 "response_tokens": stats([ex["response_tokens"] for ex in examples_kept]),
                 "votes": stats([ex["votes"] for ex in examples_kept])},
        "tokenizer": {"file": tokenizer_path.name, "sha256": sha256_file(tokenizer_path)},
        "seconds": round(time.time() - started, 1), "code_commit": git_head(CODE),
        "script_sha256": sha256_file(Path(__file__).resolve()), "versions": versions(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"kept {len(examples_kept):,} questions ({len(splits['train']):,} train, {len(splits['valid']):,} valid) "
        f"in {manifest['seconds']} s")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input-dir", type=Path, required=True, help="directory with the train-*.parquet files")
    parser.add_argument("--curriculum-dir", type=Path, required=True, help="data/curriculum (*_test.jsonl, tiers)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Llama 3.2 tokenizer.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-votes", type=int, default=16)
    parser.add_argument("--max-question-tokens", type=int, default=1024)
    parser.add_argument("--max-response-tokens", type=int, default=768)
    parser.add_argument("--embed-model", default=EMBED_MODEL, help='"none" skips the embedding check')
    parser.add_argument("--embed-revision", default=EMBED_REVISION)
    parser.add_argument("--embed-drop", type=float, default=0.90)
    parser.add_argument("--embed-drop-same-answer", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-solution-chars", type=int, default=MIN_SOLUTION_CHARS,
                        help="the dataset authors' SFT minimum, on the trimmed raw solution")
    parser.add_argument("--max-rounding-share", type=float, default=MAX_ROUNDING_SHARE,
                        help="drop a question when at least this share of its solutions were rejected for rounding")
    args = parser.parse_args()
    prepare(args.input_dir, args.curriculum_dir, args.tokenizer, args.out_dir, args.min_votes,
            args.max_question_tokens, args.max_response_tokens,
            None if args.embed_model == "none" else args.embed_model, args.embed_revision, args.embed_drop,
            args.embed_drop_same_answer, args.seed, args.min_solution_chars, args.max_rounding_share,
            log=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
