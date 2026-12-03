"""Rule-based rewards for the arithmetic curriculum and the GSM8K / MATH evals.

One answer format everywhere (SFT, RL and eval): the response is
    <think> ... </think>
    <answer> final answer </answer>
with exactly one <answer> block. Do not prefill "<think>" in the prompt, or the format check fails.

Fixes for the bugs listed in REVISED-CLAUDE-CODE-INSTRUCTIONS.md, STEP 3, Group 1:
- GSM8K gold answers are taken from after the "####" delimiter, not the whole worked solution.
- \\boxed{...} is extracted with balanced braces, so \\boxed{\\frac{1}{2}} works.
- The overlong penalty counts tokens (the caller passes the token count), applies to every response
  whether correct or not, and is additive (DAPO-style soft penalty, as in the SmolLM3 playbook).
- Groups where every answer is wrong (or every answer is right) are skipped by correctness, not by
  reward variance, so the format bonus alone can never produce a training signal (see gspo.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

_ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_FORMAT = re.compile(r"^\s*<think>.*?</think>\s*<answer>(.*?)</answer>\s*$", re.DOTALL)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def extract_answer(response: str) -> str | None:
    """Text inside the single <answer>...</answer> block; None if there are zero or several blocks."""
    blocks = _ANSWER_BLOCK.findall(response)
    if len(blocks) != 1:
        return None
    return blocks[0].strip()


def format_ok(response: str) -> bool:
    """True when the response is exactly <think>...</think> followed by one <answer>...</answer>."""
    match = _FORMAT.match(response)
    return match is not None and len(_ANSWER_BLOCK.findall(response)) == 1


def parse_number(text: str | None) -> Fraction | None:
    """Exact value of a numeric answer such as '52', '$1,234', '52.0', '-3', '1/2' or '52 dollars'.

    Returns None when the text holds no number or more than one (so hedges like '52 or 53' score 0).
    """
    if text is None:
        return None
    cleaned = text.replace("$", "").replace("\\$", "").strip()
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)  # thousands separators
    cleaned = cleaned.rstrip(".").strip()
    try:
        return Fraction(cleaned)
    except (ValueError, ZeroDivisionError):
        pass
    numbers = _NUMBER.findall(cleaned)
    if len(numbers) != 1:
        return None
    try:
        return Fraction(numbers[0])
    except (ValueError, ZeroDivisionError):
        return None


def gsm8k_gold(answer_field: str) -> Fraction:
    """GSM8K stores the worked solution followed by '#### <number>'; return that number."""
    if "####" not in answer_field:
        raise ValueError("GSM8K answer field has no '####' delimiter")
    value = parse_number(answer_field.split("####")[-1])
    if value is None:
        raise ValueError(f"cannot parse GSM8K gold answer: {answer_field.split('####')[-1]!r}")
    return value


def extract_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} in text, with nested braces handled; None if absent or unbalanced."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None


def overlong_penalty(num_tokens: int, max_tokens: int, cache_tokens: int) -> float:
    """DAPO soft overlong penalty: 0 up to max-cache, linear down to -1 at max, -1 beyond max."""
    if cache_tokens <= 0 or cache_tokens > max_tokens:
        raise ValueError("need 0 < cache_tokens <= max_tokens")
    soft_start = max_tokens - cache_tokens
    if num_tokens <= soft_start:
        return 0.0
    if num_tokens <= max_tokens:
        return (soft_start - num_tokens) / cache_tokens
    return -1.0


@dataclass(frozen=True)
class RewardConfig:
    format_bonus: float = 0.1
    # Plan (STEP 3, Group 1, as corrected): count tokens, penalise all answers, and set this window
    # together with the max generation length. Arithmetic curriculum start: max length 1,024 tokens,
    # soft penalty from 768. Use 3,000 / 500 (SmolLM3's 2.5-3K window) only for long generations.
    max_tokens: int = 1024
    cache_tokens: int = 256


@dataclass(frozen=True)
class Score:
    correct: bool
    format_ok: bool
    length_penalty: float
    reward: float


def latex_answers_match(predicted: str | None, gold_latex: str) -> bool:
    """Equivalence check for MATH answers (LaTeX). Uses HF math-verify when installed, else exact match
    after removing spaces, '$' and '\\!'."""
    if predicted is None:
        return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse(f"${gold_latex}$"), parse(f"${predicted}$")))
    except ImportError:
        squash = lambda s: re.sub(r"\s+|\$|\\!", "", s)
        return squash(predicted) == squash(gold_latex)


def extract_last_number(response: str) -> str | None:
    """Lenient extraction for models not trained on our <answer> format (e.g. MiniMind in the Day 1 sandbox):
    the last number after the final </think> if present, else the last number in the response."""
    tail = response.rsplit("</think>", 1)[-1]
    numbers = _NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", tail))
    return numbers[-1] if numbers else None


def score_response(response: str, gold: Fraction | str, num_tokens: int, config: RewardConfig = RewardConfig(),
                   answer_mode: str = "tags") -> Score:
    """Reward = 1[correct] + format_bonus * 1[format ok] + overlong penalty.

    gold is a Fraction for numeric answers or a LaTeX string for MATH answers.
    answer_mode "tags" (our model: exactly one <answer> block) or "last_number" (sandbox models; no format bonus).
    """
    if answer_mode not in ("tags", "last_number"):
        raise ValueError("answer_mode must be 'tags' or 'last_number'")
    answer = extract_answer(response) if answer_mode == "tags" else extract_last_number(response)
    if isinstance(gold, Fraction):
        predicted = parse_number(answer)
        correct = predicted is not None and predicted == gold
    else:
        correct = latex_answers_match(answer, gold)
    well_formed = format_ok(response) if answer_mode == "tags" else False
    penalty = overlong_penalty(num_tokens, config.max_tokens, config.cache_tokens)
    reward = float(correct) + (config.format_bonus if well_formed else 0.0) + penalty
    return Score(correct=correct, format_ok=well_formed, length_penalty=penalty, reward=reward)


# The control run's first GSPO run (2026-12-01) stopped for good after update 16: the trainer's main thread spent 100%
# of a core inside the grader for 15 minutes with the GPU idle. Megatron runs the agent, and so the grader, on the
# thread that drives generation. The grader's sympy path has no timeout, and its own alarms (SIGALRM) cannot guard
# the whole call (the inner ones cancel any outer alarm at their exit). So the call runs under a CPU-time limit on
# the other timer (ITIMER_PROF, SIGPROF). It repeats every 0.5 s past the limit, because the grader's bare `except:`
# clauses would swallow a single interrupt.
GRADE_CPU_SECONDS = 10.0
BOXED_GRADE_TIMEOUTS = 0  # answers whose grading hit the limit, this process


class _GradeCpuLimit(BaseException):
    """Raised by the CPU-time guard around the boxed grader (a BaseException: `except Exception` does not catch it)."""


def _on_cpu_limit(signum, frame):
    raise _GradeCpuLimit()


def _grade_with_cpu_limit(grade, response, gold, cpu_seconds: float) -> tuple[dict, float, bool]:
    """grade(response, gold, fast=False) under a CPU-time limit: (info, value, timed_out); 0.0 on the limit. Signals
    reach the main thread only (where Megatron runs the agent); elsewhere the call runs unguarded."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        info, value = grade(response, gold, fast=False)
        return info, value, False
    previous = signal.signal(signal.SIGPROF, _on_cpu_limit)
    signal.setitimer(signal.ITIMER_PROF, cpu_seconds, 0.5)
    try:
        info, value = grade(response, gold, fast=False)
        return info, value, False
    except _GradeCpuLimit:
        return {"formatted": extract_boxed(response) is not None}, 0.0, True
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)


def score_boxed(response: str, gold: str | list[str], num_tokens: int, finished: bool, max_new_tokens: int = 3000,
                zero_on_truncation: bool = True, cpu_seconds: float = GRADE_CPU_SECONDS) -> Score:
    """PocketRL's reward, for the control run (Ideas Backlog row 33): 1.0 when the last \\boxed{} answer matches the
    gold answer under the Dr. GRPO grader in PocketRL's mode (rl.boxed_grader.boxed_reward_fn with fast=False, as
    PocketRL's rewards.boxed_math calls it), else 0.0. No format bonus and no length penalty: PocketRL has neither.

    response: for an answer longer than max_new_tokens, the caller passes the text of its first max_new_tokens tokens
        (PocketRL's generation stops there; Megatron's does not, as it ignores a per-answer limit).
    finished: the answer ended (its end token) within max_new_tokens tokens. With zero_on_truncation (PocketRL's
        training setting, trainer.py), an unfinished answer gets 0 whatever it says, and is not graded at all: the same
        reward, and the grader is kept away from the degenerate loops most unfinished answers are. PocketRL's evaluation
        does not zero them (evaluation.py), so the held-out agent passes zero_on_truncation=False.
    gold: the answer text, or a list of acceptable answers (any one counts).
    cpu_seconds: the grading's CPU-time limit (see above); an answer that reaches it scores 0 and is counted in
        BOXED_GRADE_TIMEOUTS.
    """
    global BOXED_GRADE_TIMEOUTS
    if zero_on_truncation and not finished:
        return Score(correct=False, format_ok=extract_boxed(response) is not None, length_penalty=0.0, reward=0.0)
    from rl.boxed_grader import boxed_reward_fn  # here, not at the top: only the control run needs its packages

    info, value, timed_out = _grade_with_cpu_limit(boxed_reward_fn, response, gold, cpu_seconds)
    if timed_out:
        BOXED_GRADE_TIMEOUTS += 1
        print(f"[boxed grader] CPU limit of {cpu_seconds:g} s reached ({BOXED_GRADE_TIMEOUTS} so far): scored 0; "
              f"answer starts {response[:80]!r}", flush=True)
    correct = value == 1.0
    return Score(correct=correct, format_ok=bool(info.get("formatted")), length_penalty=0.0,
                 reward=1.0 if correct else 0.0)
