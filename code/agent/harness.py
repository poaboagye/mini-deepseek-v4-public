"""The agent loop: the model with or without a Python interpreter (the Part 05 plan, sections 3 and 4.2).

One trajectory:
1. Generate from the prompt. In a setup with an interpreter, generation stops at the string "```output", where
   the model would start writing its own output block.
2. If it stopped there: take the last ```python block of that model turn (ToRA's rule), run it in the sandbox, and
   append "\\n```output\\n{observation}\\n```\\n" after the model's text, with the text's trailing whitespace
   stripped, as Qwen2.5-Math's evaluation loop does. Then generate again.
3. The model may run code at most `max_runs` times. A further request ends the trajectory ("call_limit"), as ToRA
   and Qwen do after their limit (they append "Reach max function call limit." and generate nothing more), so no
   invented output can enter a setup with an interpreter.
4. The trajectory also ends at the model's end token ("eos") or at the run's cap of 3,584 tokens on prompt plus
   answer ("cap").
In the setup without an interpreter (max_runs 0) there is no stop string: the model writes its own output block, as
in training and in Qwen's chain-of-thought evaluation. So the setups differ only in whether the code runs.

Grading uses the model's own text only (`model_text`): inserted outputs are left out, so a printed "\\boxed{...}"
can never count as the model's answer, and the gold answer never enters the prompt or the sandbox.

Seeds: each call's seed comes from (base seed, problem id, sample index, call index). Call 0 gets the same seed in
every setup, so the setups start each sample from the same random stream (common random numbers). The texts would
stay identical up to the first output block, but bf16 arithmetic depends on the batch, so they often drift apart (in
Part 05, 42% of the MATH-500 samples of A0 and A3 matched up to that point).
"""
import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

STOP_CODE = "```output"
STOP_IDS = [151645, 151643]   # <|im_end|>, <|endoftext|>
SEQ_CAP = 3584                # the run's hard stop: prompt + answer


@dataclass(frozen=True)
class Arm:
    name: str
    max_runs: int             # code runs allowed; 0 means no interpreter


ARMS = {"A0": Arm("A0", 0), "A1": Arm("A1", 1), "A3": Arm("A3", 3)}


@dataclass
class Completion:
    text: str
    finish_reason: str | None   # "stop" (end token or stop string) or "length"
    stop_reason: object         # vLLM: the stop string matched, the end-token id, or None
    prompt_tokens: int
    completion_tokens: int


class InfraError(RuntimeError):
    """The model server failed after retries: an infrastructure fault, not the agent's behaviour."""


def extract_last_program(text: str) -> str:
    """The last ```python block in `text`, also when its closing fence is missing: ToRA's rule (microsoft/ToRA,
    src/utils/parser.py, extract_program with last_only=True; MIT licence)."""
    program, inside = "", False
    for line in text.split("\n"):
        if line.startswith("```python"):
            program, inside = "", True
        elif line.startswith("```"):
            inside = False
        elif inside:
            program += line + "\n"
    return program


def cumulative_program(history: list[tuple[str, str]], newest: str) -> str:
    """The fallback state rule (plan section 4.2: used only if more than 2% of the pilot's runs fail with a
    NameError). Qwen2.5-Math's rule, made safe: earlier blocks that ran cleanly come first with each print( line
    replaced by `pass` at the same indent (Qwen deletes those lines, which can leave an empty block); blocks that
    failed contribute only their import lines. `history` holds (code, status) of the earlier runs."""
    imports, parts = [], []
    for code, status in history:
        if status == "ok":
            lines = []
            for line in code.split("\n"):
                body = line.lstrip()
                lines.append(line[:len(line) - len(body)] + "pass" if body.startswith("print(") else line)
            parts.append("\n".join(lines))
        else:
            imports += [line for line in code.split("\n") if line.startswith(("import ", "from "))]
    return "\n".join(x for x in ["\n".join(imports), *parts, newest] if x.strip())


def call_seed(base: int, problem_id: str, sample: int, call: int) -> int:
    digest = hashlib.sha256(f"{base}:{problem_id}:{sample}:{call}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def run_trajectory(prompt: str, *, complete: Callable, count_tokens: Callable[[str], int], execute: Callable,
                   arm: Arm, params: dict, seed_for: Callable[[int], int | None], seq_cap: int = SEQ_CAP,
                   state: str = "newest") -> dict:
    """One trajectory (see the module docstring).

    complete(prompt_text, max_tokens, params, stop) -> Completion; count_tokens(text) -> tokens of a full prompt
    string; execute(code) -> sandbox.Execution; seed_for(call) -> the call's seed, or None (greedy).
    """
    if state not in ("newest", "cumulative"):
        raise ValueError(f"state must be newest or cumulative, got {state!r}")
    started = time.monotonic()
    text = ""                       # the assistant text so far: model turns and inserted outputs
    model_parts: list[str] = []
    segments: list[dict] = []
    history: list[tuple[str, str]] = []
    stop = [STOP_CODE] if arm.max_runs > 0 else []
    runs = calls = generated = processed = 0
    finish = None
    while True:
        room = seq_cap - count_tokens(prompt + text)
        if room <= 0:
            finish = "cap"
            break
        call_params = dict(params)
        seed = seed_for(calls)
        if seed is not None:
            call_params["seed"] = seed
        t0 = time.monotonic()
        c = complete(prompt + text, room, call_params, stop)
        processed += c.prompt_tokens
        generated += c.completion_tokens
        tool_call = c.finish_reason == "stop" and c.stop_reason == STOP_CODE
        piece = c.text.rstrip() if tool_call else c.text
        segments.append({"kind": "model", "call": calls, "seed": seed, "max_tokens": room, "text": piece,
                         "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                         "finish_reason": c.finish_reason,
                         "stop_reason": c.stop_reason if isinstance(c.stop_reason, (str, int, type(None)))
                         else str(c.stop_reason),
                         "seconds": round(time.monotonic() - t0, 3)})
        text += piece
        model_parts.append(piece)
        calls += 1
        if not tool_call:
            finish = {"stop": "eos", "length": "cap"}.get(c.finish_reason, str(c.finish_reason))
            break
        if runs >= arm.max_runs:
            finish = "call_limit"
            break
        newest = extract_last_program(piece)
        code = newest if state == "newest" else cumulative_program(history, newest)
        result = execute(code)
        runs += 1
        history.append((newest, result.status))
        text += f"\n```output\n{result.observation}\n```\n"
        segments.append({"kind": "tool", "run": runs, "code": code, "empty": not newest.strip(), **result.to_dict()})
    tools = [s for s in segments if s["kind"] == "tool"]
    return {"arm": arm.name, "max_runs": arm.max_runs, "state": state, "finish": finish, "runs": runs,
            "calls": calls, "generated_tokens": generated, "prompt_tokens_processed": processed,
            "errors": sum(s["status"] == "error" for s in tools), "timeouts": sum(s["status"] == "timeout" for s in tools),
            "crashes": sum(s["status"] == "crash" for s in tools),
            "name_errors": sum(s.get("error_type") == "NameError" for s in tools),
            "empty_calls": sum(bool(s["empty"]) for s in tools),
            "sandbox_seconds": round(sum(s["seconds"] for s in tools), 3),
            "sandbox_cpu_seconds": round(sum(s.get("cpu_seconds") or 0.0 for s in tools), 3),
            "seconds": round(time.monotonic() - started, 3),
            "model_text": "".join(model_parts), "full_text": text, "segments": segments}


def http_completer(server_url: str, model: str, *, timeout: float = 1800.0, retries: int = 3,
                   backoff: float = 2.0) -> Callable:
    """complete() for an OpenAI-compatible completions server (vLLM), with the run's stop ids and special tokens
    skipped. Connection errors and 5xx answers are retried; anything else is raised at once as InfraError."""
    def complete(prompt: str, max_tokens: int, params: dict, stop: list[str]) -> Completion:
        body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "stop_token_ids": STOP_IDS,
                "skip_special_tokens": True, **params}
        if stop:
            body["stop"] = list(stop)
        last = None
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(server_url + "/v1/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read())
                choice, usage = data["choices"][0], data.get("usage") or {}
                return Completion(choice["text"], choice.get("finish_reason"), choice.get("stop_reason"),
                                  int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
            except urllib.error.HTTPError as exc:
                last = exc
                exc.close()
                if exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError) as exc:
                last = exc
            if attempt < retries:
                time.sleep(backoff * 2 ** attempt)
        raise InfraError(f"{type(last).__name__}: {last}")
    return complete
