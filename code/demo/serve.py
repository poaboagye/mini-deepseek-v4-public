"""The public front door of the control-run demo (Qwen2.5-Math-1.5B after 100 GSPO updates). The model itself runs in
vLLM (`vllm serve`, see run_demo.sh), which batches many answers on the GPU at once; this small server sits in front
of it, on 127.0.0.1 only, and does what a public page needs:
- the demo page at /, and /api/health and /api/solve for it (the page streams the answer as server-sent events);
- the run's prompt (PocketRL's Qwen-Math prompt) and stop tokens, greedy decoding, a bare expression such as "1 + 1"
  sent as "What is $1 + 1$?" and a bare equation such as "10x^3 = 10" as "Solve $10x^3 = 10$." (the model was trained
  on problems written as sentences);
- an answer that gets stuck repeating itself is stopped (see loop_start), instead of running to the token cap;
- limits: questions up to 2,000 characters, answers up to 2,048 tokens, at most 32 answers at once and 64 waiting,
  one question at a time per visitor and at most 10 a minute; a visitor who leaves cancels their answer;
- no questions stored and no access log.

Endpoints:
  GET  /             the demo page (web/index.html)
  GET  /api/health   {"status": "ok" | "model-down", "active": n, "waiting": n}
  POST /api/solve    {"question": "..."}: a text/event-stream of {"asked": "..."} (only when the question was
                     rewritten), {"started": true, "queued_s": s} when an answer slot frees up (s = the wait in this
                     front door's queue), {"delta": "..."} events, then {"done": true, "tokens": n, "seconds": s,
                     "answer": last \\boxed{} or null}, or {"error": "..."}; an answer stopped for repeating
                     itself ends with {"error": "...", "text": the answer up to the repetition, plus one copy}

Usage: python serve.py [--backend http://127.0.0.1:8000] [--served-name control] [--tokenizer DIR_OR_REPO]
                       [--port 8188] [--allow-origin URL ...]
Needs fastapi, uvicorn, httpx and transformers (all installed with vLLM).
"""
# No `from __future__ import annotations` here: FastAPI must see the real Request type in solve()'s signature.
import argparse
import asyncio
import json
import re
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.agent_core import prompt_for  # noqa: E402  (the run's prompt, byte for byte)
from rl.rewards import extract_boxed  # noqa: E402  (the last \boxed{...}, nested braces handled)

DEFAULT_MODEL = "paboagye/mini-deepseek-v4-control-qwen2.5-math-1.5b"
SEQ_CAP = 3584            # the run's hard stop: prompt + answer
MAX_ANSWER_TOKENS = 2048  # the demo's cap: long enough for real solutions, short enough that one cannot hog the GPU
MAX_QUESTION_CHARS = 2000
MAX_ACTIVE, MAX_WAITING = 32, 64
PER_VISITOR_PER_MINUTE = 10
STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>
WEB = Path(__file__).resolve().parent / "web"
MATH_WORDS = re.compile(r"\\?(sqrt|sin|cos|tan|log|ln|exp|pi|frac|dfrac|tfrac|cdot|times|div|binom|left|right)", re.I)
RELATION = re.compile(r"[=<>≤≥]|\\[lg]eq?\b")   # =, <, >, ≤, ≥, \le, \leq, \ge, \geq
# A word: three or more letters in a row, or a common two-letter word. Two letters such as "xy" or "ab" are
# usually a product of variables.
WORD = re.compile(r"[A-Za-z]{3,}|\b(?:am|an|as|at|be|by|do|go|he|if|in|is|it|me|my|no|of|on|or|so|to|up|us|we)\b", re.I)
# A short request in front of a bare expression: "solve 10 + 1", "what's 7*8", "simplify x^2 + 2x + 1".
LEAD = re.compile(r"(?:please\s+)?(what\s+is|what's|whats|how\s+much\s+is|solve|calculate|compute|evaluate|simplify|"
                  r"find)\b[\s:,]*", re.I)
LOOP_MIN_SPAN, LOOP_MAX_PERIOD, LOOP_MIN_REPEATS, LOOP_CHECK_EVERY = 240, 1500, 4, 64


def as_question(question: str) -> str:
    """A bare expression or equation as a question, in the form the model was trained on: a sentence, with the math
    in LaTeX between dollar signs.
    - Numbers only ("1 + 1", "solve 10 + 1", "what's 7*8") become "What is $1 + 1$?". Given the bare expression it
      sometimes invented a different problem (1 + 1 gave 5050, 2 + 2 gave 6); asked "What is ...?" it got all 8 of a
      small test set right (2026-12-10). "solve 10 + 1" gave 100, "calculate 10 + 1" 20 and "what is 10 + 1" 15;
      "What is $10 + 1$?" gave 11 (2026-12-11).
    - An equation or inequality with no words ("10x^3 = 10", "ab = 12") becomes "Solve $10x^3 = 10$.". Given the bare
      equation, greedy decoding copied it and then repeated one token up to the cap; asked "Solve ..." it answered
      x = 1, and four other phrasings with a verb did too (2026-12-11). "ab = 12" and "10xy^3 = 10" looped the same way.
    - After "simplify", an expression becomes "Simplify $...$.".
    A short request in front of the math ("solve", "calculate", "what is", ...; see LEAD) is replaced; anything else
    with a word in it (see WORD; sqrt, frac, \\le and other math names do not count) is left alone."""
    text, verb = question.strip(), ""
    lead = LEAD.match(text)
    if lead:
        verb, text = lead.group(1).lower(), text[lead.end():]
    core = text.strip().rstrip("?=. ").strip().strip("$").strip().rstrip("?=. ").strip()  # "1+1=", "2 + 2 = ?"
    if not core or len(core) > 200 or "?" in core or "$" in core or not re.search(r"\d", core):
        return question
    letters = MATH_WORDS.sub("", core)
    if WORD.search(re.sub(r"\\[A-Za-z]+", "", letters)):   # (LaTeX commands such as \le or \alpha are not words)
        return question
    if verb == "simplify":
        return f"Simplify ${core}$."
    if not re.search(r"[A-Za-z]", letters):
        return f"What is ${core}$?"
    if RELATION.search(core):
        return f"Solve ${core}$."
    return question


def loop_start(text: str) -> tuple[int, int]:
    """Where a repetition loop at the end of `text` starts, and its period in characters; (-1, 0) if there is none.
    A loop is one chunk of 1 to 1,500 characters repeated back to back over at least the last max(240, 4 x its length)
    characters. Run every 64 new characters over the served model's 500 greedy MATH-500 answers (2026-12-11), it
    flags 7, all graded wrong, and no correct answer. Over the 500 of the rejected INT8-cache setup it flags 34, one of
    them correct: a 474-character block repeated 6.8 times before that model broke out. The ceiling was 400 until
    "how is 10 + 1 = 56" repeated a 555-character paragraph to the token cap."""
    n = len(text)
    for p in range(1, min(LOOP_MAX_PERIOD, n // LOOP_MIN_REPEATS) + 1):
        if text[n - 1] != text[n - 1 - p]:
            continue
        span = max(LOOP_MIN_SPAN, LOOP_MIN_REPEATS * p)
        if span > n:
            continue
        tail = text[n - span:]
        if tail[p:] == tail[:-p]:
            start = n - span
            while start > 0 and text[start - 1] == text[start - 1 + p]:
                start -= 1
            return start, p
    return -1, 0


def visitor(request) -> str:
    """Who is asking. Behind a tunnel every connection comes from this machine, so the tunnel's X-Forwarded-For says
    who the visitor is; only its last entry is trusted (the one the tunnel itself added: earlier entries are whatever
    the visitor sent). A connection from anywhere else is its own address, and its header is ignored."""
    direct = request.client.host if request.client else "?"
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded and direct in ("127.0.0.1", "::1"):
        return forwarded.split(",")[-1].strip() or direct
    return direct


def build_app(backend: str, served_name: str, tokenizer_name: str, allow_origins: list[str]):
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)   # only to count prompt tokens
    client = httpx.AsyncClient(base_url=backend, timeout=httpx.Timeout(10.0, read=300.0))
    slots = asyncio.Semaphore(MAX_ACTIVE)
    state = {"active": 0, "waiting": 0}
    busy_visitors: set[str] = set()
    recent: dict[str, deque] = defaultdict(deque)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    if allow_origins:
        app.add_middleware(CORSMiddleware, allow_origins=allow_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"], max_age=600)

    @app.get("/")
    def page():
        return FileResponse(WEB / "index.html")

    @app.get("/api/health")
    async def health():
        try:
            ok = (await client.get("/health", timeout=3.0)).status_code == 200
        except httpx.HTTPError:
            ok = False
        return {"status": "ok" if ok else "model-down", "active": state["active"], "waiting": state["waiting"]}

    @app.post("/api/solve")
    async def solve(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "send JSON"}, status_code=400)
        question = str(body.get("question", "")).strip()
        if not question or len(question) > MAX_QUESTION_CHARS:
            return JSONResponse({"error": f"ask a question of 1 to {MAX_QUESTION_CHARS:,} characters"}, status_code=400)
        who, now = visitor(request), time.time()
        # If visitors cannot be told apart (a tunnel without X-Forwarded-For makes everyone 127.0.0.1), the
        # per-visitor rules would turn into one question at a time for everybody; the global limits still apply.
        known = who not in ("127.0.0.1", "::1", "?")
        times = recent[who]
        while times and now - times[0] > 60:
            times.popleft()
        if known and who in busy_visitors:
            return JSONResponse({"error": "your last question is still being answered"}, status_code=429)
        if known and len(times) >= PER_VISITOR_PER_MINUTE:
            return JSONResponse({"error": "that is a lot of questions in a minute; please wait a little"},
                                status_code=429)
        if state["waiting"] >= MAX_WAITING:
            return JSONResponse({"error": "busy: too many people are waiting; try again in a minute"}, status_code=429)
        if known:
            times.append(now)
            busy_visitors.add(who)

        asked = as_question(question)
        prompt = prompt_for(asked, "qwen-math")
        max_tokens = min(MAX_ANSWER_TOKENS, SEQ_CAP - len(tokenizer(prompt).input_ids))
        upstream = {"model": served_name, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                    "stop_token_ids": STOP_IDS, "skip_special_tokens": True, "stream": True,
                    "stream_options": {"include_usage": True}}

        async def events():
            # Every counter is restored in a finally block, so a visitor who leaves at any point (waiting or
            # mid-answer) frees their place; leaving the upstream stream also makes vLLM abort the request.
            started, text, tokens, checked, looped = time.time(), "", 0, 0, None
            try:
                if asked != question:
                    yield f"data: {json.dumps({'asked': asked})}\n\n"
                state["waiting"] += 1
                try:
                    while True:
                        try:
                            await asyncio.wait_for(slots.acquire(), timeout=10)
                            break
                        except asyncio.TimeoutError:
                            yield ": waiting\n\n"   # keeps the connection open through tunnels while queued
                finally:
                    state["waiting"] -= 1
                state["active"] += 1
                try:   # the slot is released in the finally below, also if the visitor leaves at any yield
                    yield f"data: {json.dumps({'started': True, 'queued_s': round(time.time() - started, 3)})}\n\n"
                    async with client.stream("POST", "/v1/completions", json=upstream) as r:
                        if r.status_code != 200:
                            yield f"data: {json.dumps({'error': 'the model could not answer just now'})}\n\n"
                            return
                        async for line in r.aiter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            chunk = json.loads(line[6:])
                            if chunk.get("usage"):
                                tokens = chunk["usage"].get("completion_tokens", tokens)
                            for choice in chunk.get("choices", []):
                                if choice.get("text"):
                                    text += choice["text"]
                                    yield f"data: {json.dumps({'delta': choice['text']})}\n\n"
                            if len(text) - checked >= LOOP_CHECK_EVERY:
                                checked = len(text)
                                start, period = loop_start(text)
                                if start >= 0:   # leaving the stream makes vLLM abort the request
                                    looped = text[:start + period]
                                    break
                finally:
                    state["active"] -= 1
                    slots.release()
                if looped is not None:
                    print(f"stopped a repetition loop (period {period} characters) after {len(text):,} characters",
                          file=sys.stderr, flush=True)
                    stop = {"error": "the model got stuck repeating itself, so the answer was stopped. Rewording "
                                     "the question often helps", "text": looped}
                    yield f"data: {json.dumps(stop)}\n\n"
                    return
                done = {"done": True, "tokens": tokens, "seconds": round(time.time() - started, 1),
                        "answer": extract_boxed(text)}
                yield f"data: {json.dumps(done)}\n\n"
            except httpx.HTTPError:
                yield f"data: {json.dumps({'error': 'the model is offline right now'})}\n\n"
            finally:
                busy_visitors.discard(who)
                if len(recent) > 10_000:   # forget visitors with no question in the last minute
                    for key in [k for k, v in recent.items() if not v or time.time() - v[-1] > 60]:
                        del recent[key]

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--served-name", default="control")
    parser.add_argument("--tokenizer", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--allow-origin", action="append", default=[])
    args = parser.parse_args(argv)
    import uvicorn

    app = build_app(args.backend, args.served_name, args.tokenizer, args.allow_origin)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
