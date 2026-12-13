# The control-run model as a public demo

A page where anyone can ask the control-run model a math problem, served from one consumer GPU. The model is
Qwen2.5-Math-1.5B after 400 GSPO updates ([on Hugging Face](https://huggingface.co/paboagye/mini-deepseek-v4-control-qwen2.5-math-1.5b),
[Part 14](https://poaboagye.github.io/blog/14-control-run/) of the series). The live copy is
[poaboagye.github.io/demo](https://poaboagye.github.io/demo/), online while my laptop is on.

| File | What it does |
|---|---|
| `run_demo.sh` | starts vLLM with the settings below, then the front door |
| `serve.py` | the front door on 127.0.0.1:8188: the page, `/api/health` and `/api/solve` (streamed); the run's prompt, greedy decoding, the limits, the bare-equation rewrite and the loop guard |
| `web/index.html` | the page: Markdown and KaTeX, cleaned with DOMPurify |
| `load_test.py` | many visitors at once through the front door |
| `serving_metrics.py` | the serving metrics at several loads: time to first token, queue wait, per-user speed, success rate, throughput, GPU and KV-cache use, and how many concurrent users meet a target |
| `../scripts/eval_served.py` | MATH-500 (or any test file in the run's format) through the served model |
| `../scripts/served_logprob_parity.py` | the C7 log-probability check, against the served model |
| `../tests/test_demo_serve.py` | unit tests for the rewrite, the loop guard and the visitor rule |
| `demobench.py` | DemoBench: 700 inputs the demo handled badly (bare arithmetic, bare equations, short requests, MATH-500 in plain text, problems that invite code), with exact answers, from a fixed seed |
| `eval_demobench.py` | DemoBench through the served model, asked as the demo asks: accuracy, loops, cap hits and invented code output, by category |
| `../tests/test_demobench.py` | unit tests for DemoBench: determinism, exact answers, the plain-text conversion and the summary |
| `../tests/test_serving_metrics.py` | unit tests for the metric helpers: percentiles, vLLM's metrics and the engine view |

## Run it

One NVIDIA GPU with 6 GB or more. Tested with vLLM 0.35.0 (PyTorch 2.14, CUDA 13.0).

```bash
pip install vllm==0.35.0
pip install "math-verify[antlr4-13-2]==0.9.0" "pylatexenc==3.0b2"   # the run's grader, for eval_served.py
bash demo/run_demo.sh        # the first run downloads the model (about 3.1 GB)
# then open http://127.0.0.1:8188/
```

## What the front door does

- **The run's prompt and greedy decoding.** Each question is sent with the training prompt (PocketRL's Qwen-Math
  prompt) and the run's stop tokens, at temperature 0, up to 2,048 answer tokens.
- **Bare inputs as questions.** The model was trained on problems written as sentences. "1 + 1" is sent as
  "What is $1 + 1$?", and an equation with no words, such as "10x^3 = 10", as "Solve $10x^3 = 10$.". Typed bare,
  that equation made the model copy it and then repeat one token until the cap.
- **A loop guard.** An answer that ends in one chunk of up to 1,500 characters repeated back to back (over at least
  240 characters, and at least 4 copies) is stopped, and vLLM drops the request. Over the served model's 500 greedy
  MATH-500 answers it flags 7, all wrong, and no correct one. vLLM's own `repetition_detection` was measured too and not used: it counts
  repeats of tokens, and since Qwen writes each digit as its own token, numbers such as 10000 trip it (33 correct
  answers flagged at `min_count` 4).
- **Limits.** Questions up to 2,000 characters; 32 answers at once and 64 waiting; one question at a time per
  visitor and 10 a minute. A visitor who leaves cancels their answer. No questions are stored and there is no access
  log.
- **Usage totals (optional).** With `--usage-file FILE`, the front door keeps daily totals of public use: visitors,
  people who asked, and questions with what became of them (answered, stopped for looping, turned away, invalid,
  failed). It writes no addresses and no questions. Within a day a visitor is recognized by a keyed hash whose key is
  random, changes every day and is never saved. Only requests from the public page count (their `Origin` is an
  `--allow-origin`), so tests and load runs are left out. `python serve.py --show-usage FILE` prints the table.

## The vLLM settings, measured on a 6 GB laptop GPU (RTX 3060)

- bf16 weights, `--max-model-len 3584` (the run's limit), continuous batching with up to 64 answers at once.
- `--kv-cache-memory-bytes 1500000000` gives 52,288 tokens of KV cache next to the weights. With 32 visitors asking at
  the same moment, the last one saw the first word after 0.40 s, the slowest answer took 31.6 s, and the GPU wrote
  569 tokens/s (946 tokens/s with 64). With batching off, the same 32 took 219 s.
- Measured and not used: n-gram speculative decoding (11 to 21% of its guesses accepted; the median answer got
  slower), an FP8 KV cache (needs FlashInfer and nvcc), and an INT8 KV cache (it failed the log-probability check, and
  greedy MATH-500 fell from 66.8% to 44.8%).

At launch the demo served update 100, which passes the C7 log-probability check (mean 0.0057 nats per token) and
matches the run's own evaluation on MATH-500 (avg@8 53.55% against 53.95%, a difference within the noise). Since
13 December 2026 it serves update 400, which passes the same check (0.0045 nats per token) and scores 69.2% on greedy
MATH-500 through the server, against 68.4% in the run's own evaluation (McNemar p 0.60). On DemoBench, asked as
typed, update 400 answers 77.7% against update 100's 68.7%, and its loops fell from 4.4% to 0.7%.

## Sharing it

The front door listens on 127.0.0.1 only. To share it, put an HTTPS tunnel in front of port 8188. Behind a tunnel
every connection comes from 127.0.0.1, so the front door takes the visitor's address from the last
`X-Forwarded-For` entry, the one the tunnel adds, and from nowhere else. If the page is served from another site,
pass that site's origin with `--allow-origin`.
