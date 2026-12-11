"""Serving metrics for the demo: N visitors ask at the same moment through the front door (serve.py), for a list of N,
while the GPU and vLLM are sampled. Measures, per load level:

- TTFT, time to first token: from sending a question to receiving the first output token (client side);
- front-door queue wait: from sending to the front door's "started" event, when an answer slot frees up;
- per-user output speed (TPS): (tokens - 1) / (last token time - first token time), one value per answer;
- total response time: from sending to the last event of the answer;
- request outcomes and the success rate: completed, cut at the token cap, stopped by the loop guard, refused (HTTP
  429), invalid (400), other errors;
- throughput: output tokens per second and completed requests per second over the level's wall time;
- GPU utilization: NVML's "utilization.gpu" from nvidia-smi, the share of time at least one kernel was running;
- KV-cache utilization, running and waiting requests: vLLM's gauges, sampled during the level;
- vLLM's own view: preemptions, finish reasons, and the mean engine-side TTFT, queue time and inter-token latency
  from its histograms (differences before and after the level).

"Concurrent users per GPU" is reported against a target: the largest level at which every request succeeded, the p95
TTFT was at most --ttft-slo seconds and the median per-user speed at least --tps-slo tokens/s.

Each simulated visitor gets its own X-Forwarded-For address, which serve.py trusts only from this machine, so the
per-visitor limits treat them as different people. Questions are the first N of a test file in the run's format.

Usage: python serving_metrics.py FRONT_DOOR_URL VLLM_URL TEST_FILE LEVELS OUT [--ttft-slo 2] [--tps-slo 10]
  e.g. python serving_metrics.py http://127.0.0.1:8188 http://127.0.0.1:8000 math500.jsonl 1,4,8,16,32 metrics.json
"""
import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

LOOP_STOP = "repeating itself"   # serve.py's message when the loop guard stops an answer


def percentile(values, q):
    """Nearest-rank percentile (q in 0..100) of a list; None if empty."""
    if not values:
        return None
    v = sorted(values)
    return v[max(0, math.ceil(q / 100 * len(v)) - 1)]


def r(x, nd=3):
    return None if x is None else round(x, nd)


def one(url: str, question: str, address: str) -> dict:
    req = urllib.request.Request(url + "/api/solve", data=json.dumps({"question": question}).encode(),
                                 headers={"Content-Type": "application/json", "X-Forwarded-For": address})
    t0 = time.time()
    rec = {"started": None, "queued_s": None, "first": None, "last": None, "end": None, "tokens": None,
           "outcome": None, "detail": None}
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: "):
                    continue
                now = time.time() - t0
                event = json.loads(line[6:])
                if "delta" in event:
                    rec["first"] = rec["first"] if rec["first"] is not None else now
                    rec["last"] = now
                elif event.get("started"):
                    rec["started"], rec["queued_s"] = now, event.get("queued_s")
                elif event.get("done"):
                    rec["tokens"], rec["outcome"] = event.get("tokens"), "completed"
                elif event.get("error"):
                    rec["outcome"] = "loop_stopped" if LOOP_STOP in event["error"] else "error"
                    rec["detail"] = event["error"]
    except urllib.error.HTTPError as exc:
        rec["outcome"] = {429: "refused_429", 400: "invalid_400"}.get(exc.code, f"http_{exc.code}")
    except Exception as exc:   # connection errors, timeouts
        rec["outcome"], rec["detail"] = "error", type(exc).__name__
    rec["end"] = time.time() - t0
    if rec["outcome"] is None:
        rec["outcome"] = "error"
        rec["detail"] = "stream ended without done"
    return rec


def scrape(vllm_url: str) -> dict:
    """vLLM's Prometheus metrics, summed over label sets except finished_reason."""
    out = {}
    text = urllib.request.urlopen(vllm_url + "/metrics", timeout=5).read().decode()
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith("vllm:"):
            continue
        m = re.match(r"([\w:]+)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf)$", line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        reason = re.search(r'finished_reason="([^"]+)"', labels)
        le = re.search(r'le="([^"]+)"', labels)
        key = name + (f"[{reason.group(1)}]" if reason else "") + (f"[le={le.group(1)}]" if le else "")
        out[key] = out.get(key, 0.0) + value
    return out


class Sampler:
    """Samples nvidia-smi and vLLM's gauges in the background while a level runs."""

    def __init__(self, vllm_url: str, interval: float):
        self.vllm_url, self.interval = vllm_url, interval
        self.gpu, self.kv, self.running, self.waiting = [], [], [], []
        self.gpu_error = None
        self.stop = threading.Event()

    def _gpu(self):
        try:
            proc = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                                     f"-lms={int(self.interval * 1000)}"], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
        except FileNotFoundError:
            self.gpu_error = "nvidia-smi not found"
            return
        for line in proc.stdout:
            if self.stop.is_set():
                break
            try:
                self.gpu.append(float(line.strip()))
            except ValueError:
                self.gpu_error = line.strip()
                break
        proc.terminate()

    def _vllm(self):
        while not self.stop.is_set():
            try:
                m = scrape(self.vllm_url)
                self.kv.append(m.get("vllm:kv_cache_usage_perc", 0.0))
                self.running.append(m.get("vllm:num_requests_running", 0.0))
                self.waiting.append(m.get("vllm:num_requests_waiting", 0.0))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self.threads = [threading.Thread(target=self._gpu, daemon=True), threading.Thread(target=self._vllm, daemon=True)]
        for t in self.threads:
            t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        time.sleep(2 * self.interval)


def engine_view(before: dict, after: dict) -> dict:
    d = lambda k: after.get(k, 0.0) - before.get(k, 0.0)

    def mean_of(hist):
        n = d(hist + "_count")
        return r(d(hist + "_sum") / n, 4) if n else None
    reasons = sorted({k.split("[")[1].rstrip("]") for k in after if k.startswith("vllm:request_success_total[")})
    return {"preemptions": int(d("vllm:num_preemptions_total")),
            "finished": {x: int(d(f"vllm:request_success_total[{x}]")) for x in reasons
                         if d(f"vllm:request_success_total[{x}]")},
            "mean_ttft_s": mean_of("vllm:time_to_first_token_seconds"),
            "mean_queue_s": mean_of("vllm:request_queue_time_seconds"),
            "mean_inter_token_s": mean_of("vllm:inter_token_latency_seconds"),
            "mean_e2e_s": mean_of("vllm:e2e_request_latency_seconds"),
            "generation_tokens": int(d("vllm:generation_tokens_total"))}


def level(url, vllm_url, questions, n, interval) -> dict:
    out = [None] * n

    def run(i):
        out[i] = one(url, questions[i % len(questions)], f"10.1.{i // 250}.{i % 250 + 1}")

    before = scrape(vllm_url)
    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    with Sampler(vllm_url, interval) as s:
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - t0
    after = scrape(vllm_url)
    done = [o for o in out if o["outcome"] == "completed"]
    ttft = [o["first"] for o in out if o["first"] is not None]
    queue = [o["queued_s"] for o in out if o["queued_s"] is not None]
    e2e = [o["end"] for o in done]
    tps = [(o["tokens"] - 1) / (o["last"] - o["first"]) for o in done
           if o["tokens"] and o["tokens"] > 1 and o["last"] and o["last"] > o["first"]]
    outcomes = {}
    for o in out:
        outcomes[o["outcome"]] = outcomes.get(o["outcome"], 0) + 1
    tokens = sum(o["tokens"] or 0 for o in done)
    stats = lambda xs, nd=3: {"p50": r(percentile(xs, 50), nd), "p95": r(percentile(xs, 95), nd),
                              "max": r(max(xs), nd) if xs else None, "mean": r(statistics.mean(xs), nd) if xs else None}
    return {"visitors": n, "wall_s": r(wall, 2), "outcomes": outcomes,
            "success_rate": r(len(done) / n, 4),
            "ttft_s": stats(ttft), "front_door_queue_s": stats(queue), "total_response_s": stats(e2e, 2),
            "per_user_tokens_per_s": stats(tps, 1),
            "throughput_tokens_per_s": r(tokens / wall, 1), "throughput_requests_per_s": r(len(done) / wall, 3),
            "output_tokens": tokens,
            "gpu_utilization_pct": {"mean": r(statistics.mean(s.gpu), 1) if s.gpu else None,
                                    "max": max(s.gpu) if s.gpu else None, "samples": len(s.gpu),
                                    "error": s.gpu_error},
            "kv_cache_usage": {"mean": r(statistics.mean(s.kv), 4) if s.kv else None,
                               "max": r(max(s.kv), 4) if s.kv else None},
            "vllm_running": {"mean": r(statistics.mean(s.running), 1) if s.running else None,
                             "max": max(s.running) if s.running else None},
            "vllm_waiting_max": max(s.waiting) if s.waiting else None,
            "engine": engine_view(before, after),
            "requests": [{k: (r(v) if isinstance(v, float) else v) for k, v in o.items()} for o in out]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("front_door")
    ap.add_argument("vllm")
    ap.add_argument("test_file")
    ap.add_argument("levels")
    ap.add_argument("out")
    ap.add_argument("--ttft-slo", type=float, default=2.0)
    ap.add_argument("--tps-slo", type=float, default=10.0)
    ap.add_argument("--interval", type=float, default=0.1)
    a = ap.parse_args(argv)
    questions = [json.loads(line)["question"] for line in open(a.test_file, encoding="utf-8")]
    results = []
    for n in (int(x) for x in a.levels.split(",")):
        results.append(level(a.front_door, a.vllm, questions, n, a.interval))
        print(json.dumps(results[-1]), flush=True)
        time.sleep(3)
    meets = [x["visitors"] for x in results if x["success_rate"] == 1.0 and x["ttft_s"]["p95"] is not None
             and x["ttft_s"]["p95"] <= a.ttft_slo and x["per_user_tokens_per_s"]["p50"] is not None
             and x["per_user_tokens_per_s"]["p50"] >= a.tps_slo]
    summary = {"target": {"ttft_p95_s_at_most": a.ttft_slo, "per_user_tokens_per_s_p50_at_least": a.tps_slo,
                          "success_rate": 1.0},
               "concurrent_users_meeting_target": max(meets) if meets else 0, "levels": results}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "levels"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
