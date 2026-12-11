"""Load test for the demo: N visitors ask at the same moment through the front door (serve.py), each with a different
real problem, and each one's wait for the first word, full-answer time and the total throughput are measured.

Each simulated visitor gets its own X-Forwarded-For address, which serve.py trusts only from this machine (as from a
tunnel), so the per-visitor limits treat them as different people. Problems come from a test file in the run's
format (one JSON object with "question" per line), in order, so every configuration gets the same questions.

Usage: python load_test.py FRONT_DOOR_URL TEST_FILE LEVELS OUT
  e.g. python load_test.py http://127.0.0.1:8188 math500.jsonl 1,4,8,16,32 load.json
"""
import json
import statistics
import sys
import threading
import time
import urllib.request


def one(url: str, question: str, address: str) -> dict:
    req = urllib.request.Request(url + "/api/solve", data=json.dumps({"question": question}).encode(),
                                 headers={"Content-Type": "application/json", "X-Forwarded-For": address})
    started, first, done, error = time.time(), None, None, None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode().strip()
                if line.startswith('data: {"delta"'):
                    if first is None:
                        first = time.time() - started
                elif line.startswith("data: "):
                    event = json.loads(line[6:])
                    if event.get("done"):
                        done = event
                    elif event.get("error"):
                        error = event["error"]
    except Exception as exc:
        error = str(getattr(exc, "code", type(exc).__name__))
    return {"first": first, "total": time.time() - started, "tokens": (done or {}).get("tokens", 0), "error": error}


def level(url: str, questions: list[str], n: int) -> dict:
    out = [None] * n

    def run(i):
        out[i] = one(url, questions[i % len(questions)], f"10.0.{i // 250}.{i % 250 + 1}")

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    started = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - started
    ok = [o for o in out if not o["error"]]
    firsts = sorted(o["first"] for o in ok if o["first"] is not None)
    totals = sorted(o["total"] for o in ok)
    tokens = sum(o["tokens"] for o in ok)
    return {"visitors": n, "answered": len(ok), "refused_or_failed": [o["error"] for o in out if o["error"]],
            "wall_s": round(wall, 1),
            "first_word_median_s": round(statistics.median(firsts), 2) if firsts else None,
            "first_word_max_s": round(firsts[-1], 2) if firsts else None,
            "answer_median_s": round(statistics.median(totals), 1) if totals else None,
            "answer_max_s": round(totals[-1], 1) if totals else None,
            "answer_tokens": tokens, "tokens_per_s": round(tokens / wall, 1)}


def main() -> int:
    url, test_file, levels, out_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    questions = [json.loads(line)["question"] for line in open(test_file, encoding="utf-8")]
    results = []
    for n in (int(x) for x in levels.split(",")):
        results.append(level(url, questions, n))
        print(json.dumps(results[-1]), flush=True)
        time.sleep(2)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
