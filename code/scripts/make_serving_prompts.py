"""Write the serving benchmark's fixed prompt set (spec section 3.14).

The first N GSM8K test questions in the held-out evaluation's order (sorted by question hash, as HeldOutTestAgent
orders them), one {"text": question + "\n"} per line: the line format Megatron's inference examples read
(examples/inference/utils.py) and the prompt our SFT and RL use (decision 19).

Usage: python -I make_serving_prompts.py TEST.jsonl OUT.jsonl [N]   (default N = 512, one GSPO step's 64 x 8)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.curriculum_data import question_hash  # noqa: E402


def serving_prompts(lines, n: int) -> list[dict]:
    questions = sorted((json.loads(line)["question"] for line in lines if line.strip()), key=question_hash)
    if not 0 < n <= len(questions):
        raise ValueError(f"asked for {n} prompts, the file has {len(questions)} questions")
    return [{"text": q + "\n"} for q in questions[:n]]


def main() -> int:
    test_file, out_file = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    prompts = serving_prompts(test_file.read_text(encoding="utf-8").splitlines(), n)
    out_file.write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8")
    print(f"{len(prompts)} prompts from {test_file.name} -> {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
