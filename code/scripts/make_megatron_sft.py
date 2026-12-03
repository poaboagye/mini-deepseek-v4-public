"""Convert the SFT set (build 5) to Megatron's SFT JSONL format, packed into 4,096-token lines.

Megatron's SFT dataset (megatron/training/datasets/sft_dataset.py at d6316eb45) turns each JSONL line into ONE
training row of --seq-length tokens: it splits the line's "messages" into conversations at every system turn and
packs them, then pads the row. One example per line would make each row ~96% padding (median example: 154
tokens), so this script packs about 25 examples per line, each starting with an empty system turn.

The template (decision 19, 2026-11-25), shared with RL and evaluation:
  - Megatron's "identity" prompt format: the messages' contents joined, nothing added;
  - user turn: the question + "\n"; assistant turn: "<think>...</think>\n<answer>X</answer>" + "<|end_of_text|>".
  Megatron adds no end-of-text token itself, so the model learns to stop only from the one in the assistant turn.

Checks (all must pass, or the script stops):
  - every example fits one line;
  - Megatron's masking assertion: for every conversation, the tokens of its turns, each rendered alone, join to
    exactly the tokens of the whole conversation;
  - exactly one end-of-text token per conversation, at its end;
  - every example lands in exactly one line.

Usage:
  python -I code/scripts/make_megatron_sft.py --tokenizer data/tokenizer/llama-3.2 \
      --inputs data/sft/sft_train.jsonl data/sft/sft_valid.jsonl --out-dir data/sft/megatron
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

IDENTITY_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}"  # Megatron's identity_template
END_OF_TEXT = "<|end_of_text|>"
PACK_TOKENS = 4096  # --seq-length of the SFT run
SEED = 1234


def conversation(example: dict) -> list[dict]:
    """One example as Megatron SFT messages: an empty system turn (the split marker), the question, the answer."""
    return [
        {"role": "system", "content": ""},
        {"role": "user", "content": example["question"] + "\n"},
        {"role": "assistant", "content": example["response"] + END_OF_TEXT},
    ]


def pack(lengths: list[int], limit: int = PACK_TOKENS) -> list[list[int]]:
    """Greedy packing in the given order: indices into `lengths`, each pack's total at most `limit`."""
    packs, current, used = [], [], 0
    for i, n in enumerate(lengths):
        if n > limit:
            raise ValueError(f"example {i} has {n} tokens, more than one line ({limit})")
        if used + n > limit:
            packs.append(current)
            current, used = [], 0
        current.append(i)
        used += n
    if current:
        packs.append(current)
    return packs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="sft_train.jsonl and sft_valid.jsonl from build 5")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # imported here so that the tests of pack() need no transformers

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id
    if tok.convert_tokens_to_ids(END_OF_TEXT) != eos:
        sys.exit(f"{END_OF_TEXT} is not the tokenizer's EOS ({eos})")

    def ids(messages):
        return list(tok.apply_chat_template(messages, tokenize=True, chat_template=IDENTITY_TEMPLATE))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"script": Path(__file__).name, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "template": IDENTITY_TEMPLATE, "end_of_text": END_OF_TEXT, "eos_id": eos,
                "pad_id": tok.pad_token_id, "pack_tokens": PACK_TOKENS, "seed": SEED, "files": {}}
    for path in map(Path, args.inputs):
        examples = [json.loads(line) for line in open(path, encoding="utf-8")]
        convs, lengths = [], []
        for ex in examples:
            conv = conversation(ex)
            full = ids(conv)
            joined = [t for turn in conv for t in ids([turn])]  # each turn rendered alone, as Megatron masks them
            if full != joined:
                sys.exit(f"{path.name} {ex['id']}: turn tokens do not join to the conversation's tokens")
            if full.count(eos) != 1 or full[-1] != eos:
                sys.exit(f"{path.name} {ex['id']}: expected exactly one end-of-text token, at the end")
            convs.append(conv)
            lengths.append(len(full))
        order = list(range(len(examples)))
        random.Random(SEED).shuffle(order)  # mix the questions across lines
        packs = pack([lengths[i] for i in order])
        out_path = out_dir / path.name
        seen = []
        with open(out_path, "w", encoding="utf-8") as f:
            for p in packs:
                members = [order[j] for j in p]
                seen.extend(members)
                f.write(json.dumps({"messages": [m for i in members for m in convs[i]],
                                    "ids": [examples[i]["id"] for i in members]}, ensure_ascii=False) + "\n")
        if sorted(seen) != list(range(len(examples))):
            sys.exit(f"{path.name}: not every example landed in exactly one line")
        line_tokens = sorted(sum(lengths[order[j]] for j in p) for p in packs)
        manifest["files"][path.name] = {
            "input_sha256": sha256(path), "output_sha256": sha256(out_path),
            "examples": len(examples), "lines": len(packs),
            "examples_per_line_mean": round(len(examples) / len(packs), 2),
            "tokens_per_line": {"min": line_tokens[0], "median": line_tokens[len(packs) // 2],
                                "max": line_tokens[-1]},
            "fill": round(sum(lengths) / (len(packs) * PACK_TOKENS), 4),
            "tokens_per_example": {"median": sorted(lengths)[len(lengths) // 2], "max": max(lengths)},
        }
        print(path.name, json.dumps(manifest["files"][path.name]))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
