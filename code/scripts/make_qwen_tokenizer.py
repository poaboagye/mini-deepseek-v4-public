"""A copy of a Qwen tokenizer whose pad token is not its end token, for the control run (Ideas Backlog row 33).

Qwen2.5-Math's tokenizer sets pad_token = eos_token = <|endoftext|> (151643). Our Megatron patch refuses that for the
identity prompt format, because the dataset masks every label equal to the pad, so the end-of-text label would never
be learned (code/patches/megatron-d6316eb45.patch). Megatron's own RL example for this model family uses a tokenizer
with a distinct pad for the same reason ("Original Qwen model uses a wrong padding_id token", qwen_2p5_math_7b.sh).
This copy sets the pad to <|vision_pad|> (151654), one of Qwen's existing special tokens that text never contains,
and leaves out generation_config.json (NEVER_COPIED: Megatron would decode greedily). The token ids of every text are
the same as the original's.

Usage: python -I make_qwen_tokenizer.py SOURCE_DIR OUT_DIR [--pad-token TOKEN]
  SOURCE_DIR: the model's Hugging Face files (at least tokenizer.json, tokenizer_config.json, vocab.json, merges.txt)
  OUT_DIR:    created (it must not exist), with the same files, the pad changed, and pad_change.json (the digests and
              the change). If transformers is importable, the result is loaded and checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REQUIRED = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
OPTIONAL = ("config.json",)
# Never copied: generation_config.json. Megatron's chat endpoint, the RL rollouts' path, fills any sampling field a
# request leaves out from it, and reads "do_sample": false as top_k = 1, i.e. greedy decoding
# (text_generation_server/dynamic_text_gen_server/endpoints/common.py, generation_config_sampling_defaults;
# chat_completions.py L1142-1148, d6316eb45). Qwen2.5-Math's file says do_sample false, and with it every "sample" of
# the control pod's first evaluation was greedy: 1.44 distinct texts per group of 8 (2026-12-01). Its eos_token_id is
# the tokenizer's own (151643), so leaving it out changes nothing else.
NEVER_COPIED = ("generation_config.json",)
DEFAULT_PAD = "<|vision_pad|>"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def special_token_ids(config: dict) -> dict[str, int]:
    """Content -> id of the tokenizer's added special tokens (tokenizer_config.json added_tokens_decoder)."""
    return {entry["content"]: int(token_id) for token_id, entry in config.get("added_tokens_decoder", {}).items()
            if entry.get("special")}


def with_pad(config: dict, pad_token: str) -> dict:
    """tokenizer_config.json with pad_token set; the pad must be an existing special token other than the EOS."""
    specials = special_token_ids(config)
    if pad_token not in specials:
        raise ValueError(f"{pad_token!r} is not one of the tokenizer's special tokens")
    if pad_token == config.get("eos_token"):
        raise ValueError("the pad must differ from the end-of-text token")
    return {**config, "pad_token": pad_token}


def make(source: Path, out: Path, pad_token: str = DEFAULT_PAD) -> dict:
    missing = [name for name in REQUIRED if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{source} lacks {missing}")
    config = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    changed = with_pad(config, pad_token)
    out.mkdir(parents=True)  # refuses an existing folder
    names = [n for n in REQUIRED + OPTIONAL if (source / n).is_file()]
    for name in names:
        if name != "tokenizer_config.json":
            shutil.copyfile(source / name, out / name)
    (out / "tokenizer_config.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    record = {
        "source": str(source), "pad_before": config.get("pad_token"), "pad_after": pad_token,
        "pad_id": special_token_ids(config)[pad_token], "eos": config.get("eos_token"),
        "sha256_source": {name: _sha256(source / name) for name in names},
        "sha256_out": {name: _sha256(out / name) for name in names},
    }
    (out / "pad_change.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def check(out: Path, pad_token: str = DEFAULT_PAD) -> dict:
    """Load the copy with transformers: the pad is set and differs from the EOS, no BOS is added, and the chat
    markers of the qwen-math prompt are single special tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(out))
    ids = tok("<|im_start|>system\nHi<|im_end|>\n").input_ids
    result = {"pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id, "len": len(tok),
              "im_start_id": tok.convert_tokens_to_ids("<|im_start|>"), "first_ids": ids[:3]}
    if tok.pad_token != pad_token or tok.pad_token_id == tok.eos_token_id:
        raise AssertionError(f"pad not set as asked: {result}")
    if ids[0] != result["im_start_id"]:
        raise AssertionError(f"<|im_start|> is not one token, or a BOS was added: {result}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--pad-token", default=DEFAULT_PAD)
    args = parser.parse_args(argv)
    record = make(args.source_dir, args.out_dir, args.pad_token)
    print(json.dumps({k: record[k] for k in ("pad_before", "pad_after", "pad_id", "eos")}))
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("transformers not importable: the copy was not loaded to check it")
        return 0
    print(json.dumps(check(args.out_dir, args.pad_token)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
