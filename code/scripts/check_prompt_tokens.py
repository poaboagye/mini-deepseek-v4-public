"""Check that an RL prompt is token-for-token the SFT user turn (decision 19; spec section 23, item 17).

Both sides are built with Megatron's own tokenizer classes, as the launch scripts configure them:
  RL:  the HuggingFace tokenizer with --chat-template (identity), rendered the way the RL chat server does
       (apply_chat_template(..., tokenize=True, add_generation_prompt=True); --rl-skip-bos-token, so no BOS);
  SFT: the SFTTokenizer with --sft-tokenizer-prompt-format identity; the prompt is the part its masking ignores.
Building the SFTTokenizer also exercises our patch's pad fix (Llama 3.2 has no <unk>).

Usage: python -I check_prompt_tokens.py MEGATRON_PATH TOKENIZER_DIR FILE.jsonl [...]
"""
import json
import sys

IDENTITY_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
IGNORE_INDEX = -100
ANSWER = "<think>\n2 + 3 = 5\n</think>\n<answer>5</answer><|end_of_text|>"


def as_list(ids):
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def main() -> int:
    megatron, tokenizer_dir, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    sys.path.insert(0, megatron)
    from megatron.core.tokenizers import MegatronTokenizer

    rl = MegatronTokenizer.from_pretrained(
        tokenizer_path=tokenizer_dir, metadata_path={"library": "huggingface"}, chat_template=IDENTITY_TEMPLATE,
        vocab_file=None, merges_file=None, additional_special_tokens=[], use_fast=True, trust_remote_code=False,
        include_special_tokens=True, use_gigatoken=False)
    sft = MegatronTokenizer.from_pretrained(
        tokenizer_path=tokenizer_dir, metadata_path={"library": "sft"}, prompt_format="identity", use_gigatoken=False)
    bos = rl.bos
    total = mismatched = with_bos = 0
    for path in files:
        for line in open(path, encoding="utf-8"):
            question = json.loads(line)["question"]
            rl_ids = as_list(rl.apply_chat_template([{"role": "user", "content": question + "\n"}],
                                                    tokenize=True, add_generation_prompt=True))
            tokens, target = sft.tokenize_conversation(
                [{"role": "system", "content": ""}, {"role": "user", "content": question + "\n"},
                 {"role": "assistant", "content": ANSWER}], return_target=True, add_generation_prompt=False)
            n_prompt = next(i for i, t in enumerate(target.tolist()) if t != IGNORE_INDEX)
            total += 1
            mismatched += rl_ids != tokens.tolist()[:n_prompt]
            with_bos += bool(rl_ids) and rl_ids[0] == bos
    print(f"prompts {total} | RL prompt != SFT user turn: {mismatched} | RL prompts starting with BOS: {with_bos}")
    return 1 if mismatched or with_bos else 0


if __name__ == "__main__":
    sys.exit(main())
