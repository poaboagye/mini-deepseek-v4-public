# Mini DeepSeek V4: Building an LLM From Scratch (code)

This is the code for a DeepSeek-V4-style mixture-of-experts language model, built and trained end to end on 8×H100:
- **The model:** 6.86B parameters in total, 1.22B active per token: 16 layers, 64 routed experts, 8 used per token.
- **The training:** pretraining, supervised fine-tuning (SFT), and reinforcement learning with GSPO, a GRPO-family
  method, all with Megatron-LM.
- **A control run:** the same RL pipeline, unchanged, on Qwen2.5-Math-1.5B, checked against a published result.

**Read the series first.** It explains every stage from scratch, with the results and what went wrong:
- **Series:** https://poaboagye.github.io/blog/00-start-here/
- **Guide (run each stage yourself):** https://poaboagye.github.io/guide/
- **Reference (results, configs, metrics, statistics):** https://poaboagye.github.io/reference/
- **Model weights (the control run):** https://huggingface.co/paboagye/mini-deepseek-v4-control-qwen2.5-math-1.5b
  (Qwen2.5-Math-1.5B after 400 GSPO updates with this code; update 100 is in its history). The MoE checkpoints are not released.

## What's here

| Path | What it holds |
|---|---|
| `code/rl/` | GSPO and the RL loop's pieces: the rewards and graders (`rewards.py`, `boxed_grader.py`, `answers.py`), the curriculum, the Megatron RL agent, and the statistics used in every evaluation (`stats.py`) |
| `code/agent/` | A small math agent for evaluation: the model with a Python interpreter in a loop (`harness.py`) and a sandbox it cannot cheat or escape (`sandbox.py`); `scripts/eval_agent.py` runs it. See its README |
| `code/scripts/megatron/` | The launch scripts for each stage on Megatron-LM: model and parallel settings (`common.sh`), pretraining, SFT, GSPO, evaluation, serving, distillation and 4-bit training |
| `code/scripts/` | Data preparation, GPU health checks, setup, monitoring, the analysis scripts (e.g. `analyze_control.py`) and `control_continue.sh`, which continues the control run from a saved checkpoint |
| `code/patches/megatron-d6316eb45.patch` | Our changes to Megatron-LM at commit `d6316eb45`: sequence-level GSPO ratios and related fixes |
| `code/reproducibility/` | The pinned package versions and the input checksums |
| `code/tests/` | 680 unit tests; no GPU needed |

Some code comments refer to a "runbook" or a "lab notebook". Their public form is the Guide and the Reference on the
website.

## Requirements

- **Software:** Linux and Python 3.12; [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) at commit `d6316eb45`
  with `code/patches/megatron-d6316eb45.patch` applied; the container image `nvcr.io/nvidia/pytorch:26.08-py3`.
- **Packages:** the exact versions are in `code/reproducibility/requirements-lock.txt`.
- **Hardware, by level:**

  | Level | What it runs |
  |---|---|
  | a laptop GPU (an RTX 3060 with 6 GB was used) | the small-model RL experiments |
  | one H100 | the control run on Qwen2.5-Math-1.5B |
  | one 8×H100 node | the full Mini DeepSeek V4 pipeline |

The setup, step by step, is in the [setup guide](https://poaboagye.github.io/guide/setup/).

## Quick check

```bash
git clone https://github.com/poaboagye/mini-deepseek-v4-public.git
cd mini-deepseek-v4-public/code
python -m unittest discover -s tests      # the unit tests; no GPU needed
```

## Results at a glance

| Stage | Result |
|---|---|
| Pretraining (8×H100) | 1,240 steps on 2.6B tokens of FineWeb-Edu; validation loss 3.046 (perplexity 21.0). Every recipe router collapsed at the start; DeepSeek-V4-style scores with quantile balancing fixed it |
| SFT | Taught the answer format, not the arithmetic; checkpoint kept at step 175 (validation 0.748) |
| GSPO on our model | Held-out pass@8 10.5% → 13.2% (paired p = 0.038); in avg@8 the gain is +0.58 points (p = 0.002) |
| Control run (one H100) | MATH-500 avg@8 21.8% → 41.4% at update 50 → 54.0% at update 100 → 62.8% at update 400, level with PocketRL's published Dense scores (53.4% and 61.6%); six-benchmark mean 9.7% → 23.2% → 27.2% (Dense 27.8% at update 400) |

Every number, with its noise level and caveats, is on the [results page](https://poaboagye.github.io/reference/results/).

## Citation

```bibtex
@misc{aboagye2026minideepseekv4,
  author       = {Aboagye, Prince Osei},
  title        = {Mini DeepSeek V4: Building an LLM From Scratch},
  year         = {2026},
  howpublished = {\url{https://poaboagye.github.io/blog/00-start-here/}}
}
```

## Licence

- **The code in this repository:** the Apache License 2.0 (see `LICENSE`). You may use, change and share it freely,
  including commercially.
- **`code/patches/megatron-d6316eb45.patch`:** it modifies Megatron-LM, which NVIDIA distributes under its own
  BSD-style licence, so the patch is offered under Megatron-LM's licence.
- **Models and datasets:** each has its own licence, listed on the model cards and the
  [data and model cards page](https://poaboagye.github.io/reference/data-and-model-cards/).
