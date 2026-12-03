"""Run a Python script with PyTorch's deterministic algorithms on, so a third-party trainer (MiniMind's) gives
bit-for-bit repeatable runs without being edited. Without this, a replay of Run 3 drifted at step 41 in three runs out of
three; with it, two runs were identical (lab notebook 2026-11-23 19:00).

Options, given before the script:
  --seed_offset K   add K to every seed the script sets through MiniMind's trainer.trainer_utils.setup_seed, so seed
                    replicates need no edit to MiniMind: setup_seed(s) becomes setup_seed(s + K), whatever s is.
                    train_distillation.py hard-codes 42 (lines 176, 230); train_pretrain.py and train_full_sft.py
                    take --seed (default 42), which this offset adds to, so one mechanism serves all three.
                    Offset 0 leaves setup_seed untouched.
The first printed line records the mode, the seed offset and the RUN_ID environment variable, which ties the log to one
run of a script (the analysis checks it). At exit the wrapper prints the CUDA peak memory allocated and reserved by this
process alone; nvidia-smi's memory.used counts every process on the card.

Usage:  RUN_ID=... python run_deterministic.py [--seed_offset K] SCRIPT [ARGS...]
Run it from the directory SCRIPT expects to start in (MiniMind's trainers resolve ../dataset, ../model and ../out).
"""
import atexit
import os
import runpy
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # read by cuBLAS when its handle is created

import torch  # noqa: E402

argv = sys.argv[1:]
offset = 0
if argv[:1] == ["--seed_offset"]:
    offset, argv = int(argv[1]), argv[2:]
script = os.path.abspath(argv[0])
sys.argv = [script] + argv[1:]
sys.path.insert(0, os.path.dirname(script))
torch.use_deterministic_algorithms(True)

if offset:
    sys.path.insert(0, os.path.dirname(os.path.dirname(script)))  # MiniMind's root, where the trainer package lives
    import trainer.trainer_utils as trainer_utils  # the script's later "from trainer.trainer_utils import" sees the patch

    _original_setup_seed = trainer_utils.setup_seed

    def _shifted_setup_seed(seed: int) -> None:
        _original_setup_seed(seed + offset)

    trainer_utils.setup_seed = _shifted_setup_seed

print(f"[run_deterministic] run_id={os.environ.get('RUN_ID', '')} deterministic_algorithms="
      f"{torch.are_deterministic_algorithms_enabled()} CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']} "
      f"seed_offset={offset} torch={torch.__version__}", flush=True)


def _report_peak_memory() -> None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        print(f"[run_deterministic] peak_cuda_mib allocated={torch.cuda.max_memory_allocated() / 2**20:.0f} "
              f"reserved={torch.cuda.max_memory_reserved() / 2**20:.0f}", flush=True)


atexit.register(_report_peak_memory)
runpy.run_path(script, run_name="__main__")
