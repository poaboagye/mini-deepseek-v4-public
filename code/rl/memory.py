"""Memory savings that leave the training maths unchanged (item 13 of the Day-1 plan; lab notebook 2026-11-24,
"Plan: item 13").

enable_block_checkpointing(model)
    Gradient checkpointing for MiniMind without editing MiniMind. Each transformer block gets a forward that, when
    gradients are enabled, does not keep the block's activations for the backward pass but recomputes them from the
    block's input (torch.utils.checkpoint, non-reentrant). Forwards without gradients call the block's own forward
    directly, as before. In the trainer those are the rollouts, the old and reference log-probs, the probes and the
    evaluations, all of which run under torch.no_grad.
    The new forward is bound to each block instance (types.MethodType), so the modules, parameters and state_dict
    keys are unchanged, and a deep copy of the model computes with the copy's own weights. Save state_dicts, as the
    trainer does, not the pickled model.
    Same maths: the recomputation runs the same kernels on the same inputs, so it reproduces the stored activations
    bit for bit and the gradients are identical. This is tested on the CPU (tests/test_memory.py) and checked on the
    GPU in deterministic mode (item 13, checks M1 and M3).
    Each block counts the forwards it checkpointed (checkpoint_calls(model)). The trainer logs them per step, so a
    run shows that checkpointing actually ran.

The other two savings need no helper: the trainer's --free_grads drops the gradients after every optimizer step, and
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set by the caller (and recorded in the run header).
"""
from __future__ import annotations

import types

import torch
from torch.utils.checkpoint import checkpoint


def transformer_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    """MiniMind's transformer blocks (MiniMindForCausalLM.model.layers)."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("expected a MiniMind model with model.model.layers")
    return list(layers)


def _checkpointed_forward(self, *args, **kwargs):
    own = type(self).forward.__get__(self)  # the block class's forward, bound to this block
    if torch.is_grad_enabled():
        self._checkpoint_calls += 1
        return checkpoint(own, *args, use_reentrant=False, **kwargs)
    return own(*args, **kwargs)


def _is_checkpointed(block: torch.nn.Module) -> bool:
    forward = block.__dict__.get("forward")
    return isinstance(forward, types.MethodType) and forward.__func__ is _checkpointed_forward


def enable_block_checkpointing(model: torch.nn.Module) -> int:
    """Checkpoint every transformer block of `model` in forwards that record a graph; returns the number of blocks
    checkpointed. Calling it again changes nothing."""
    for block in transformer_blocks(model):
        if not _is_checkpointed(block):
            block._checkpoint_calls = 0
            block.forward = types.MethodType(_checkpointed_forward, block)
    return checkpointed_blocks(model)


def checkpointed_blocks(model: torch.nn.Module) -> int:
    """How many of the model's transformer blocks are checkpointed."""
    return sum(_is_checkpointed(b) for b in transformer_blocks(model))


def checkpoint_calls(model: torch.nn.Module) -> int:
    """How many block forwards have been checkpointed so far (0 if checkpointing is off)."""
    return sum(getattr(b, "_checkpoint_calls", 0) for b in transformer_blocks(model) if _is_checkpointed(b))
