"""GSPO loss (Zheng et al., arXiv 2507.18071) with group advantages and the K3 KL penalty.

    s_i   = exp( mean_t [ log pi_theta(y_it) - log pi_old(y_it) ] )          sequence ratio, length-normalised (eq 7)
    A_i   = (r_i - mean_group r) / std_group r                                 group advantage (eq 6)
    J     = mean_i min( s_i A_i , clip(s_i, 1 - eps_low, 1 + eps_high) A_i )   (eq 5)
    loss  = -J + beta * mean_i mean_t KL_t,  KL_t = ratio - log(ratio) - 1,  ratio = pi_ref / pi_theta   (K3, always >= 0)

Defaults follow the paper's experiments: eps_low = 3e-4, eps_high = 4e-4, and each rollout batch split into
four mini-batches by the caller (so pi_theta differs from pi_old after the first mini-batch and clipping acts).
Groups whose answers are all correct or all wrong get zero advantage and are reported, so a format bonus
alone never produces a gradient (plan STEP 3, Group 1).

Tensors: logp_* are per-token log-probabilities of the sampled tokens, shape [batch, seq];
mask is 1.0 for response tokens and 0.0 for prompt and padding.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def group_advantages(rewards: torch.Tensor, correct: torch.Tensor, group_size: int,
                     eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-response advantages and a per-group 'has signal' flag.

    rewards, correct: shape [num_groups * group_size]; correct is bool. A group has signal only if it
    contains at least one correct and one wrong answer; other groups get advantage 0.
    """
    if rewards.numel() % group_size:
        raise ValueError("number of responses must be a multiple of group_size")
    r = rewards.float().view(-1, group_size)
    c = correct.bool().view(-1, group_size)
    has_signal = c.any(dim=1) & ~c.all(dim=1)
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, unbiased=False, keepdim=True)
    adv = (r - mean) / (std + eps)
    adv = torch.where(has_signal.unsqueeze(1), adv, torch.zeros_like(adv))
    return adv.view(-1), has_signal


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-token KL(pi_theta || pi_ref) estimate: ratio - log(ratio) - 1 with ratio = pi_ref / pi_theta."""
    log_ratio = ref_logp - logp
    return torch.exp(log_ratio) - log_ratio - 1.0


def sequence_log_ratio(logp_new: torch.Tensor, logp_old: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log s_i: mean over response tokens of (log pi_theta - log pi_old)."""
    lengths = mask.sum(dim=-1).clamp(min=1.0)
    return ((logp_new - logp_old) * mask).sum(dim=-1) / lengths


@dataclass(frozen=True)
class GSPOStats:
    loss: float
    policy_objective: float
    kl: float
    ratio_mean: float
    ratio_min: float
    ratio_max: float
    clipped_sequence_fraction: float
    clipped_token_fraction: float  # the quantity in the paper's Figure 2 (GSPO ~0.15 there)


def gspo_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor,
              eps_low: float = 3e-4, eps_high: float = 4e-4, ref_logp: torch.Tensor | None = None,
              beta: float = 0.0) -> tuple[torch.Tensor, GSPOStats]:
    """GSPO loss for one mini-batch. Only logp_new carries gradient."""
    mask = mask.float()
    logp_old = logp_old.detach()
    advantages = advantages.detach().float()
    s = torch.exp(sequence_log_ratio(logp_new, logp_old, mask))
    unclipped = s * advantages
    clipped = torch.clamp(s, 1.0 - eps_low, 1.0 + eps_high) * advantages
    objective = torch.minimum(unclipped, clipped)
    loss = -objective.mean()

    kl_value = torch.zeros((), device=logp_new.device)
    if ref_logp is not None and beta > 0.0:
        kl_tokens = k3_kl(logp_new, ref_logp.detach())
        kl_seq = (kl_tokens * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        kl_value = kl_seq.mean()
        loss = loss + beta * kl_value

    with torch.no_grad():
        is_clipped = ((advantages > 0) & (s > 1.0 + eps_high)) | ((advantages < 0) & (s < 1.0 - eps_low))
        token_counts = mask.sum(dim=-1)
        stats = GSPOStats(
            loss=float(loss.detach()),
            policy_objective=float(objective.mean()),
            kl=float(kl_value.detach()),
            ratio_mean=float(s.mean()),
            ratio_min=float(s.min()),
            ratio_max=float(s.max()),
            clipped_sequence_fraction=float(is_clipped.float().mean()),
            clipped_token_fraction=float((is_clipped.float() * token_counts).sum() / token_counts.sum().clamp(min=1.0)),
        )
    return loss, stats
