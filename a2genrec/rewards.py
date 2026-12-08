"""Commitment, uniformization, and progressive reconstruction rewards (Eqs. 8-11)."""
from __future__ import annotations

import math

import torch

from .quantizer import ResidualRollout


def commitment_reward(post_action_states: torch.Tensor, codes: torch.Tensor, beta: float) -> torch.Tensor:
    """Eq. 8: penalize the gap between the selected codeword and the updated residual."""
    if post_action_states.ndim != 3 or post_action_states.shape != codes.shape:
        raise ValueError("Expected matching residuals and codes of shape [batch, layers, code_dim]")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    codebook_error = (post_action_states.detach() - codes).square().sum(dim=-1)
    state_error = (post_action_states - codes.detach()).square().sum(dim=-1)
    return -(codebook_error + beta * state_error)


def uniformization_reward(actions: torch.Tensor, codebook_size: int) -> torch.Tensor:
    """Eq. 9: exp(H(p)), where p is the empirical assignment distribution."""
    if actions.ndim != 2 or not actions.numel() or actions.dtype != torch.long or codebook_size < 1:
        raise ValueError("Expected nonempty integer actions [batch, layers] and a positive codebook size")
    if (actions < 0).any() or (actions >= codebook_size).any():
        raise ValueError("Action index outside the codebook")
    counts = torch.stack([torch.bincount(layer, minlength=codebook_size) for layer in actions.T])
    p = counts.float() / actions.shape[0]
    return (-torch.xlogy(p, p).sum(dim=-1)).exp()


def progressive_reconstruction_reward(codes: torch.Tensor, target: torch.Tensor,
                                      decoder: torch.nn.Module) -> torch.Tensor:
    """Eq. 10: sum decoded codewords before the last layer, then decode their sum."""
    if codes.ndim != 3 or codes.shape[1] < 1 or target.ndim != 2 or target.shape[0] != codes.shape[0]:
        raise ValueError("Expected [batch, layers, code_dim] codes and [batch, target_dim] targets")
    final = decoder(codes.sum(dim=1)).unsqueeze(1)
    if codes.shape[1] > 1:
        partial = decoder(codes[:, :-1]).cumsum(dim=1)
        reconstructions = torch.cat((partial, final), dim=1)
    else:
        reconstructions = final
    return -(target.unsqueeze(1) - reconstructions).square().sum(dim=-1)


def multifaceted_reward(
    rollout: ResidualRollout,
    target: torch.Tensor,
    decoder: torch.nn.Module,
    *,
    codebook_size: int,
    beta: float,
    uniform_weight: float,
    reconstruction_weight: float,
) -> torch.Tensor:
    """Eq. 11: combine the three rewards for each item and quantization layer."""
    if rollout.states.shape != rollout.codes.shape or rollout.actions.shape != rollout.codes.shape[:2]:
        raise ValueError("The rollout must contain a state, codeword, and action for each item and layer")
    if any(not math.isfinite(weight) or weight < 0 for weight in (uniform_weight, reconstruction_weight)):
        raise ValueError("Reward weights must be finite and nonnegative")
    # The rollout stores s_(l-1). Equation 8 uses s_l after subtracting the selected codeword.
    residuals = rollout.states - rollout.codes
    commitment = commitment_reward(residuals, rollout.codes, beta)
    uniform = uniformization_reward(rollout.actions, codebook_size)
    reconstruction = progressive_reconstruction_reward(rollout.codes, target, decoder)
    return (commitment + uniform_weight * uniform + reconstruction_weight * reconstruction).exp()
