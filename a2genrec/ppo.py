"""Layer-wise advantage estimates and PPO objectives."""
from __future__ import annotations

import torch


def discounted_advantages(rewards: torch.Tensor, old_values: torch.Tensor, gamma: float) -> torch.Tensor:
    """Eq. 12: discounted sum of TD errors within a single item's trajectory."""
    if rewards.shape != old_values.shape or rewards.ndim != 2 or not rewards.shape[1]:
        raise ValueError("Expected matching [batch, layers] rewards and values")
    rewards, old_values = rewards.detach(), old_values.detach()
    next_values = torch.cat((old_values[:, 1:], torch.zeros_like(old_values[:, :1])), dim=1)
    td = rewards + gamma * next_values - old_values
    running = torch.zeros_like(td[:, 0])
    accumulated = []
    for layer in reversed(range(td.shape[1])):
        running = td[:, layer] + gamma * running
        accumulated.append(running)
    return torch.stack(accumulated[::-1], dim=1)


def clipped_actor_loss(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor,
                       advantages: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Eq. 13: sum of the clipped PPO objectives across layers."""
    if new_log_probs.ndim != 2 or new_log_probs.shape != old_log_probs.shape or new_log_probs.shape != advantages.shape:
        raise ValueError("Expected matching [batch, layers] log-probabilities and advantages")
    ratio = (new_log_probs - old_log_probs.detach()).exp()
    advantages = advantages.detach()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return -torch.minimum(ratio * advantages, clipped * advantages).mean(dim=0).sum()


def critic_loss(values: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """Eq. 14: regress to the undiscounted remaining reward."""
    if values.ndim != 2 or values.shape != rewards.shape:
        raise ValueError("Expected matching [batch, layers] values and rewards")
    returns = rewards.detach().flip(1).cumsum(dim=1).flip(1)
    return (values - returns).square().mean()
