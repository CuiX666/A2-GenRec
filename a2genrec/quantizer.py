"""Layer-wise categorical actor-critic selection and residual updates (Eq. 7)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(),
                         nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim))


@dataclass
class ResidualRollout:
    states: torch.Tensor
    actions: torch.Tensor
    codes: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    final_residual: torch.Tensor


class ResidualPolicyQuantizer(nn.Module):
    """Assign codewords to encoded items of shape [batch, code_dim].

    Each quantization layer is one agent. Layer i uses actors[i] to choose
    a codeword from codebooks[i] and critics[i] to estimate the state's value.
    Subtracting the selected codeword produces the next agent's input state.
    """

    def __init__(self, code_dim: int = 128, codebook_size: int = 256,
                 num_layers: int = 4, hidden_dim: int = 256):
        super().__init__()
        if min(code_dim, codebook_size, num_layers, hidden_dim) < 1:
            raise ValueError("Quantizer dimensions must be positive")
        self.codebooks = nn.Parameter(
            torch.randn(num_layers, codebook_size, code_dim) / code_dim**0.5
        )
        self.actors = nn.ModuleList(_mlp(code_dim, hidden_dim, codebook_size) for _ in range(num_layers))
        self.critics = nn.ModuleList(_mlp(code_dim, hidden_dim, 1) for _ in range(num_layers))

    def forward(self, initial_state: torch.Tensor, *, greedy: bool = False) -> ResidualRollout:
        if initial_state.ndim != 2 or initial_state.shape[-1] != self.codebooks.shape[-1]:
            raise ValueError("Expected [batch, code_dim] encoded item features")
        states, actions, codes, log_probs, values = [], [], [], [], []
        state = initial_state
        for codebook, actor, critic in zip(self.codebooks, self.actors, self.critics):
            logits = actor(state)
            policy = Categorical(logits=logits)
            action = logits.argmax(dim=-1) if greedy else policy.sample()
            code = codebook[action]
            states.append(state)
            actions.append(action)
            codes.append(code)
            log_probs.append(policy.log_prob(action))
            values.append(critic(state).squeeze(-1))
            state = state - code
        return ResidualRollout(
            states=torch.stack(states, dim=1), actions=torch.stack(actions, dim=1),
            codes=torch.stack(codes, dim=1), log_probs=torch.stack(log_probs, dim=1),
            values=torch.stack(values, dim=1), final_residual=state,
        )
