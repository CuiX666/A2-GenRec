"""Iterative fusion of attribute-guided text and image features."""
from __future__ import annotations

import torch
from torch import nn

from .refinement import ModalityRefiner

__all__ = ["AttributeAnchoredClosedLoopFusion", "ModalityRefiner"]


def _pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dtype != torch.bool or mask.shape != tokens.shape[:2]:
        raise ValueError("Expected a boolean [batch, tokens] mask")
    lengths = mask.sum(dim=1, keepdim=True)
    if (lengths == 0).any():
        raise ValueError("Each item must have at least one unmasked token per modality")
    return tokens.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / lengths


class AttributeAnchoredClosedLoopFusion(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, heads: int, iterations: int):
        super().__init__()
        if iterations < 1:
            raise ValueError("At least one fusion step is required")
        self.text_projection = nn.Linear(input_dim, hidden_dim)
        self.visual_projection = nn.Linear(input_dim, hidden_dim)
        self.attribute_projection = nn.Linear(input_dim, hidden_dim)
        self.text_refiner = ModalityRefiner(hidden_dim, heads)
        self.visual_refiner = ModalityRefiner(hidden_dim, heads)
        self.iterations = iterations

    @property
    def output_dim(self) -> int:
        return self.attribute_projection.out_features * 2

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        attribute: torch.Tensor,
    ) -> torch.Tensor:
        text = self.text_projection(text_tokens)
        visual = self.visual_projection(visual_tokens)
        anchor = self.attribute_projection(attribute)
        text_original = _pool(text, text_mask)
        visual_original = _pool(visual, visual_mask)
        text_state = visual_state = anchor
        for _ in range(self.iterations):
            text_state = self.text_refiner(text_state, text, text_mask, text_original, anchor)
            visual_state = self.visual_refiner(visual_state, visual, visual_mask, visual_original, anchor)
        return torch.cat((text_state, visual_state), dim=-1)
