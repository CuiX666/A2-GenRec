"""Single-modality refinement for attribute-anchored fusion."""
from __future__ import annotations

import torch
from torch import nn


class ModalityRefiner(nn.Module):
    def __init__(self, hidden_dim: int, heads: int):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.denoise_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.calibration_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.denoise_norm = nn.LayerNorm(hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, state, tokens, mask, original, anchor):
        enhanced, _ = self.cross_attention(
            state.unsqueeze(1), tokens, tokens, key_padding_mask=~mask, need_weights=False
        )
        enhanced = enhanced.squeeze(1)
        denoise = self.denoise_gate(torch.cat((enhanced, original), dim=-1)).sigmoid()
        denoised = self.denoise_norm((1 - denoise) * enhanced + denoise * original)
        calibration = self.calibration_gate(torch.cat((denoised, anchor), dim=-1)).sigmoid()
        return self.output_norm(denoise * original + calibration * denoised)
