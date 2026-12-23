import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        assert d_k % 2 == 0, "RoPE rotates pairs, so d_k must be even"

        two_k_minus_2 = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (two_k_minus_2 / d_k))
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)

        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x, token_positions):
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        a = x[..., 0::2]
        b = x[..., 1::2]

        a_rot = a * cos - b * sin
        b_rot = a * sin + b * cos

        out = torch.stack((a_rot, b_rot), dim=-1)
        return out.flatten(-2).type_as(x)
