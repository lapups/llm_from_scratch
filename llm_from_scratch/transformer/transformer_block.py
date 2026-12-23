import torch
from torch import nn
from llm_from_scratch.transformer.RoPE import RotaryPositionalEmbedding
from llm_from_scratch.transformer.RMSNorm import RMSNorm
from llm_from_scratch.transformer.Causal_MultiHead_SelfAttention import CausalMultiHeadSelfAttention
from llm_from_scratch.transformer.swiglu import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, device=None, dtype=None):
        super().__init__()
        self.d_k = d_model // num_heads

        self.rope = RotaryPositionalEmbedding(theta=theta, d_k=self.d_k, max_seq_len=max_seq_len, device=device)
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, self.rope, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x, token_positions=None):
        h = x + self.attn(self.ln1(x), token_positions)
        out = h + self.ffn(self.ln2(h))

        return out
