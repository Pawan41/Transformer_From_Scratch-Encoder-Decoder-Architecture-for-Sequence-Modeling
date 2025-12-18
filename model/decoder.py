import torch
import torch.nn as nn
from model.attention import MultiHeadAttention
from model.feedforward import FeedForward


def causal_mask(size):
    mask = torch.tril(torch.ones(size, size))
    return mask

class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, heads)
        self.enc_attn = MultiHeadAttention(d_model, heads)
        self.ff = FeedForward(d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_out):
        mask = causal_mask(x.size(1)).to(x.device)

        attn1, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + attn1)

        attn2, _ = self.enc_attn(x, enc_out, enc_out)
        x = self.norm2(x + attn2)

        ff = self.ff(x)
        x = self.norm3(x + ff)

        return x
