import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with attention-probability dropout."""

    def __init__(self, embedding_dim, num_heads, dropout=0.1):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.qkv = nn.Linear(embedding_dim, embedding_dim * 3)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_length, embedding_dim = x.shape

        qkv = self.qkv(x).reshape(
            batch_size, seq_length, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # A query at position i may only attend to positions <= i.
        causal_mask = torch.triu(
            torch.ones(seq_length, seq_length, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)

        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        output = attention_weights @ value
        output = output.transpose(1, 2).contiguous().reshape(
            batch_size, seq_length, embedding_dim
        )
        return self.output_projection(output)


if __name__ == "__main__":
    attention = CausalSelfAttention(embedding_dim=64, num_heads=4)
    sample = torch.randn(2, 8, 64)
    result = attention(sample)
    print("Input shape:", tuple(sample.shape))
    print("Output shape:", tuple(result.shape))
    print("Attention parameters:", sum(p.numel() for p in attention.parameters()))
