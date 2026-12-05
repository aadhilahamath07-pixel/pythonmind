import torch
import torch.nn as nn

from core.self_attention import CausalSelfAttention


class FeedForward(nn.Module):
    def __init__(self, embedding_dim, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, dropout=0.1):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)
        self.attention = CausalSelfAttention(
            embedding_dim, num_heads, dropout=dropout
        )
        self.feed_forward = FeedForward(embedding_dim, dropout=dropout)

    def forward(self, x):
        x = x + self.attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


if __name__ == "__main__":
    block = TransformerBlock(embedding_dim=64, num_heads=4)
    sample = torch.randn(2, 8, 64)
    result = block(sample)
    print("Input shape:", tuple(sample.shape))
    print("Output shape:", tuple(result.shape))
    print("Transformer block parameters:", sum(p.numel() for p in block.parameters()))
