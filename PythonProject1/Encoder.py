import torch.nn as nn

from MultiHeadAttention import MultiHeadAttention
from PositionwiseFeedForward import PositionWiseFeedForward

class Encoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(n_heads,d_model)
        self.ff = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    def forward(self, x, mask):
        attn = self.attn(x, x, x, mask)
        x = x + self.dropout1(self.norm1(attn))
        ff = self.ff(x)
        x = x + self.dropout2(self.norm2(ff))
        return x