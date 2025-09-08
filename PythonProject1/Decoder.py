import torch.nn as nn

from MultiHeadAttention import MultiHeadAttention
from PositionwiseFeedForward import PositionWiseFeedForward

class Decoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(n_heads, d_model)
        self.cross_attn = MultiHeadAttention(n_heads, d_model)
        self.ff = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    def forward(self, tgt, memory, tgt_mask, memory_mask):
        attn_output = self.attn(tgt,tgt,tgt,tgt_mask)
        tgt = tgt + self.dropout1(self.norm1(attn_output))
        attn_output = self.cross_attn(tgt,memory,memory,memory_mask)
        tgt = tgt + self.dropout2(self.norm2(attn_output))
        ff = self.ff(tgt)
        tgt = tgt + self.dropout3(self.norm3(ff))
        return tgt