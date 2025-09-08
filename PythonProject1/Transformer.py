import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from PositionEncoder import PositionEncoder
from Encoder import Encoder
from Decoder import Decoder

class Transformer(nn.Module):
    def __init__(self,src_size,tgt_size,d_model,n_heads,num_encoder_layers,num_decoder_layers,d_ff,dropout,max_len = 5000):
        super().__init__()
        self.src_embedding = nn.Embedding(src_size,d_model)
        self.tgt_embedding = nn.Embedding(tgt_size,d_model)
        self.pos_encoder = PositionEncoder(d_model,max_len)

        self.encoder = nn.ModuleList([Encoder(d_model,n_heads,d_ff,dropout) for _ in range(num_encoder_layers)])
        self.decoder = nn.ModuleList([Decoder(d_model,n_heads,d_ff,dropout) for _ in range(num_decoder_layers)])

        self.dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(d_model,tgt_size)

    # def generate_mask(self,src,tgt):
    #     src_mask = (src != 0).unsqueeze(1)
    #     tgt_mask = (tgt != 0).unsqueeze(1)
    #
    #     seq_len = tgt.size(1)
    #     mask = torch.tril(torch.ones(seq_len, seq_len, device=src.device)).bool()
    #     mask = mask & tgt_mask
    #     return src_mask , mask

    def encode(self,src,src_mask):
        src_emb = self.dropout(self.pos_encoder(self.src_embedding(src)))

        memory = src_emb
        for encoder in self.encoder:
            memory = encoder(memory,src_mask)
        return memory
    def decode(self,tgt,memory,tgt_mask,memory_mask):
        tgt_emb = self.dropout(self.pos_encoder(self.tgt_embedding(tgt)))
        output = tgt_emb
        for decoder in self.decoder:
            output = decoder(output,memory,tgt_mask,memory_mask)
        return output
    def forward(self,src,tgt,src_mask,tgt_mask):
        memory = self.encode(src,src_mask)
        decoder_output = self.decode(tgt,memory,tgt_mask,src_mask)
        output = self.linear(decoder_output)
        return output

