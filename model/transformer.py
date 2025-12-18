import torch
import torch.nn as nn  

from model.embeddings import TokenEmbedding, PositionalEncoding
from model.encoder import EncoderLayer
from model.decoder import DecoderLayer

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, heads=4, layers=2):
        super().__init__()

        self.embed = TokenEmbedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model)

        self.enc_layers = nn.ModuleList([
            EncoderLayer(d_model, heads) for _ in range(layers)
        ])

        self.dec_layers = nn.ModuleList([
            DecoderLayer(d_model, heads) for _ in range(layers)
        ])

        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        src = self.pos(self.embed(src))
        tgt = self.pos(self.embed(tgt))

        for layer in self.enc_layers:
            src = layer(src)

        for layer in self.dec_layers:
            tgt = layer(tgt, src)

        return self.fc(tgt)
