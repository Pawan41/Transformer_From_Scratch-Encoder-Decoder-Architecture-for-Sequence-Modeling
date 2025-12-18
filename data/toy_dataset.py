import torch
from torch.utils.data import Dataset

class ToyDataset(Dataset):
    def __init__(self, sentences):
        self.sentences = sentences
        self.vocab = {"<pad>":0, "<sos>":1, "<eos>":2}
        self.build_vocab()

    def build_vocab(self):
        idx = 3
        for s in self.sentences:
            for w in s.split():
                if w not in self.vocab:
                    self.vocab[w] = idx
                    idx += 1

        self.inv_vocab = {v:k for k,v in self.vocab.items()}

    def encode(self, sentence):
        tokens = sentence.split()
        return [self.vocab["<sos>"]] + \
               [self.vocab[t] for t in tokens] + \
               [self.vocab["<eos>"]]

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        src = self.encode(self.sentences[idx])
        tgt = list(reversed(src))
        return torch.tensor(src), torch.tensor(tgt)
