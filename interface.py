import torch
from model.transformer import Transformer
from data.toy_dataset import ToyDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class TransformerInterface:
    def __init__(self, model_path, sentences, d_model=128):
        self.dataset = ToyDataset(sentences)
        self.vocab = self.dataset.vocab
        self.inv_vocab = self.dataset.inv_vocab

        self.model = Transformer(
            vocab_size=len(self.vocab),
            d_model=d_model
        ).to(DEVICE)

        self.model.load_state_dict(
            torch.load(model_path, map_location=DEVICE)
        )
        self.model.eval()

    def encode(self, sentence):
        tokens = sentence.split()
        return torch.tensor(
            [self.vocab["<sos>"]] +
            [self.vocab.get(t, 0) for t in tokens] +
            [self.vocab["<eos>"]],
            device=DEVICE
        ).unsqueeze(0)

    def decode(self, token_ids):
        words = []
        for idx in token_ids:
            word = self.inv_vocab[idx]
            if word in ["<sos>", "<eos>", "<pad>"]:
                continue
            words.append(word)
        return " ".join(words)

    @torch.no_grad()
    def translate(self, sentence, max_len=20):
        src = self.encode(sentence)
        tgt = torch.tensor([[self.vocab["<sos>"]]], device=DEVICE)

        for _ in range(max_len):
            out = self.model(src, tgt)
            next_token = out[:, -1, :].argmax(dim=-1).unsqueeze(1)
            tgt = torch.cat([tgt, next_token], dim=1)

            if next_token.item() == self.vocab["<eos>"]:
                break

        return self.decode(tgt.squeeze().tolist())
