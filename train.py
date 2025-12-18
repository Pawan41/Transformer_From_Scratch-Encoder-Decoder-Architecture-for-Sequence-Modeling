# --------------------------------------------------
# 1. IMPORTS
# --------------------------------------------------
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.transformer import Transformer
from data.toy_dataset import ToyDataset


# --------------------------------------------------
# 2. PAD COLLATE FUNCTION (ADD HERE ⬅️)
# --------------------------------------------------
def pad_collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)

    src_lens = [len(x) for x in src_batch]
    tgt_lens = [len(x) for x in tgt_batch]

    max_src_len = max(src_lens)
    max_tgt_len = max(tgt_lens)

    padded_src = []
    padded_tgt = []

    for src, tgt in zip(src_batch, tgt_batch):
        src_pad = torch.cat([
            src,
            torch.zeros(max_src_len - len(src), dtype=torch.long)
        ])

        tgt_pad = torch.cat([
            tgt,
            torch.zeros(max_tgt_len - len(tgt), dtype=torch.long)
        ])

        padded_src.append(src_pad)
        padded_tgt.append(tgt_pad)

    return torch.stack(padded_src), torch.stack(padded_tgt)


# --------------------------------------------------
# 3. DATA
# --------------------------------------------------
sentences = [
    "i love animals",
    "you like machine learning",
    "transformers are powerful",
    "attention is all you need"
]

dataset = ToyDataset(sentences)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=pad_collate_fn   # ✅ VERY IMPORTANT
)


# --------------------------------------------------
# 4. MODEL
# --------------------------------------------------
model = Transformer(vocab_size=len(dataset.vocab))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss(ignore_index=0) 


# --------------------------------------------------
# 5. TRAINING LOOP
# --------------------------------------------------
for epoch in range(200):
    for src, tgt in loader:

        output = model(src, tgt[:, :-1])

        loss = loss_fn(
            output.reshape(-1, output.size(-1)),
            tgt[:, 1:].reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} | Loss: {loss.item():.4f}")


# --------------------------------------------------
# 6. SAVE MODEL
# --------------------------------------------------
torch.save(model.state_dict(), "transformer.pth")
print("✅ Model saved as transformer.pth")
