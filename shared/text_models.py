"""A small PyTorch text-classification stack: vocabulary, BiLSTM classifier and a training loop.

Replaces the TensorFlow/Keras ``Tokenizer`` + ``LSTM`` code of the original notebooks.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PAD, UNK = "<pad>", "<unk>"


class Vocabulary:
    """Maps tokens to ids; id 0 is padding and id 1 is "unknown word"."""

    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    @classmethod
    def build(cls, texts: list[str], max_size: int = 20_000, min_freq: int = 2) -> Vocabulary:
        counts = Counter(tok for text in texts for tok in text.split())
        common = [tok for tok, c in counts.most_common(max_size - 2) if c >= min_freq]
        return cls([PAD, UNK, *common])

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, texts: list[str], max_len: int) -> torch.Tensor:
        """Token ids, truncated / right-padded to ``max_len``."""
        out = torch.zeros(len(texts), max_len, dtype=torch.long)
        for row, text in enumerate(texts):
            ids = [self.stoi.get(tok, 1) for tok in text.split()][:max_len]
            if ids:
                out[row, : len(ids)] = torch.tensor(ids)
        return out

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Vocabulary:
        return cls(json.loads(path.read_text(encoding="utf-8")))


class LSTMClassifier(nn.Module):
    """Embedding → bidirectional LSTM → mean+max pooling over real tokens → linear layer."""

    def __init__(self, vocab_size: int, n_classes: int, embed_dim: int = 128, hidden: int = 128,
                 dropout: float = 0.3):  # fmt: skip
        super().__init__()
        self.config = dict(vocab_size=vocab_size, n_classes=n_classes, embed_dim=embed_dim, hidden=hidden,
                           dropout=dropout)  # fmt: skip
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * hidden, n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).unsqueeze(-1)  # ignore padding when pooling
        out, _ = self.lstm(self.dropout(self.embedding(ids)))
        lengths = mask.sum(1).clamp(min=1)
        mean = (out * mask).sum(1) / lengths
        max_ = out.masked_fill(~mask, -1e4).max(1).values
        return self.fc(self.dropout(torch.cat([mean, max_], dim=1)))


@dataclass
class TrainResult:
    history: dict[str, list[float]] = field(default_factory=lambda: {"train_loss": [], "val_loss": [], "val_acc": []})
    best_epoch: int = 0


def _evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / max(n, 1), correct / max(n, 1)


def train_classifier(model: nn.Module, x_train, y_train, x_val, y_val, *, epochs: int = 10, batch_size: int = 128,
                     lr: float = 2e-3, class_weights: torch.Tensor | None = None, patience: int = 3,
                     device: str = "cpu", verbose: bool = True) -> TrainResult:  # fmt: skip
    """Adam + cross-entropy with early stopping on validation loss; restores the best weights."""
    model.to(device)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=512)
    weights = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    result, best_loss, best_state, bad_epochs = TrainResult(), float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        start, total, count = time.perf_counter(), 0.0, 0
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, count = total + loss.item() * len(y), count + len(y)
        val_loss, val_acc = _evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
        result.history["train_loss"].append(total / count)
        result.history["val_loss"].append(val_loss)
        result.history["val_acc"].append(val_acc)
        if verbose:
            print(f"epoch {epoch:>2}/{epochs} | train loss {total / count:.4f} | val loss {val_loss:.4f} "
                  f"| val acc {val_acc:.2%} | {time.perf_counter() - start:.1f}s")  # fmt: skip
        if val_loss < best_loss - 1e-4:
            best_loss, result.best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"early stopping: no improvement for {patience} epochs")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return result


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, batch_size: int = 512, device: str = "cpu") -> np.ndarray:
    model.to(device).eval()
    parts = [torch.softmax(model(x[i : i + batch_size].to(device)), 1).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(parts).numpy() if parts else np.zeros((0, model.config["n_classes"]))


def save_model(model: LSTMClassifier, vocab: Vocabulary, classes: list[str], max_len: int, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, directory / "model.pt")
    vocab.save(directory / "vocab.json")
    (directory / "meta.json").write_text(json.dumps({"classes": classes, "max_len": max_len}, ensure_ascii=False,
                                                    indent=2), encoding="utf-8")  # fmt: skip


def load_model(directory: Path) -> tuple[LSTMClassifier, Vocabulary, list[str], int]:
    ckpt = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model = LSTMClassifier(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    return model, Vocabulary.load(directory / "vocab.json"), meta["classes"], meta["max_len"]
