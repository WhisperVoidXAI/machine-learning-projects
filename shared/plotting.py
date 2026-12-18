"""Matplotlib helpers that every project uses to save consistent figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to files; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def arabic_label(text: str) -> str:
    """Shape and reorder Arabic text so matplotlib draws it correctly (falls back to the raw text)."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        return text


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def confusion_matrix_figure(cm: np.ndarray, labels: list[str], title: str = "Confusion matrix", normalize: bool = True):
    data = cm / np.clip(cm.sum(1, keepdims=True), 1, None) if normalize else cm
    n = len(labels)
    fig, ax = plt.subplots(figsize=(1.5 + 0.8 * n, 1.2 + 0.7 * n))
    im = ax.imshow(data, cmap="Blues", vmin=0)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set(xticks=range(n), yticks=range(n), xlabel="Predicted", ylabel="Actual", title=title)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(n):
        for j in range(n):
            text = f"{data[i, j]:.2f}\n({cm[i, j]})" if normalize else str(cm[i, j])
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if data[i, j] > data.max() / 2 else "black")  # fmt: skip
    return fig


def history_figure(history: dict[str, list[float]], title: str = "Training history"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], "o-", label="train")
    ax1.plot(epochs, history["val_loss"], "o-", label="validation")
    ax1.set(title="Loss", xlabel="epoch")
    ax1.legend()
    ax2.plot(epochs, history["val_acc"], "o-", color="tab:green")
    ax2.set(title="Validation accuracy", xlabel="epoch")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    return fig
