from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs() -> None:
    for path in [
        Path("outputs/logs"),
        Path("outputs/checkpoints"),
        Path("outputs/figures"),
        Path("outputs/tables"),
        Path("outputs/predictions"),
        Path("results"),
    ]:
        path.mkdir(parents=True, exist_ok=True)


def classification_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_loss_curve(losses: list[float], path: str | Path, title: str) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_confusion_matrix(y_true, y_pred, path: str | Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_tsne_plot(embeddings, labels, path: str | Path, title: str, random_state: int) -> None:
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")

    sample_count = embeddings.shape[0]
    if sample_count < 2:
        return

    perplexity = min(30, sample_count - 1)
    projection = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=random_state,
    ).fit_transform(embeddings)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(projection[:, 0], projection[:, 1], c=labels, s=12, cmap="tab10", alpha=0.85)
    plt.legend(*scatter.legend_elements(), title="Class", loc="best", fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
