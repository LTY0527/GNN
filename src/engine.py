from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from src.data import degree_preserving_edge_shuffle, get_mask, load_planetoid_dataset
from src.models import build_model
from src.utils import (
    classification_metrics,
    ensure_dirs,
    save_confusion_matrix,
    save_json,
    save_loss_curve,
    save_tsne_plot,
    set_seed,
)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested_device)


def snapshot_masks(data, split_index: int) -> dict[str, torch.Tensor]:
    return {
        split_name: get_mask(data, split_name, split_index)
        for split_name in ["train", "val", "test"]
    }


def experiment_name(config) -> str:
    suffix = config.model
    if config.edge_perturbation != "none":
        suffix = f"{suffix}_{config.edge_perturbation}"
    return f"{config.dataset}_{suffix}"


def train_one_epoch(model, data, train_mask, optimizer):
    model.train()
    optimizer.zero_grad()
    logits = model(data)
    loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
    loss.backward()
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def evaluate(model, data, masks: dict[str, torch.Tensor]) -> dict:
    model.eval()
    logits = model(data)
    embeddings = model.get_embeddings(data)
    preds = logits.argmax(dim=1)

    metrics = {}
    for split_name in ["train", "val", "test"]:
        mask = masks[split_name]
        split_metrics = classification_metrics(
            data.y[mask].cpu().numpy(),
            preds[mask].cpu().numpy(),
        )
        metrics[f"{split_name}_loss"] = float(F.cross_entropy(logits[mask], data.y[mask]).item())
        metrics[f"{split_name}_accuracy"] = split_metrics["accuracy"]
        metrics[f"{split_name}_macro_f1"] = split_metrics["macro_f1"]
    return {
        "metrics": metrics,
        "logits": logits.detach().cpu(),
        "preds": preds.detach().cpu(),
        "embeddings": embeddings.detach().cpu(),
    }


def single_run(config, run_idx: int) -> dict:
    run_seed = config.seed + run_idx
    set_seed(run_seed)
    dataset = load_planetoid_dataset(config.dataset, config.data_root, config.split)
    device = resolve_device(config.device)
    data = dataset[0].to(device)
    if config.edge_perturbation == "degree-shuffle":
        data = degree_preserving_edge_shuffle(data, seed=run_seed, swap_ratio=config.edge_swap_ratio)
    masks = snapshot_masks(data, config.split_index)
    model = build_model(config, dataset).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    losses = []
    best_val_accuracy = float("-inf")
    best_val_loss = float("inf")
    best_epoch = -1
    best_state_dict = None
    run_stem = f"{experiment_name(config)}_run{run_idx}"
    checkpoint_path = Path("outputs/checkpoints") / f"{run_stem}_best.pt"
    start = time.perf_counter()
    for epoch in range(config.epochs):
        losses.append(train_one_epoch(model, data, masks["train"], optimizer))
        eval_bundle = evaluate(model, data, masks)
        metrics = eval_bundle["metrics"]
        current_val_accuracy = metrics["val_accuracy"]
        current_val_loss = metrics["val_loss"]
        is_better = (
            current_val_accuracy > best_val_accuracy
            or (current_val_accuracy == best_val_accuracy and current_val_loss < best_val_loss)
        )
        if is_better:
            best_val_accuracy = current_val_accuracy
            best_val_loss = current_val_loss
            best_epoch = epoch + 1
            best_state_dict = deepcopy(model.state_dict())
            torch.save(best_state_dict, checkpoint_path)
    runtime = time.perf_counter() - start
    average_epoch_time = runtime / max(config.epochs, 1)

    if best_state_dict is None:
        raise RuntimeError("Training finished without capturing a best checkpoint.")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    eval_bundle = evaluate(model, data, masks)
    metrics = eval_bundle["metrics"]
    metrics["runtime_sec"] = runtime
    metrics["avg_epoch_time_sec"] = average_epoch_time
    metrics["final_train_loss"] = losses[-1]
    metrics["best_epoch"] = best_epoch
    metrics["best_val_accuracy"] = best_val_accuracy
    metrics["best_val_loss"] = best_val_loss
    metrics["seed"] = run_seed
    metrics["edge_perturbation"] = config.edge_perturbation
    metrics["edge_swap_ratio"] = config.edge_swap_ratio
    metrics["num_edges"] = int(data.edge_index.size(1))
    if config.edge_perturbation == "degree-shuffle":
        metrics["degree_shuffle_swaps"] = int(getattr(data, "degree_shuffle_swaps", 0))
        metrics["degree_shuffle_attempts"] = int(getattr(data, "degree_shuffle_attempts", 0))

    if config.save_curve:
        curve_path = Path("outputs/figures") / f"{run_stem}_loss.png"
        save_loss_curve(losses, curve_path, f"{config.model.upper()} on {config.dataset}")

    if config.save_tsne:
        tsne_path = Path("outputs/figures") / f"{run_stem}_tsne.png"
        save_tsne_plot(
            eval_bundle["embeddings"].numpy(),
            data.y.detach().cpu().numpy(),
            tsne_path,
            f"{config.model.upper()} t-SNE on {config.dataset}",
            random_state=run_seed,
        )

    if config.save_confusion_matrix:
        test_mask_cpu = masks["test"].detach().cpu()
        confusion_path = Path("outputs/figures") / f"{run_stem}_confusion.png"
        save_confusion_matrix(
            data.y.detach().cpu().numpy()[test_mask_cpu.numpy()],
            eval_bundle["preds"].numpy()[test_mask_cpu.numpy()],
            confusion_path,
            f"{config.model.upper()} Test Confusion on {config.dataset}",
        )

    if config.save_predictions:
        prediction_frame = pd.DataFrame(
            {
                "node_id": range(data.num_nodes),
                "label": data.y.detach().cpu().numpy(),
                "prediction": eval_bundle["preds"].numpy(),
            }
        )
        prediction_frame.to_csv(
            Path("outputs/predictions") / f"{run_stem}_predictions.csv",
            index=False,
        )

    save_json(
        Path("outputs/logs") / f"{run_stem}.json",
        {
            "config": {**config.to_dict(), "resolved_device": str(device)},
            "metrics": metrics,
            "losses": losses,
            "checkpoint_path": str(checkpoint_path),
        },
    )
    return metrics


def summarize_runs(config, run_metrics: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(run_metrics)
    numeric_frame = frame.select_dtypes(include="number")
    summary = pd.DataFrame(
        {
            "metric": numeric_frame.columns,
            "mean": numeric_frame.mean(axis=0).values,
            "std": numeric_frame.std(axis=0).fillna(0.0).values,
        }
    )
    output_path = Path("results") / f"{experiment_name(config)}_summary.csv"
    summary.to_csv(output_path, index=False)
    return summary


def run_experiment(config) -> None:
    ensure_dirs()
    all_metrics = [single_run(config, run_idx=i) for i in range(config.runs)]
    summary = summarize_runs(config, all_metrics)

    print("=" * 72)
    print(
        f"model={config.model} dataset={config.dataset} split={config.split} "
        f"edge_perturbation={config.edge_perturbation} runs={config.runs}"
    )
    for row in summary.itertuples(index=False):
        print(f"{row.metric}: mean={row.mean:.4f}, std={row.std:.4f}")
    print("=" * 72)
