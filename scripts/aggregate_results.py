from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


LOG_DIR = Path("outputs/logs")
TABLE_DIR = Path("outputs/tables")


def load_run_records() -> list[dict]:
    records = []
    for log_path in sorted(LOG_DIR.glob("*.json")):
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        config = payload["config"]
        records.append(
            {
                "dataset": config["dataset"],
                "model": config["model"],
                "run_seed": metrics["seed"],
                "test_accuracy": metrics["test_accuracy"],
                "test_macro_f1": metrics["test_macro_f1"],
                "best_val_accuracy": metrics["best_val_accuracy"],
                "best_val_loss": metrics["best_val_loss"],
                "best_epoch": metrics["best_epoch"],
                "runtime_sec": metrics["runtime_sec"],
                "avg_epoch_time_sec": metrics["avg_epoch_time_sec"],
            }
        )
    return records


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    records = load_run_records()
    if not records:
        raise SystemExit("No experiment logs found in outputs/logs.")

    run_frame = pd.DataFrame(records).sort_values(["dataset", "model", "run_seed"])
    run_frame.to_csv(TABLE_DIR / "all_runs_detailed.csv", index=False)

    summary = (
        run_frame.groupby(["dataset", "model"], as_index=False)
        .agg(
            test_accuracy_mean=("test_accuracy", "mean"),
            test_accuracy_std=("test_accuracy", "std"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            best_val_accuracy_mean=("best_val_accuracy", "mean"),
            best_epoch_mean=("best_epoch", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
            avg_epoch_time_sec_mean=("avg_epoch_time_sec", "mean"),
            runs=("run_seed", "count"),
        )
        .fillna(0.0)
    )
    summary.to_csv(TABLE_DIR / "comparison_summary.csv", index=False)

    accuracy_pivot = summary.pivot(index="dataset", columns="model", values="test_accuracy_mean").round(4)
    accuracy_pivot.to_csv(TABLE_DIR / "comparison_accuracy_pivot.csv")

    f1_pivot = summary.pivot(index="dataset", columns="model", values="test_macro_f1_mean").round(4)
    f1_pivot.to_csv(TABLE_DIR / "comparison_macro_f1_pivot.csv")


if __name__ == "__main__":
    main()
