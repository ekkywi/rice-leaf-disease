"""One-shot experiment runner used by the notebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import TrainConfig
from src.dataset import make_datasets, prepare_splits, split_summary
from src.evaluate import evaluate_model, plot_history
from src.model import build_model
from src.train import train_model


def run_experiment(
    cfg: TrainConfig,
    data_root: str | Path,
    experiments_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Split → datasets → model → train → eval.

    Returns paths, metrics, and timing for the notebook to display.
    """
    data_root = Path(data_root)
    splits, split_path = prepare_splits(cfg, data_root)
    summary = split_summary(splits, cfg.class_names)
    datasets = make_datasets(cfg, data_root, splits)

    model = build_model(cfg)
    model, history, run_dir = train_model(
        model,
        datasets["train"],
        datasets["val"],
        cfg,
        experiments_dir=experiments_dir,
    )

    plot_history(history, run_dir)
    metrics = evaluate_model(
        model, datasets["test"], cfg, run_dir, split_name="test"
    )

    timing_path = run_dir / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}

    return {
        "run_dir": run_dir,
        "split_path": split_path,
        "split_summary": summary,
        "history": history.history,
        "metrics": metrics,
        "timing": timing,
        "plots": {
            "history": run_dir / "history_curves.png",
            "confusion_matrix": run_dir / "confusion_matrix.png",
            "f1_per_class": run_dir / "f1_per_class.png",
        },
    }
