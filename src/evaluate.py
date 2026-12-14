"""Evaluation helpers: metrics, plots, confusion matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

from src.config import TrainConfig


def plot_history(
    history: dict[str, list[float]] | keras.callbacks.History,
    run_dir: Path,
    filename: str = "history_curves.png",
) -> Path:
    """Plot loss and accuracy (train vs val)."""
    if hasattr(history, "history"):
        hist = history.history
    else:
        hist = history

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / filename

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if "loss" in hist:
        axes[0].plot(hist["loss"], label="train")
    if "val_loss" in hist:
        axes[0].plot(hist["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if "accuracy" in hist:
        axes[1].plot(hist["accuracy"], label="train")
    if "val_accuracy" in hist:
        axes[1].plot(hist["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def load_history_json(path: Path) -> dict[str, list[float]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict_dataset(
    model: keras.Model,
    dataset: tf.data.Dataset,
) -> tuple[np.ndarray, np.ndarray]:
    """Return y_true and y_pred (integer labels)."""
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []

    for batch_x, batch_y in dataset:
        probs = model.predict(batch_x, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_pred_list.append(preds)
        y_true_list.append(batch_y.numpy())

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)
    return y_true, y_pred


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    run_dir: Path,
    filename: str = "confusion_matrix.png",
) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / filename
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_f1_per_class(
    metrics: dict[str, Any],
    class_names: list[str],
    run_dir: Path,
    run_name: str = "",
    filename: str = "f1_per_class.png",
) -> Path:
    run_dir = Path(run_dir)
    names: list[str] = []
    f1s: list[float] = []
    for cname in class_names:
        names.append(cname)
        f1s.append(float(metrics["report"][cname]["f1-score"]))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(names, f1s)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    acc = metrics.get("accuracy")
    title = "Per-class F1"
    if run_name:
        title += f" — {run_name}"
    if acc is not None:
        title += f" (acc={acc:.3f})"
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    out = run_dir / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def evaluate_model(
    model: keras.Model,
    dataset: tf.data.Dataset,
    cfg: TrainConfig,
    run_dir: Path,
    split_name: str = "test",
) -> dict[str, Any]:
    """Predict, metrics, confusion matrix, F1 plot, and report."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_pred = predict_dataset(model, dataset)
    acc = float(accuracy_score(y_true, y_pred))
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=cfg.class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=cfg.class_names,
        zero_division=0,
    )

    metrics: dict[str, Any] = {
        "split": split_name,
        "accuracy": acc,
        "n_samples": int(len(y_true)),
        "report": report_dict,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    plot_confusion_matrix(y_true, y_pred, cfg.class_names, run_dir)
    plot_f1_per_class(metrics, cfg.class_names, run_dir, run_name=cfg.run_name)

    print(f"[{split_name}] accuracy={acc:.4f}, n={len(y_true)}")
    print(report_text)
    return metrics
