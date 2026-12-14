"""Train helpers: compile, fit, callbacks, and run artifacts."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import TrainConfig, save_config_copy
from src.paths import make_run_dir


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compile_model(model: keras.Model, cfg: TrainConfig) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks(run_dir: Path, cfg: TrainConfig) -> list[keras.callbacks.Callback]:
    run_dir = Path(run_dir)
    checkpoint = run_dir / "best_model.keras"

    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv"), append=False),
    ]


def save_history(history: keras.callbacks.History, run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    payload = {k: [float(x) for x in v] for k, v in history.history.items()}
    out = run_dir / "history.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def write_run_notes(run_dir: Path, cfg: TrainConfig, history: keras.callbacks.History) -> Path:
    hist = history.history
    best_epoch = int(np.argmax(hist["val_accuracy"])) + 1 if "val_accuracy" in hist else None
    best_val_acc = float(max(hist["val_accuracy"])) if "val_accuracy" in hist else None
    last_train_acc = float(hist["accuracy"][-1]) if "accuracy" in hist else None

    lines = [
        f"# Run notes — {cfg.run_name}",
        "",
        f"- model_type: `{cfg.model_type}`",
        f"- seed: {cfg.seed}",
        f"- image_size: {cfg.image_size}",
        f"- batch_size: {cfg.batch_size}",
        f"- epochs_requested: {cfg.epochs}",
        f"- learning_rate: {cfg.learning_rate}",
        f"- early_stopping_patience: {cfg.early_stopping_patience}",
        f"- best_epoch (by val_accuracy): {best_epoch}",
        f"- best_val_accuracy: {best_val_acc}",
        f"- last_train_accuracy: {last_train_acc}",
        f"- best_checkpoint: `best_model.keras`",
        "",
    ]
    out = Path(run_dir) / "notes.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def train_model(
    model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    cfg: TrainConfig,
    experiments_dir: str | Path | None = None,
) -> tuple[keras.Model, keras.callbacks.History, Path]:
    """
    Compile and fit. Artifacts go to experiments/<run_name>/.

    Returns: (model with best weights restored, history, run_dir)
    """
    set_seed(cfg.seed)
    run_dir = make_run_dir(cfg.run_name, experiments_dir)
    save_config_copy(cfg, run_dir / "config.yaml")

    compile_model(model, cfg)
    callbacks = build_callbacks(run_dir, cfg)

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.perf_counter() - t0

    save_history(history, run_dir)
    write_run_notes(run_dir, cfg, history)
    model.save(run_dir / "last_model.keras")

    n_epochs = len(history.history.get("loss", []))
    best_val = (
        float(max(history.history["val_accuracy"]))
        if "val_accuracy" in history.history
        else None
    )
    timing = {
        "total_seconds": round(elapsed, 2),
        "total_minutes": round(elapsed / 60, 2),
        "epochs_ran": n_epochs,
        "avg_seconds_per_epoch": round(elapsed / n_epochs, 2) if n_epochs else None,
        "best_val_accuracy": best_val,
    }
    (run_dir / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    (run_dir / "timing.txt").write_text(
        "\n".join(f"{k}={v}" for k, v in timing.items()) + "\n",
        encoding="utf-8",
    )

    meta = {
        "run_name": cfg.run_name,
        "model_type": cfg.model_type,
        "best_model": str(run_dir / "best_model.keras"),
        "epochs_ran": n_epochs,
        "best_val_accuracy": best_val,
        "timing": timing,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return model, history, run_dir
