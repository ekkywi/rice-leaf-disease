"""Train helpers: compile, fit, callbacks, and run artifacts."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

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
        metrics=["accuracy"]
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


def save_history(history: keras.callbacks.History, run_dir: Path) -> None:
    run_dir = Path(run_dir)
    payload = {k: [float(x) for x in v] for k, v in history.history.items()}
    out = run_dir / "history.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def write_run_notes(run_dir: Path, cfg: TrainConfig, history: keras.callbacks.History) -> Path:
    hist = history.history
    best_epoch = int(np.argmax(hist["val_accuracy"])) + 1 if "val_accuracy" in hist else None
    best_vall_acc = float(max(hist["val_accuracy"])) if "val_accuracy" in hist else None
    last_train_acc = float(hist["accuracy"][-1]) if "accuracy" in hist else None

    lines = [
        f" # Run notes - {cfg.run_name}",
        "",
        f" - model_type: `{cfg.model_type}`",
        f" - seed: {cfg.seed}",
        f" - image_size: {cfg.image_size}",
        f" - batch_size: {cfg.batch_size}",
        f" - epoch_requested: {cfg.epochs}",
        f" - learning_rate: {cfg.learning_rate}",
        f" - early_stopping_patience: {cfg.early_stopping_patience}",
        f" - best_epoch (by val_accuracy): {best_epoch}",
        f" - best_val_accuracy: {best_vall_acc}",
        f" - last_train_accuracy: {last_train_acc}",
        f" - best_checkpoint: `best_model.keras`",
        "",
        "- Evaluate on test set: (`src/evaluate.py` / notebook section Eval)",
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
    Compile and fit model. Artifacts are saved to experiments/<run_name>/

    Returns: (model with best weights restored, history, run_dir)
    """
    set_seed(cfg.seed)
    run_dir = make_run_dir(cfg.run_name, experiments_dir)
    save_config_copy(cfg, run_dir / "config.yaml")

    compile_model(model, cfg)
    callbacks = build_callbacks(run_dir, cfg)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    save_history(history, run_dir)
    write_run_notes(run_dir, cfg, history)

    # Save final weights (after restore_best_weights from EarlyStopping)
    model.save(run_dir / "last_model.keras")

    meta = {
        "run_name": cfg.run_name,
        "model_type": cfg.model_type,
        "best_model": str(run_dir / "best_model.keras"),
        "epochs_ran": len(history.history.get("loss", [])),
        "best_val_accuracy": float(max(history.history.get["val_accuracy"]))
        if "val_accuracy" in history.history
        else None,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return model, history, run_dir