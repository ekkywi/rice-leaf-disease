"""Load and validate training config from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.paths import default_config_path


ALLOWED_MODEL_TYPES = ("custom_cnn", "mobilenet_v2", "resnet50")


@dataclass
class TrainConfig:
    run_name: str = "baseline_custom_cnn"
    seed: int = 42
    num_classes: int = 10
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 0.001
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    model_type: str = "custom_cnn"
    pretrained: bool = True
    freeze_backbone: bool = True
    early_stopping_patience: int = 5
    class_names: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.class_names:
            raise ValueError("class_names is empty - fill in configs/baseline.yaml")
        if self.num_classes != len(self.class_names):
            raise ValueError(
                f"num_classes={self.num_classes} is not equal to "
                f"len(class_names)={len(self.class_names)}"
            )
        if self.model_type not in ALLOWED_MODEL_TYPES:
            raise ValueError(
                f"model_type={self.model_type!r} is not supported. "
                f"Choose one of: {ALLOWED_MODEL_TYPES}"
            )
        if self.val_ratio <= 0 or self.test_ratio <= 0:
            raise ValueError("val_ratio and test_ratio must be > 0")
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError("val_ratio + test_ratio must be < 1.0 (remaining for train)")
        if self.image_size < 32:
            raise ValueError("image_size is too small")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _filter_known_fields(raw: dict[str, Any]) -> dict[str, Any]:
    known = {f.name for f in fields(TrainConfig)}
    return {k: v for k, v in raw.items() if k in known}


def load_config(
    path: str | Path | None = None,
    **overrides: Any,
) -> TrainConfig:
    """
    Load YAML and apply overrides from notebook.

    Examples:
        cfg = load_config()
        cfg = load_config(epochs=1)  # smoke test
    """
    config_path = Path(path) if path else default_config_path()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML format: {config_path}")

    data = _filter_known_fields(raw)
    for key, value in overrides.items():
        if value is not None and key in {f.name for f in fields(TrainConfig)}:
            data[key] = value

    cfg = TrainConfig(**data)
    cfg.validate()
    return cfg


def save_config_copy(cfg: TrainConfig, dest: str | Path) -> Path:
    """Copy config run to experiments/<run_name>/config.yaml."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
    return dest_path


def make_run_name(prefix: str | None = None) -> str:
    """Unique run folder name, e.g. baseline_custom_cnn_20261214_1410."""
    base = prefix or "run"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{base}_{stamp}"
