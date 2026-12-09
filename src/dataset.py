"""Dataset scan, reproducible split, and Keras tf.data loaders."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import tensorflow as tf

from src.config import TrainConfig
from src.paths import default_splits_dir


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images_by_class(data_root: Path, class_names: list[str]) -> dict[str, list[Path]]:
    data_root = Path(data_root)
    by_class: dict[str, list[Path]] = {}
    for name in class_names:
        folder = data_root / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Class folder not found: {folder}")
        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        if not files:
            raise FileNotFoundError(f"No images found in: {folder}")
        by_class[name] = files
    return by_class


def count_by_class(by_class: dict[str, list[Path]]) -> dict[str, int]:
    return {k: len(v) for k, v in by_class.items()}


def stratified_split(
    by_class: dict[str, list[Path]],
    data_root: Path,
    class_names: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, int]]]:
    """Split stratified, path saved relative to data_root."""
    data_root = Path(data_root).resolve()
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    splits: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)

    for name in class_names:
        paths = by_class[name][:]
        rng.shuffle(paths)
        n = len(paths)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_test + n_val >= n:
            n_test = max(1, n // 5)
            n_val = max(1, n // 5)

        buckets = {
            "test": paths[:n_test],
            "val": paths[n_test : n_test + n_val],
            "train": paths[n_test + n_val :],
        }
        idx = name_to_idx[name]
        for split_name, split_paths in buckets.items():
            for p in split_paths:
                rel = p.resolve().relative_to(data_root).as_posix()
                splits[split_name].append((rel, idx))

    for split_name in splits:
        rng.shuffle(splits[split_name])
    return splits


def split_summary(splits: dict[str, list[tuple[str, int]]], class_names: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split_name, items in splits.items():
        labels = [y for _, y in items]
        per_class = Counter(labels)
        summary[split_name] = {
            "total": len(items),
            "per_class": {class_names[i]: per_class.get(i, 0) for i in range(len(class_names))},
        }
    return summary


def save_split_manifest(
    splits: dict[str, list[tuple[str, int]]],
    class_names: list[str],
    seed: int,
    out_path: Path,
) -> Path:
    payload = {
        "seed": seed,
        "class_names": class_names,
        "splits": {
            k: [{"path": p, "label": y} for p, y in items]
            for k, items in splits.items()
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_split_manifest(path: Path) -> tuple[list[str], dict[str, list[tuple[str, int]]]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    class_names = payload["class_names"]
    splits = {
        k: [(d["path"], int(d["label"])) for d in items]
        for k, items in payload["splits"].items()
    }
    return class_names, splits


def prepare_splits(
    cfg: TrainConfig,
    data_root: Path,
    splits_dir: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[dict[str, list[tuple[str, int]]], Path]:
    """
    Create or load split. Default file: data/splits/split_seed{seed}.json
    """
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir()
    out_path = splits_dir / f"split_seed{cfg.seed}.json"

    if out_path.exists() and not force_rebuild:
        class_names, splits = load_split_manifest(out_path)
        if class_names != cfg.class_names:
            raise ValueError(
                f"class_names in {out_path} is different from config. "
                "Delete split file or set force_rebuild=True."
            )
        return splits, out_path

    by_class = list_images_by_class(data_root, cfg.class_names)
    splits = stratified_split(
        by_class=by_class,
        data_root=data_root,
        class_names=cfg.class_names,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )
    save_split_manifest(splits, cfg.class_names, cfg.seed, out_path)
    return splits, out_path


def _decode_image(path: tf.Tensor, label: tf.Tensor, image_size: int, training: bool):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0

    if training:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
        image = tf.clip_by_value(image, 0.0, 1.0)

    return image, label


def build_tf_dataset(
    items: list[tuple[str, int]],
    data_root: Path,
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    data_root = Path(data_root)
    abs_paths = [str((data_root / rel).resolve()) for rel, _ in items]
    labels = [y for _, y in items]

    ds = tf.data.Dataset.from_tensor_slices((abs_paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(items), 2000), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p, y: _decode_image(p, y, image_size, training),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def make_datasets(
    cfg: TrainConfig,
    data_root: Path,
    splits: dict[str, list[tuple[str, int]]],
) -> dict[str, tf.data.Dataset]:
    return {
        "train": build_tf_dataset(
            splits["train"], data_root, cfg.image_size, cfg.batch_size, True, cfg.seed
        ),
        "val": build_tf_dataset(
            splits["val"], data_root, cfg.image_size, cfg.batch_size, False, cfg.seed
        ),
        "test": build_tf_dataset(
            splits["test"], data_root, cfg.image_size, cfg.batch_size, False, cfg.seed
        ),
    }