"""Build Keras model: Custom CNN baseline and transfer learning."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import TrainConfig


def build_custom_cnn(num_classes: int, image_size: int) -> keras.Model:
    """
    Build a custom CNN baseline model.
    Conv2d -> BatchNorm -> MaxPool -> Dropout (some blocks) -> Dense.
    Input is assumed already scaled to [0, 1].
    """
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs, outputs, name="custom_cnn")


def _imagenet_preprocess(x: tf.Tensor, app_module) -> tf.Tensor:
    """Preprocess input for ImageNet models."""
    x = x * 255.0
    return app_module.preprocess_input(x)


def build_mobilenet_v2(
    num_classes: int,
    image_size: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> keras.Model:
    weights = "imagenet" if pretrained else None
    base = keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=weights,
    )
    base.trainable = not freeze_backbone

    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.Lambda(
        lambda t: _imagenet_preprocess(t, keras.applications.mobilenet_v2),
        name="mobilenet_preprocess",
    ) (inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="mobilenet_v2")


def build_resnet50(
    num_classes: int,
    image_size: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> keras.Model:
    weights = "imagenet" if pretrained else None
    base = keras.applications.ResNet50(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=weights,
    )
    base.trainable = not freeze_backbone

    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.Lambda(
        lambda t: _imagenet_preprocess(t, keras.applications.resnet50),
        name="resnet_preprocess",
    ) (inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="resnet50")


def build_model(cfg: TrainConfig) -> keras.Model:
    """Factory: choose architecture from cfg.model_type."""
    if cfg.model_type == "custom_cnn":
        return build_custom_cnn(cfg.num_classes, cfg.image_size)
    if cfg.model_type == "mobilenet_v2":
        return build_mobilenet_v2(
            cfg.num_classes, cfg.image_size, cfg.pretrained, cfg.freeze_backbone
        )
    if cfg.model_type == "resnet50":
        return build_resnet50(
            cfg.num_classes, cfg.image_size, cfg.pretrained, cfg.freeze_backbone
        )
    raise ValueError(f"model_type not supported: {cfg.model_type!r}")