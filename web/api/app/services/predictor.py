from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings, get_settings


class Predictor:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.error: str | None = None

        path = settings.model_path.strip()
        if not path:
            self.error = "MODEL_PATH is empty"
            return
        
        model_path = Path(path).expanduser().resolve()
        if not model_path.is_file():
            self.error = f"Model not found: {model_path}"
            return
        
        try:
            import sys
            
            import tensorflow as tf

            repo_root = Path(__file__).resolve().parents[4]
            sys.path.insert(0, str(repo_root))

            from src.model import build_resnet50

            model = build_resnet50(
                num_classes=len(self.settings.class_names),
                image_size=self.settings.image_size,
                pretrained=False,
                freeze_backbone=True,
            )
            model.load_weights(model_path)
            self.model = model
        except Exception as exc:
            self.error = f"Failed to load model: {exc}"

    @property
    def ready(self) -> bool:
        return self.model is not None

    def preprocess(self, image: Image.Image) -> np.ndarray:
        size = self.settings.image_size
        image = image.convert("RGB").resize((size, size))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        if not self.ready:
            raise RuntimeError(self.error or "Model not ready")
        
        probs = self.model.predict(self.preprocess(image), verbose=0)[0]
        names = self.settings.class_names
        idx = int(np.argmax(probs))
        order = np.argsort(probs)[::-1][:top_k]

        return {
            "class": names[idx],
            "confidence": float(probs[idx]),
            "top_k": [
                {"class": names[int(i)], "confidence": float(probs[int(i)])}
                for i in order
            ],
        }


@lru_cache
def get_predictor() -> Predictor:
    return Predictor(get_settings())