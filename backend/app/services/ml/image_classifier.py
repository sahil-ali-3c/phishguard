from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps

from ...config import settings

MODEL_VERSION = "efficientnetb0-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[4]


@lru_cache(maxsize=1)
def _load_model(model_path: str):
    path = Path(model_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                "Screenshot classification is not configured. Train the image model "
                "and set IMAGE_CLASSIFIER_MODEL to its .keras file."
            ),
        )
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="TensorFlow is required for screenshot classification; install project requirements.",
        ) from exc
    return keras.models.load_model(path, compile=False)


def classify_image(image: Image.Image) -> tuple[str, float, str]:
    model = _load_model(settings.IMAGE_CLASSIFIER_MODEL)
    prepared = ImageOps.pad(image.convert("RGB"), (224, 224), color=(0, 0, 0))
    pixels = np.asarray(prepared, dtype=np.float32)
    batch = np.expand_dims(pixels, axis=0)
    prediction = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    if prediction.size != 1 or not np.isfinite(prediction[0]):
        raise RuntimeError("The screenshot model must return one finite phishing probability.")
    phishing_probability = float(prediction[0])
    if not 0 <= phishing_probability <= 1:
        raise RuntimeError("The screenshot model output must be a probability between 0 and 1.")
    if phishing_probability >= 0.5:
        return "PHISHING", phishing_probability, MODEL_VERSION
    return "LEGITIMATE", 1 - phishing_probability, MODEL_VERSION
