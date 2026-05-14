"""
app/model.py — ML model loading and inference
"""
import os
import pickle
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Manages loading, versioning, and inference for a scikit-learn style model.
    Swap out _load_model() to support any framework (PyTorch, TF, ONNX, etc.)
    """

    def __init__(self, model_path: str = "models/"):
        self.model_path = Path(model_path)
        self._model = None
        self._version = "unknown"
        self._metadata: dict = {}

    # ── Public API ─────────────────────────────────────────────────────────────
    def load(self):
        """Load (or reload) the model from disk."""
        model_file = self._resolve_model_file()
        if model_file is None:
            logger.warning("No model file found at %s — using dummy model", self.model_path)
            self._model = _DummyModel()
            self._version = "dummy-v0"
            self._metadata = {"type": "dummy", "note": "No trained model found"}
            return

        logger.info("Loading model from %s", model_file)
        self._model, self._metadata = _load_pickle(model_file)
        self._version = self._metadata.get("version", model_file.stem)
        logger.info("Model '%s' loaded", self._version)

    def predict(self, features: list[float]) -> dict:
        """Run inference and return prediction + confidence."""
        if self._model is None:
            raise RuntimeError("Model is not loaded")

        X = np.array(features, dtype=np.float32).reshape(1, -1)

        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(X)[0]
            pred = int(np.argmax(proba))
            conf = float(proba[pred])
        else:
            pred = self._model.predict(X)[0]
            conf = 1.0  # regression — no probability

        return {"prediction": pred, "confidence": round(conf, 4)}

    # ── Properties ──────────────────────────────────────────────────────────────
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def version(self) -> str:
        return self._version

    @property
    def metadata(self) -> dict:
        return self._metadata

    # ── Private helpers ─────────────────────────────────────────────────────────
    def _resolve_model_file(self) -> Path | None:
        if not self.model_path.exists():
            return None
        candidates = sorted(self.model_path.glob("*.pkl"), reverse=True)
        return candidates[0] if candidates else None


# ── Helpers ────────────────────────────────────────────────────────────────────
def _load_pickle(path: Path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        model = data.get("model")
        meta = data.get("metadata", {})
    else:
        model = data
        meta = {"version": path.stem}
    return model, meta


class _DummyModel:
    """Placeholder model used when no trained model is present."""

    def predict(self, X):
        return [0] * len(X)

    def predict_proba(self, X):
        return [[0.85, 0.15]] * len(X)
