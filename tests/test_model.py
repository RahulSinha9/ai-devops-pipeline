"""
tests/test_model.py — ModelManager unit tests
"""
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.model import ModelManager


def _create_dummy_pkl(directory: str) -> Path:
    """Helper: train a tiny model and save it as a .pkl"""
    X = np.random.rand(50, 4)
    y = (X[:, 0] > 0.5).astype(int)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=5, random_state=0)),
    ])
    pipeline.fit(X, y)

    payload = {
        "model": pipeline,
        "metadata": {"version": "test-v1", "accuracy": 0.99},
    }
    model_file = Path(directory) / "model_test-v1.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(payload, f)
    return model_file


class TestModelManagerDummy:
    """Tests with no real model file (uses DummyModel)"""

    def test_load_creates_dummy(self, tmp_path):
        manager = ModelManager(model_path=str(tmp_path / "nonexistent"))
        manager.load()
        assert manager.is_loaded

    def test_dummy_predict_returns_dict(self, tmp_path):
        manager = ModelManager(model_path=str(tmp_path / "nonexistent"))
        manager.load()
        result = manager.predict([1.0, 2.0, 3.0, 4.0])
        assert "prediction" in result
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0

    def test_dummy_version(self, tmp_path):
        manager = ModelManager(model_path=str(tmp_path / "nonexistent"))
        manager.load()
        assert manager.version == "dummy-v0"


class TestModelManagerReal:
    """Tests with a real trained model file"""

    def test_load_real_model(self, tmp_path):
        _create_dummy_pkl(str(tmp_path))
        manager = ModelManager(model_path=str(tmp_path))
        manager.load()
        assert manager.is_loaded
        assert manager.version == "test-v1"

    def test_predict_shape(self, tmp_path):
        _create_dummy_pkl(str(tmp_path))
        manager = ModelManager(model_path=str(tmp_path))
        manager.load()
        result = manager.predict([0.1, 0.2, 0.3, 0.4])
        assert isinstance(result["prediction"], (int, float))
        assert 0.0 <= result["confidence"] <= 1.0

    def test_metadata_populated(self, tmp_path):
        _create_dummy_pkl(str(tmp_path))
        manager = ModelManager(model_path=str(tmp_path))
        manager.load()
        assert manager.metadata.get("version") == "test-v1"

    def test_predict_before_load_raises(self, tmp_path):
        manager = ModelManager(model_path=str(tmp_path))
        # Don't call load()
        with pytest.raises(RuntimeError, match="not loaded"):
            manager.predict([1.0, 2.0])
