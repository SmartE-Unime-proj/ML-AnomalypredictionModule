"""Reproduce the feature order and numeric precision used to train the bearing classifier."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn


def relative_values(series: pd.Series, baseline: float, nyquist: float) -> pd.Series:
    """Compare one feature with its median over the initial calibration period."""
    name = series.name
    signed = name.endswith(("_mean", "_skewness")) and not name.endswith("_abs_mean")
    if signed or name == "hv_correlation" or "bandpower_fraction" in name:
        return series - baseline
    if name.endswith("_hz"):
        return (series - baseline) / nyquist
    if baseline <= 0:
        raise ValueError(f"Calibration requires a positive median for {name}")
    return np.log(np.maximum(series, 1e-12) / baseline)


def summarize(window: np.ndarray) -> np.ndarray:
    """Stack the latest value, mean, population deviation and slope in training order."""
    steps = np.arange(window.shape[1], dtype=np.float32)
    steps -= steps.mean()
    slope = np.einsum("ntf,t->nf", window, steps) / np.sum(steps * steps)
    return np.concatenate([window[:, -1], window.mean(axis=1), window.std(axis=1), slope], axis=1)


class Predictor:
    def __init__(self, model_dir):
        directory = Path(model_dir)
        self.meta = json.loads((directory / "metadata.json").read_text())
        blob = (directory / "model.joblib").read_bytes()
        if hashlib.sha256(blob).hexdigest() != self.meta["model_sha256"]:
            raise RuntimeError("Model checksum mismatch")
        if sklearn.__version__ != self.meta["sklearn_version"]:
            raise RuntimeError("The installed scikit-learn version must match the saved model")

        self.bundle = joblib.load(BytesIO(blob))
        self.names = self.meta["feature_names"]
        self.history = self.meta["history"]
        self.calibration = self.meta["calibration"]
        self.threshold = self.meta["threshold"]
        self.interval = self.meta["profile"]["interval_seconds"]
        self.nyquist = self.meta["profile"]["sampling_hz"] / 2
        if (
            self.bundle["columns"] != self.meta["engineered_columns"]
            or self.bundle["history"] != self.history
            or len(self.bundle["columns"]) != 8 * len(self.names)
            or not 1 <= self.calibration <= self.history
        ):
            raise RuntimeError("Model feature contract mismatch")

    def predict(self, reference, window):
        # The training pipeline cast to float32 only after computing the relative values.
        baseline = pd.DataFrame(reference, columns=self.names).median()
        readings = pd.DataFrame(window, columns=self.names)
        changes = {
            "relative_" + name: relative_values(readings[name], baseline[name], self.nyquist)
            for name in self.names
        }
        features = readings.assign(**changes).to_numpy(dtype=np.float32)
        values = summarize(features[None, :, :])
        if values.shape != (1, len(self.bundle["columns"])) or not np.isfinite(values).all():
            raise ValueError("Invalid engineered features")
        probability = float(self.bundle["model"].predict_proba(values)[0, 1])
        label = int(probability >= self.threshold)
        return {
            "prediction": self.meta["classes"][label],
            "late_life_probability": probability,
            "decision_threshold": self.threshold,
        }
