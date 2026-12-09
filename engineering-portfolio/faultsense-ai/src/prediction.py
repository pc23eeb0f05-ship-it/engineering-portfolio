from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data_loader import Recording
from .feature_extraction import build_feature_table
from .model_training import validate_artifact


def predict_recording(recording: Recording, artifact: dict[str, Any]) -> dict[str, Any]:
    """Run compatible window-level inference and summarize the recording."""
    validate_artifact(artifact)
    config = artifact["preprocessing"]
    features = build_feature_table(
        [recording],
        window_size=int(config["window_size"]),
        overlap=float(config["overlap"]),
        detrend=bool(config["detrend"]),
        normalize=bool(config["normalize"]),
    )
    columns = list(artifact["feature_columns"])
    missing = [column for column in columns if column not in features.columns]
    if missing:
        raise ValueError("Inference feature schema does not match the trained model. Missing: " + ", ".join(missing))
    X = features[columns].replace([np.inf, -np.inf], np.nan)
    if X.isna().all(axis=1).any():
        raise ValueError("At least one inference window has no usable feature values. Check the signal and sampling frequency.")

    model = artifact["model"]
    predictions = np.asarray(model.predict(X), dtype=str)
    prediction_counts = pd.Series(predictions).value_counts().reindex(artifact["classes"], fill_value=0)
    total_windows = max(1, int(len(predictions)))
    window_distribution = {
        str(label): {"count": int(count), "fraction": float(count / total_windows)}
        for label, count in prediction_counts.items()
    }

    result: dict[str, Any] = {
        "predicted_condition": str(prediction_counts.idxmax()),
        "window_predictions": prediction_counts.astype(int).to_dict(),
        "window_distribution": window_distribution,
        "windows_analysed": int(len(predictions)),
        "probabilities_available": False,
        "class_probabilities": None,
        "input_sampling_rate_hz": float(recording.sampling_rate),
        "training_sampling_rates_hz": list(artifact.get("training_sampling_rates_hz", [])),
        "out_of_reference_features": [],
        "warnings": [],
        "note": "Research demonstration only; model estimates are not a certified industrial safety diagnosis.",
    }

    trained_rates = [float(rate) for rate in artifact.get("training_sampling_rates_hz", [])]
    if trained_rates and not any(np.isclose(recording.sampling_rate, rate, rtol=0, atol=0.5) for rate in trained_rates):
        result["warnings"].append(
            "This sampling frequency was not present in the model's training recordings. Frequency-domain features may not be comparable."
        )

    reference = artifact.get("feature_reference", {})
    outside_features: list[str] = []
    checked_features = 0
    for column in columns:
        bounds = reference.get(column)
        if not isinstance(bounds, dict) or "q01" not in bounds or "q99" not in bounds:
            continue
        values = pd.to_numeric(X[column], errors="coerce").dropna()
        if values.empty:
            continue
        checked_features += 1
        median_value = float(values.median())
        if median_value < float(bounds["q01"]) or median_value > float(bounds["q99"]):
            outside_features.append(column)
    result["out_of_reference_features"] = outside_features
    if checked_features and len(outside_features) / checked_features >= 0.25:
        result["warnings"].append(
            f"{len(outside_features)} of {checked_features} feature medians fall outside the training 1st–99th percentile reference ranges. Treat this prediction cautiously; this is a simple range check, not a validated out-of-distribution detector."
        )

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X), dtype=float)
        if probabilities.ndim == 2 and probabilities.shape[1] == len(artifact["classes"]):
            class_means = probabilities.mean(axis=0)
            class_names = list(getattr(model, "classes_", artifact["classes"]))
            result["class_probabilities"] = {str(label): float(value) for label, value in zip(class_names, class_means)}
            result["probabilities_available"] = True
    return result
