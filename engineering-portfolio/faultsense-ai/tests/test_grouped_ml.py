import numpy as np
import pandas as pd
import pytest

from src.demo_data import make_synthetic_demo_recordings
from src.evaluation import grouped_holdout_split
from src.feature_extraction import build_feature_table
from src.model_training import load_model, save_model, train_model
from src.prediction import predict_recording


def test_grouped_split_keeps_recordings_disjoint_and_classes_in_both():
    records = make_synthetic_demo_recordings(recordings_per_class=4, sampling_rate=3000, duration_seconds=0.8, seed=9)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    split = grouped_holdout_split(frame, test_size=0.25, random_state=13)
    assert set(split.train_groups).isdisjoint(split.test_groups)
    assert set(frame.iloc[split.train_indices]["label"]) == set(frame["label"])
    assert set(frame.iloc[split.test_indices]["label"]) == set(frame["label"])


def test_grouped_split_rejects_one_recording_per_class():
    frame = pd.DataFrame({
        "label": ["Healthy", "Healthy", "Inner Race Fault", "Inner Race Fault"],
        "recording_id": ["a", "a", "b", "b"],
        "rms": [0.2, 0.3, 0.4, 0.5],
    })
    with pytest.raises(ValueError, match="at least two independent recordings"):
        grouped_holdout_split(frame)


def test_model_training_prediction_and_serialization(tmp_path):
    records = make_synthetic_demo_recordings(recordings_per_class=4, sampling_rate=3000, duration_seconds=0.8, seed=10)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    artifact, metrics, report = train_model(
        frame, model_name="Random Forest", test_size=0.25, random_state=22,
        params={"n_estimators": 30},
        preprocessing={"window_size": 256, "overlap": 0.5, "detrend": True, "normalize": False},
    )
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert "Healthy" in report.index
    assert metrics["grouped_cross_validation"]["folds"] >= 2
    assert metrics["grouped_cross_validation"]["strategy"].startswith("StratifiedGroupKFold by recording_id")
    for fold in metrics["grouped_cross_validation"]["fold_details"]:
        assert set(fold["train_recording_ids"]).isdisjoint(fold["validation_recording_ids"])
    path = save_model(artifact, tmp_path / "demo.joblib")
    loaded = load_model(path)
    result = predict_recording(records[0], loaded)
    assert result["predicted_condition"] in loaded["classes"]
    assert result["windows_analysed"] > 0
    assert result["probabilities_available"]


def test_grouped_split_rejects_recording_id_label_conflicts():
    frame = pd.DataFrame({
        "label": ["Healthy", "Ball Fault", "Healthy", "Healthy"],
        "recording_id": ["same", "same", "h2", "h3"],
        "rms": [0.1, 0.8, 0.2, 0.3],
    })
    with pytest.raises(ValueError, match="multiple fault labels"):
        grouped_holdout_split(frame)


def test_all_four_classifiers_can_train_on_deterministic_features():
    from src.model_training import MODEL_NAMES, make_estimator

    x = pd.DataFrame({"rms": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85], "centroid": [10, 11, 80, 90, 12, 85]})
    y = np.array(["Healthy", "Healthy", "Ball Fault", "Ball Fault", "Healthy", "Ball Fault"])
    for name in MODEL_NAMES:
        estimator = make_estimator(name, random_state=4, params={"n_estimators": 20} if name in {"Random Forest", "Gradient Boosting"} else None)
        estimator.fit(x, y)
        assert set(estimator.predict(x)).issubset(set(y))


def test_inference_reports_sampling_rate_mismatch_and_window_distribution(tmp_path):
    records = make_synthetic_demo_recordings(recordings_per_class=4, sampling_rate=3000, duration_seconds=0.8, seed=17)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    artifact, _, _ = train_model(
        frame, model_name="Random Forest", test_size=0.25, random_state=14,
        params={"n_estimators": 20},
        preprocessing={"window_size": 256, "overlap": 0.5, "detrend": True, "normalize": False},
        run_grouped_cv=False,
    )
    from src.data_loader import Recording
    new_recording = Recording("new-recording", records[0].signal, 6000, None, "new.csv", "CSV signal", {"provenance": "user_inference"})
    result = predict_recording(new_recording, artifact)
    assert result["windows_analysed"] > 0
    assert sum(row["count"] for row in result["window_distribution"].values()) == result["windows_analysed"]
    assert any("sampling frequency" in warning.lower() for warning in result["warnings"])


def test_artifact_rejects_incompatible_feature_schema():
    from src.model_training import validate_artifact

    records = make_synthetic_demo_recordings(recordings_per_class=4, sampling_rate=3000, duration_seconds=0.8, seed=18)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    artifact, _, _ = train_model(frame, params={"n_estimators": 10}, preprocessing={"window_size": 256}, run_grouped_cv=False)
    invalid = dict(artifact)
    invalid["feature_schema_version"] = -1
    with pytest.raises(ValueError, match="feature schema"):
        validate_artifact(invalid)


def test_grouped_split_rejects_blank_recording_ids():
    frame = pd.DataFrame({
        "label": ["Healthy", "Healthy", "Ball Fault", "Ball Fault"],
        "recording_id": [" ", "h2", "b1", "b2"],
        "rms": [0.1, 0.2, 0.8, 0.9],
    })
    with pytest.raises(ValueError, match="non-empty label and recording ID"):
        grouped_holdout_split(frame)


def test_model_artifacts_record_comparable_evaluation_signatures():
    records = make_synthetic_demo_recordings(recordings_per_class=3, sampling_rate=3000, duration_seconds=0.7, seed=40)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    common = {
        "test_size": 0.25,
        "random_state": 61,
        "preprocessing": {"window_size": 256, "overlap": 0.5, "detrend": True, "normalize": False},
        "run_grouped_cv": False,
    }
    rf_artifact, _, _ = train_model(frame, model_name="Random Forest", params={"n_estimators": 10}, **common)
    lr_artifact, _, _ = train_model(frame, model_name="Logistic Regression", **common)
    other_split_artifact, _, _ = train_model(
        frame, model_name="Logistic Regression", random_state=62,
        test_size=0.25,
        preprocessing=common["preprocessing"],
        run_grouped_cv=False,
    )
    assert rf_artifact["evaluation_signature"] == lr_artifact["evaluation_signature"]
    assert rf_artifact["evaluation_signature"] != other_split_artifact["evaluation_signature"]


def test_estimator_rejects_unknown_or_invalid_parameters():
    from src.model_training import make_estimator

    with pytest.raises(ValueError, match="Unsupported parameter"):
        make_estimator("Random Forest", params={"tree_count": 10})
    with pytest.raises(ValueError, match="positive integer"):
        make_estimator("Random Forest", params={"n_estimators": 2.5})


def test_train_model_rejects_invalid_preprocessing_and_unknown_labels():
    records = make_synthetic_demo_recordings(recordings_per_class=3, sampling_rate=3000, duration_seconds=0.7, seed=41)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    with pytest.raises(ValueError, match="window size must be an integer"):
        train_model(frame, preprocessing={"window_size": 256.5}, run_grouped_cv=False)
    bad_labels = frame.copy()
    bad_labels.loc[bad_labels.index[0], "label"] = "Unknown Bearing State"
    # Use a whole recording so the group remains internally label-consistent.
    bad_labels.loc[bad_labels["recording_id"] == bad_labels.loc[0, "recording_id"], "label"] = "Unknown Bearing State"
    with pytest.raises(ValueError, match="Unsupported training label"):
        train_model(bad_labels, preprocessing={"window_size": 256}, run_grouped_cv=False)


def test_model_artifact_preserves_per_recording_metadata_manifest():
    records = make_synthetic_demo_recordings(recordings_per_class=3, sampling_rate=3000, duration_seconds=0.7, seed=42)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    artifact, _, _ = train_model(
        frame,
        model_name="Random Forest",
        params={"n_estimators": 10},
        preprocessing={"window_size": 256, "overlap": 0.5},
        run_grouped_cv=False,
    )
    assert set(artifact["recording_metadata_by_id"]) == {record.recording_id for record in records}
    sample = next(iter(artifact["recording_metadata_by_id"].values()))
    assert "sampling_rate_hz" in sample
    assert "provenance" in sample
    assert sample["window_count"] > 0
    assert "scipy" in artifact["software_environment"]


def test_all_four_classifiers_complete_grouped_training_pipeline():
    records = make_synthetic_demo_recordings(recordings_per_class=3, sampling_rate=3000, duration_seconds=0.7, seed=43)
    frame = build_feature_table(records, window_size=256, overlap=0.5)
    configs = {
        "Logistic Regression": {},
        "Random Forest": {"n_estimators": 12},
        "Support Vector Machine": {"C": 1.0, "kernel": "linear"},
        "Gradient Boosting": {"n_estimators": 12, "learning_rate": 0.05},
    }
    for model_name, params in configs.items():
        artifact, metrics, _ = train_model(
            frame,
            model_name=model_name,
            params=params,
            test_size=0.25,
            random_state=17,
            preprocessing={"window_size": 256, "overlap": 0.5},
            run_grouped_cv=False,
        )
        assert artifact["model_name"] == model_name
        assert set(metrics["labels"]) == set(artifact["classes"])
        assert set(artifact["training_recordings"]).isdisjoint(artifact["holdout_recordings"])


def test_dataset_fingerprint_includes_sensor_and_source_metadata():
    from src.model_training import _dataset_fingerprint

    records = make_synthetic_demo_recordings(recordings_per_class=2, sampling_rate=3000, duration_seconds=0.2, seed=77)
    frame = build_feature_table(records, window_size=128, overlap=0.0)
    columns = ["rms", "spectral_energy"]
    prep = {"window_size": 128, "overlap": 0.0, "detrend": True, "normalize": False}
    original = _dataset_fingerprint(frame, columns, prep)
    changed_sensor = frame.copy()
    changed_sensor.loc[changed_sensor.index[0], "sensor"] = "FE"
    changed_name = frame.copy()
    changed_name.loc[changed_name.index[0], "source_name"] = "renamed-source.mat"
    assert _dataset_fingerprint(changed_sensor, columns, prep) != original
    assert _dataset_fingerprint(changed_name, columns, prep) != original
