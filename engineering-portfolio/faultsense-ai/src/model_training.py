from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import sklearn
import scipy

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .evaluation import calculate_metrics, grouped_holdout_split
from .feature_extraction import FEATURE_SCHEMA_VERSION, feature_columns

MODEL_NAMES = ("Logistic Regression", "Random Forest", "Support Vector Machine", "Gradient Boosting")
ARTIFACT_SCHEMA_VERSION = 2


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer.")
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return number


def _finite_positive(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number.") from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return number


def make_estimator(name: str, random_state: int = 42, params: dict[str, Any] | None = None) -> Pipeline:
    if params is None:
        params = {}
    if not isinstance(params, dict) or not all(isinstance(key, str) for key in params):
        raise ValueError("Classifier parameters must be supplied as a dictionary with string keys.")
    allowed_parameters = {
        "Logistic Regression": {"C", "max_iter"},
        "Random Forest": {"n_estimators", "max_depth", "min_samples_leaf"},
        "Support Vector Machine": {"C", "kernel"},
        "Gradient Boosting": {"n_estimators", "learning_rate", "max_depth"},
    }
    if name not in allowed_parameters:
        raise ValueError(f"Unknown classifier '{name}'. Choose from {', '.join(MODEL_NAMES)}.")
    unexpected = set(params) - allowed_parameters[name]
    if unexpected:
        raise ValueError(f"Unsupported parameter(s) for {name}: {', '.join(sorted(unexpected))}.")
    if name == "Logistic Regression":
        c_value = _finite_positive(params.get("C", 1.0), "Logistic Regression C")
        max_iter = _positive_integer(params.get("max_iter", 2000), "Logistic Regression max_iter")
        classifier = LogisticRegression(C=c_value, max_iter=max_iter, class_weight="balanced", random_state=random_state)
        scale = True
    elif name == "Random Forest":
        n_estimators = _positive_integer(params.get("n_estimators", 300), "Random Forest estimator count")
        min_leaf = _positive_integer(params.get("min_samples_leaf", 1), "Random Forest minimum leaf size")
        max_depth = params.get("max_depth", None)
        if max_depth is not None:
            max_depth = _positive_integer(max_depth, "Random Forest max_depth")
        classifier = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_leaf,
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1,
        )
        scale = False
    elif name == "Support Vector Machine":
        c_value = _finite_positive(params.get("C", 2.0), "SVM C")
        kernel = str(params.get("kernel", "rbf"))
        if kernel not in {"rbf", "linear", "poly", "sigmoid"}:
            raise ValueError("SVM kernel must be one of rbf, linear, poly or sigmoid.")
        classifier = SVC(C=c_value, kernel=kernel, probability=True, class_weight="balanced", random_state=random_state)
        scale = True
    elif name == "Gradient Boosting":
        n_estimators = _positive_integer(params.get("n_estimators", 150), "Gradient Boosting estimator count")
        learning_rate = _finite_positive(params.get("learning_rate", 0.05), "Gradient Boosting learning rate")
        max_depth = _positive_integer(params.get("max_depth", 2), "Gradient Boosting tree depth")
        classifier = GradientBoostingClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate,
            max_depth=max_depth, random_state=random_state,
        )
        scale = False

    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def _feature_reference(X_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    reference: dict[str, dict[str, float]] = {}
    for column in X_train.columns:
        values = pd.to_numeric(X_train[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        reference[column] = {
            "q01": float(values.quantile(0.01)),
            "q99": float(values.quantile(0.99)),
            "median": float(values.median()),
        }
    return reference


def _recording_manifest(features: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Preserve per-acquisition metadata needed to audit a trained artifact."""
    manifest: dict[str, dict[str, Any]] = {}
    metadata_columns = ("sampling_rate_hz", "motor_rpm", "sensor", "provenance", "source_identifier", "source_name")
    for recording_id, group in features.groupby("recording_id", sort=True, dropna=False):
        entry: dict[str, Any] = {
            "label": str(group["label"].iloc[0]),
            "window_count": int(len(group)),
        }
        for column in metadata_columns:
            if column not in group.columns:
                continue
            values = group[column].dropna().unique().tolist()
            normalised = sorted({value.item() if isinstance(value, np.generic) else value for value in values}, key=str)
            if normalised:
                entry[column] = normalised
        manifest[str(recording_id)] = entry
    return manifest


def _dataset_fingerprint(features: pd.DataFrame, columns: list[str], preprocessing: dict[str, Any]) -> str:
    """Hash source identity and extracted feature values, not just filenames/labels."""
    identity_columns = [column for column in ["recording_id", "source_identifier", "source_name", "label", "sampling_rate_hz", "motor_rpm", "sensor", "provenance"] if column in features]
    identity = features[identity_columns].astype(str).to_dict(orient="records")
    payload = {"identity": identity, "feature_columns": columns, "preprocessing": preprocessing, "rows": int(len(features))}
    digest = sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
    # Include numeric feature values so replacing a source file under the same name changes the fingerprint.
    feature_hashes = pd.util.hash_pandas_object(features[columns], index=False).to_numpy(dtype=np.uint64)
    digest.update(feature_hashes.tobytes())
    return digest.hexdigest()


def train_model(
    features: pd.DataFrame,
    model_name: str = "Random Forest",
    test_size: float = 0.25,
    random_state: int = 42,
    params: dict[str, Any] | None = None,
    preprocessing: dict[str, Any] | None = None,
    run_grouped_cv: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("There are no feature rows to train on.")
    try:
        test_fraction = float(test_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("Holdout fraction must be between 0.10 and 0.50.") from exc
    if not np.isfinite(test_fraction) or not 0.10 <= test_fraction <= 0.50:
        raise ValueError("Holdout fraction must be between 0.10 and 0.50.")
    if preprocessing is not None and not isinstance(preprocessing, dict):
        raise ValueError("Preprocessing settings must be supplied as a dictionary.")
    required = {"label", "recording_id"}
    if not required.issubset(features.columns):
        raise ValueError("Feature table must include label and recording_id columns.")
    if features["label"].isna().any():
        raise ValueError("Some feature windows are unlabelled. Assign a supported fault label before training.")
    from .data_loader import FAULT_CLASSES
    observed_labels = features["label"].astype(str).str.strip()
    unsupported_labels = sorted(set(observed_labels) - set(FAULT_CLASSES))
    if unsupported_labels:
        raise ValueError("Unsupported training label(s): " + ", ".join(unsupported_labels) + ". Use the four documented bearing classes.")
    if observed_labels.eq("").any():
        raise ValueError("Some feature windows contain an empty fault label.")
    if features["recording_id"].isna().any() or features["recording_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Some feature windows have no recording ID. Correct recording identity before training.")
    columns = feature_columns(features)
    if not columns:
        raise ValueError("No numeric input features were found.")
    X = features[columns].replace([np.inf, -np.inf], np.nan)
    if X.dropna(how="all").empty:
        raise ValueError("All feature values are missing or non-finite.")
    y = observed_labels.reset_index(drop=True)
    groups = features["recording_id"].astype(str).str.strip().reset_index(drop=True)
    clean_features = features.copy().reset_index(drop=True)
    clean_features["recording_id"] = groups
    clean_features["label"] = y

    raw_preprocessing = preprocessing or {}
    raw_window_size = raw_preprocessing.get("window_size", 2048)
    if isinstance(raw_window_size, (bool, np.bool_)) or not isinstance(raw_window_size, (int, np.integer)) or raw_window_size < 32:
        raise ValueError("Preprocessing window size must be an integer of at least 32 samples.")
    try:
        overlap_value = float(raw_preprocessing.get("overlap", 0.5))
    except (TypeError, ValueError) as exc:
        raise ValueError("Preprocessing overlap must be finite and in the range [0, 1).") from exc
    detrend_value = raw_preprocessing.get("detrend", True)
    normalize_value = raw_preprocessing.get("normalize", False)
    if not isinstance(detrend_value, (bool, np.bool_)) or not isinstance(normalize_value, (bool, np.bool_)):
        raise ValueError("Preprocessing detrend and normalize settings must be boolean values.")
    preprocessing_config = {
        "window_size": int(raw_window_size),
        "overlap": overlap_value,
        "detrend": bool(detrend_value),
        "normalize": bool(normalize_value),
    }
    if not np.isfinite(preprocessing_config["overlap"]) or not 0 <= preprocessing_config["overlap"] < 1:
        raise ValueError("Preprocessing overlap must be finite and in the range [0, 1).")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)) or random_state < 0:
        raise ValueError("Random seed must be a non-negative integer.")

    split = grouped_holdout_split(clean_features, test_fraction, int(random_state))
    X_train = X.iloc[split.train_indices]
    empty_training_features = X_train.columns[X_train.isna().all(axis=0)].tolist()
    if empty_training_features:
        raise ValueError("These features contain no finite values in the training recordings: " + ", ".join(empty_training_features) + ". Add valid recordings or remove the unusable feature columns.")
    estimator = make_estimator(model_name, int(random_state), params)
    estimator.fit(X_train, y.iloc[split.train_indices])
    predictions = estimator.predict(X.iloc[split.test_indices])
    labels = sorted(y.unique().tolist())
    metrics = calculate_metrics(y.iloc[split.test_indices].to_numpy(), predictions, labels)
    metrics.update({
        "test_recordings": list(split.test_groups),
        "train_recordings": list(split.train_groups),
        "train_windows": int(len(split.train_indices)),
        "test_windows": int(len(split.test_indices)),
        "train_class_recordings": split.train_class_recordings,
        "test_class_recordings": split.test_class_recordings,
        "train_class_windows": split.train_class_windows,
        "test_class_windows": split.test_class_windows,
        "recordings_per_class": clean_features[["recording_id", "label"]].drop_duplicates().groupby("label")["recording_id"].nunique().astype(int).to_dict(),
        "windows_per_class": clean_features["label"].value_counts().astype(int).to_dict(),
        "split_strategy": "Class-stratified recording-level holdout; complete recording_id groups only",
    })

    if run_grouped_cv:
        group_counts = clean_features[["recording_id", "label"]].drop_duplicates().groupby("label")["recording_id"].nunique()
        n_splits = min(5, int(group_counts.min()))
        if n_splits >= 2:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(random_state))
            cv_indices = list(splitter.split(X, y, groups))
            valid_folds = [
                (train_idx, valid_idx)
                for train_idx, valid_idx in cv_indices
                if set(y.iloc[train_idx]) == set(labels)
                and set(y.iloc[valid_idx]) == set(labels)
                and set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[valid_idx]))
            ]
            if len(valid_folds) == n_splits:
                cv_result = cross_validate(
                    make_estimator(model_name, int(random_state), params), X, y,
                    cv=valid_folds,
                    scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
                    n_jobs=1,
                    return_train_score=False,
                    error_score="raise",
                )
                fold_details = []
                for fold_number, ((train_idx, valid_idx), accuracy, f1_weighted) in enumerate(
                    zip(valid_folds, cv_result["test_accuracy"], cv_result["test_f1_weighted"]),
                    start=1,
                ):
                    fold_train_rows = clean_features.iloc[train_idx]
                    fold_valid_rows = clean_features.iloc[valid_idx]
                    fold_details.append({
                        "fold": fold_number,
                        "accuracy": float(accuracy),
                        "f1_weighted": float(f1_weighted),
                        "train_windows": int(len(train_idx)),
                        "validation_windows": int(len(valid_idx)),
                        "train_recording_ids": sorted(fold_train_rows["recording_id"].astype(str).unique().tolist()),
                        "validation_recording_ids": sorted(fold_valid_rows["recording_id"].astype(str).unique().tolist()),
                        "train_class_recordings": fold_train_rows[["recording_id", "label"]].drop_duplicates().groupby("label")["recording_id"].nunique().astype(int).to_dict(),
                        "validation_class_recordings": fold_valid_rows[["recording_id", "label"]].drop_duplicates().groupby("label")["recording_id"].nunique().astype(int).to_dict(),
                    })
                metrics["grouped_cross_validation"] = {
                    "status": "completed",
                    "folds": n_splits,
                    "accuracy_mean": float(np.mean(cv_result["test_accuracy"])),
                    "accuracy_std": float(np.std(cv_result["test_accuracy"])),
                    "f1_weighted_mean": float(np.mean(cv_result["test_f1_weighted"])),
                    "f1_weighted_std": float(np.std(cv_result["test_f1_weighted"])),
                    "fold_details": fold_details,
                    "strategy": "StratifiedGroupKFold by recording_id; imputation/scaling fitted within each fold",
                }
            else:
                metrics["grouped_cross_validation"] = {
                    "status": "not_run",
                    "reason": "Could not form every fold with every class represented in both training and validation partitions.",
                }
        else:
            metrics["grouped_cross_validation"] = {
                "status": "not_run",
                "reason": "Fewer than two independent recordings are available for at least one class.",
            }
    else:
        metrics["grouped_cross_validation"] = {"status": "not_requested"}

    class_report = pd.DataFrame(metrics["classification_report"]).T
    train_rows = features.iloc[split.train_indices]
    sampling_rates = sorted({float(value) for value in train_rows["sampling_rate_hz"].dropna().unique()}) if "sampling_rate_hz" in train_rows else []
    provenance = features["provenance"].fillna("unknown").value_counts().to_dict() if "provenance" in features else {"unknown": len(features)}
    training_provenance = train_rows["provenance"].fillna("unknown").value_counts().to_dict() if "provenance" in train_rows else {"unknown": len(train_rows)}
    source_ids = sorted(set(train_rows["source_identifier"].dropna().astype(str))) if "source_identifier" in train_rows else []
    all_source_ids = sorted(set(features["source_identifier"].dropna().astype(str))) if "source_identifier" in features else []
    recording_labels = clean_features[["recording_id", "label"]].drop_duplicates()
    environment = {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }
    dataset_fingerprint = _dataset_fingerprint(features, columns, preprocessing_config)
    evaluation_identity = {
        "dataset_fingerprint": dataset_fingerprint,
        "random_state": int(random_state),
        "test_size_requested": test_fraction,
        "training_recordings": list(split.train_groups),
        "holdout_recordings": list(split.test_groups),
    }
    evaluation_signature = sha256(json.dumps(evaluation_identity, sort_keys=True).encode("utf-8")).hexdigest()
    artifact = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_name": model_name,
        "model": estimator,
        "feature_columns": columns,
        "classes": list(estimator.named_steps["classifier"].classes_),
        "preprocessing": preprocessing_config,
        **preprocessing_config,
        "training_sampling_rates_hz": sampling_rates,
        "feature_reference": _feature_reference(X.iloc[split.train_indices]),
        "dataset_provenance": provenance,
        "training_provenance": training_provenance,
        "dataset_source_identifiers": all_source_ids,
        "training_source_identifiers": source_ids,
        "training_recordings": list(split.train_groups),
        "holdout_recordings": list(split.test_groups),
        "dataset_recording_class_counts": recording_labels.groupby("label")["recording_id"].nunique().astype(int).to_dict(),
        "dataset_window_class_counts": clean_features["label"].value_counts().astype(int).to_dict(),
        "recording_metadata_by_id": _recording_manifest(clean_features),
        "dataset_window_count": int(len(features)),
        "fitted_training_window_count": int(len(split.train_indices)),
        "dataset_fingerprint": dataset_fingerprint,
        "evaluation_signature": evaluation_signature,
        "test_size_requested": test_fraction,
        "software_environment": environment,
        "split_strategy": metrics["split_strategy"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": int(random_state),
        "model_parameters": dict(params or {}),
        "evaluation_metrics": metrics,
    }
    return artifact, metrics, class_report


def save_model(artifact: dict[str, Any], path: str | Path) -> Path:
    validate_artifact(artifact)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return destination


def validate_artifact(artifact: Any) -> dict[str, Any]:
    required = {
        "schema_version", "feature_schema_version", "model", "feature_columns", "classes",
        "preprocessing", "feature_reference", "training_sampling_rates_hz",
    }
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError("The selected file is not a compatible FaultSense AI v2 model artifact.")
    if artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError("This model artifact uses an older or unsupported schema. Retrain the model with this project version.")
    if artifact.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("Model feature schema does not match this project version. Retrain the model before inference.")
    preprocessing = artifact.get("preprocessing")
    if not isinstance(preprocessing, dict):
        raise ValueError("Model artifact has no valid preprocessing configuration.")
    window_size = preprocessing.get("window_size")
    overlap = preprocessing.get("overlap")
    if not isinstance(window_size, int) or window_size < 32 or not isinstance(overlap, (int, float)) or not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Model artifact contains invalid preprocessing window settings.")
    if not isinstance(preprocessing.get("detrend"), bool) or not isinstance(preprocessing.get("normalize"), bool):
        raise ValueError("Model artifact is missing valid detrending/normalization settings.")
    columns = artifact.get("feature_columns")
    if not isinstance(columns, list) or not columns or not all(isinstance(column, str) for column in columns):
        raise ValueError("Model artifact has an empty or invalid feature schema.")
    if len(columns) != len(set(columns)):
        raise ValueError("Model artifact contains duplicate feature names.")
    forbidden_features = {"label", "recording_id", "window_index", "source_name", "sampling_rate_hz", "motor_rpm", "sensor", "provenance", "source_identifier"}
    if forbidden_features.intersection(columns):
        raise ValueError("Model artifact feature schema contains target or recording-metadata columns.")
    classes = artifact.get("classes")
    if not isinstance(classes, list) or len(classes) < 2:
        raise ValueError("Model artifact does not contain at least two trained classes.")
    if not hasattr(artifact.get("model"), "predict"):
        raise ValueError("Model artifact does not contain a compatible fitted estimator.")
    if not hasattr(artifact.get("model"), "named_steps") or "classifier" not in artifact["model"].named_steps:
        raise ValueError("Model artifact estimator pipeline is incompatible with FaultSense AI.")
    model_classes = list(getattr(artifact["model"], "classes_", []))
    if model_classes and [str(value) for value in model_classes] != [str(value) for value in classes]:
        raise ValueError("Model artifact class metadata does not match the fitted estimator.")
    expected_features = getattr(artifact["model"], "n_features_in_", len(columns))
    if int(expected_features) != len(columns):
        raise ValueError("Model artifact feature count does not match its fitted estimator.")
    feature_reference = artifact.get("feature_reference")
    if not isinstance(feature_reference, dict):
        raise ValueError("Model artifact feature reference is invalid.")
    for column in columns:
        bounds = feature_reference.get(column)
        if not isinstance(bounds, dict) or not {"q01", "q99", "median"}.issubset(bounds):
            raise ValueError(f"Model artifact is missing the training reference range for feature '{column}'.")
        try:
            q01, q99, median = float(bounds["q01"]), float(bounds["q99"]), float(bounds["median"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Model artifact has an invalid training reference range for feature '{column}'.") from exc
        if not all(np.isfinite(value) for value in (q01, q99, median)) or q01 > q99:
            raise ValueError(f"Model artifact has a non-finite or inverted training reference range for feature '{column}'.")
    rates = artifact.get("training_sampling_rates_hz")
    try:
        rates_valid = isinstance(rates, list) and all(np.isfinite(float(rate)) and float(rate) > 0 for rate in rates)
    except (TypeError, ValueError):
        rates_valid = False
    if not rates_valid:
        raise ValueError("Model artifact training sampling-rate metadata is invalid.")
    return artifact


def load_model(path: str | Path) -> dict[str, Any]:
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise ValueError(f"Could not load model file: {exc}") from exc
    return validate_artifact(artifact)
