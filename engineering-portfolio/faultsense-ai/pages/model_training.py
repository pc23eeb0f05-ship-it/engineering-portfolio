from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance

from src.data_loader import validate_recordings
from src.evaluation import grouped_holdout_split
from src.feature_extraction import build_feature_table, feature_columns
from src.model_training import MODEL_NAMES, save_model, train_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def render() -> None:
    st.title("Model Training")
    st.caption("Train classical machine-learning classifiers using recording-disjoint evaluation.")
    records = st.session_state.get("recordings", [])
    if not records:
        st.info("Load labelled recordings in Dataset Explorer first.")
        return
    try:
        validate_recordings(records)
    except ValueError as exc:
        st.error(str(exc))
        st.warning("Correct conflicting acquisition IDs or labels in Dataset Explorer before training.")
        return

    unlabelled = [record.recording_id for record in records if record.label is None]
    labelled = [record for record in records if record.label is not None]
    if unlabelled:
        st.warning(f"Training excludes {len(unlabelled)} unlabelled recording(s): {', '.join(unlabelled[:5])}")
    if len(labelled) < 2:
        st.error("At least two labelled recordings are required. The grouped split also requires at least two independent recordings per class.")
        return

    independent_groups = pd.DataFrame([{"recording_id": record.recording_id, "label": record.label} for record in labelled]).drop_duplicates()
    recording_class_counts = independent_groups.groupby("label")["recording_id"].nunique().astype(int).to_dict()
    class_summary = pd.DataFrame([{"Fault class": label, "Independent recordings": count} for label, count in sorted(recording_class_counts.items())])
    st.subheader("Training data readiness")
    st.dataframe(class_summary, hide_index=True, use_container_width=True)
    sparse = {label: count for label, count in recording_class_counts.items() if count < 2}
    if sparse:
        st.error("A grouped holdout cannot be created because these classes have fewer than two independent recordings: " + ", ".join(f"{label}: {count}" for label, count in sparse.items()))
        return

    with st.form("training_form"):
        a, b, c = st.columns(3)
        model_name = a.selectbox("Classifier", MODEL_NAMES, index=1)
        window_size = b.selectbox("Window size (samples)", [256, 512, 1024, 2048, 4096, 8192], index=3)
        overlap = c.slider("Window overlap", 0.0, 0.9, 0.5, 0.05)
        d, e, f = st.columns(3)
        test_size = d.slider("Holdout fraction", 0.1, 0.5, 0.25, 0.05)
        random_state = e.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
        detrend = f.checkbox("Remove signal mean", value=True)
        normalize = st.checkbox("Z-score normalize each recording", value=False)
        run_grouped_cv = st.checkbox("Run grouped cross-validation when supported", value=True)
        params = {}
        if model_name in ("Random Forest", "Gradient Boosting"):
            p, q = st.columns(2)
            params["n_estimators"] = p.slider("Number of estimators", 50, 500, 200, 25)
            if model_name == "Random Forest":
                params["min_samples_leaf"] = q.slider("Minimum samples per leaf", 1, 10, 1)
            else:
                params["learning_rate"] = q.select_slider("Learning rate", options=[0.01, 0.03, 0.05, 0.1, 0.2], value=0.05)
                params["max_depth"] = st.slider("Tree depth", 1, 5, 2)
        elif model_name in ("Logistic Regression", "Support Vector Machine"):
            default_c = 1.0 if model_name == "Logistic Regression" else 2.0
            params["C"] = st.select_slider("Regularization C", options=[0.01, 0.1, 1.0, 2.0, 5.0, 10.0], value=default_c)
            if model_name == "Support Vector Machine":
                params["kernel"] = st.selectbox("SVM kernel", ["rbf", "linear"])
        submitted = st.form_submit_button("Train and evaluate model", type="primary")

    if submitted:
        try:
            with st.spinner("Extracting windows, validating groups and training the classifier..."):
                settings = {"window_size": window_size, "overlap": overlap, "detrend": detrend, "normalize": normalize}
                frame = build_feature_table(labelled, window_size, overlap, detrend, normalize)
                artifact, metrics, report = train_model(
                    frame,
                    model_name,
                    test_size=float(test_size),
                    random_state=int(random_state),
                    params=params,
                    preprocessing=settings,
                    run_grouped_cv=run_grouped_cv,
                )
                split = grouped_holdout_split(frame, test_size=float(test_size), random_state=int(random_state))
                columns = feature_columns(frame)
                X_test = frame.iloc[split.test_indices][columns].replace([float("inf"), -float("inf")], float("nan"))
                y_test = frame.iloc[split.test_indices]["label"].astype(str)
                importance = permutation_importance(
                    artifact["model"], X_test, y_test, n_repeats=5,
                    random_state=int(random_state), scoring="f1_weighted", n_jobs=1,
                )
                importance_df = pd.DataFrame({
                    "feature": columns,
                    "importance_mean": importance.importances_mean,
                    "importance_std": importance.importances_std,
                }).sort_values("importance_mean", ascending=False)
                metrics["feature_importance"] = importance_df.to_dict("records")
                artifact["evaluation_metrics"] = metrics
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                safe_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
                path = MODELS_DIR / f"{safe_name}_{stamp}.joblib"
                save_model(artifact, path)

            model_id = f"{model_name} · {stamp}"
            st.session_state.setdefault("trained_models", {})[model_id] = {
                "artifact": artifact,
                "metrics": metrics,
                "report": report,
                "path": str(path),
                "importance": importance_df,
            }
            st.session_state["active_model_id"] = model_id
            st.session_state.setdefault("model_results", []).append({
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "precision_weighted": metrics["precision_weighted"],
                "recall_weighted": metrics["recall_weighted"],
                "f1_weighted": metrics["f1_weighted"],
                "train_recordings": len(metrics["train_recordings"]),
                "test_recordings": len(metrics["test_recordings"]),
                "dataset_fingerprint": artifact["dataset_fingerprint"],
                "evaluation_signature": artifact["evaluation_signature"],
                "test_size": artifact["test_size_requested"],
                "random_state": artifact["random_state"],
            })
            st.session_state["feature_table"] = frame
            st.session_state["feature_settings"] = settings
            st.success(f"Training complete. Model artifact saved to `{path.relative_to(PROJECT_ROOT)}`.")
            st.json({
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "weighted_f1": metrics["f1_weighted"],
                "training_recordings": len(metrics["train_recordings"]),
                "holdout_recordings": len(metrics["test_recordings"]),
                "training_windows": metrics["train_windows"],
                "holdout_windows": metrics["test_windows"],
                "grouped_cross_validation": metrics["grouped_cross_validation"],
                "dataset_provenance": artifact["dataset_provenance"],
            })
        except Exception as exc:
            st.error(f"Training could not be completed: {exc}")

    results = st.session_state.get("model_results", [])
    if results:
        st.subheader("Models trained in this session")
        result_frame = pd.DataFrame(results)
        fingerprints = result_frame["dataset_fingerprint"].dropna().unique() if "dataset_fingerprint" in result_frame else []
        signatures = result_frame["evaluation_signature"].dropna().unique() if "evaluation_signature" in result_frame else []
        st.dataframe(result_frame.drop(columns=["dataset_fingerprint", "evaluation_signature"], errors="ignore"), hide_index=True, use_container_width=True)
        if len(fingerprints) > 1:
            st.warning("These models were trained on different dataset snapshots. Do not interpret their scores as a controlled model comparison.")
        elif len(signatures) > 1:
            st.warning("The dataset is the same, but the holdout split settings or recording partitions differ. Treat the scores as separate experiments, not a controlled classifier comparison.")
        else:
            st.caption("These models share the same dataset fingerprint, random seed, holdout fraction and recording partitions. Their holdout results are directly comparable within this dataset.")
    st.caption("The test set contains whole recordings only. Cross-validation uses StratifiedGroupKFold when every fold can retain all classes.")
