from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.visualization import confusion_figure


def render() -> None:
    st.title("Model Evaluation")
    trained = st.session_state.get("trained_models", {})
    if not trained:
        st.info("Train a model first. Evaluation uses a recording-disjoint holdout set.")
        return
    model_ids = list(trained.keys())
    active_id = st.session_state.get("active_model_id")
    model_id = st.selectbox("Evaluated model", model_ids, index=model_ids.index(active_id) if active_id in model_ids else 0)
    selected = trained[model_id]
    metrics = selected["metrics"]
    artifact = selected["artifact"]
    st.caption(f"{artifact['model_name']} · trained {artifact.get('trained_at_utc', 'timestamp unavailable')} · dataset {artifact.get('dataset_fingerprint', 'unknown')[:12]}")

    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("Precision · weighted", f"{metrics['precision_weighted']:.3f}")
    c.metric("Recall · weighted", f"{metrics['recall_weighted']:.3f}")
    d.metric("F1 · weighted", f"{metrics['f1_weighted']:.3f}")
    e, f, g = st.columns(3)
    e.metric("F1 · macro", f"{metrics['f1_macro']:.3f}")
    f.metric("Training windows", f"{metrics['train_windows']:,}")
    g.metric("Held-out windows", f"{metrics['test_windows']:,}")

    st.subheader("Confusion matrix")
    st.plotly_chart(confusion_figure(metrics["confusion_matrix"], metrics["labels"]), use_container_width=True)
    st.subheader("Per-class classification report")
    st.dataframe(selected["report"].round(4), use_container_width=True)

    st.subheader("Recording-level split audit")
    st.info(metrics["split_strategy"] + ". A group ID is kept entirely in one partition; the split does not itself prove generalization to unseen machines or operating conditions.")
    left, right = st.columns(2)
    with left:
        st.write("**Training recordings**")
        st.code("\n".join(metrics["train_recordings"]))
        st.write("**Recordings per class — training**")
        st.dataframe(pd.DataFrame([{"Class": key, "Recordings": value} for key, value in metrics["train_class_recordings"].items()]), hide_index=True, use_container_width=True)
        st.write("**Windows per class — training**")
        st.dataframe(pd.DataFrame([{"Class": key, "Windows": value} for key, value in metrics["train_class_windows"].items()]), hide_index=True, use_container_width=True)
    with right:
        st.write("**Held-out recordings**")
        st.code("\n".join(metrics["test_recordings"]))
        st.write("**Recordings per class — test**")
        st.dataframe(pd.DataFrame([{"Class": key, "Recordings": value} for key, value in metrics["test_class_recordings"].items()]), hide_index=True, use_container_width=True)
        st.write("**Windows per class — test**")
        st.dataframe(pd.DataFrame([{"Class": key, "Windows": value} for key, value in metrics["test_class_windows"].items()]), hide_index=True, use_container_width=True)

    st.subheader("Grouped cross-validation")
    cv = metrics.get("grouped_cross_validation", {"status": "not_run"})
    if cv.get("status") == "completed":
        x, y, z = st.columns(3)
        x.metric("Folds", cv["folds"])
        y.metric("Mean accuracy", f"{cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f}")
        z.metric("Mean weighted F1", f"{cv['f1_weighted_mean']:.3f} ± {cv['f1_weighted_std']:.3f}")
        st.caption(cv["strategy"])
        fold_rows = [{
            "Fold": item["fold"],
            "Accuracy": item["accuracy"],
            "Weighted F1": item["f1_weighted"],
            "Training recordings": len(item["train_recording_ids"]),
            "Validation recordings": len(item["validation_recording_ids"]),
            "Training windows": item["train_windows"],
            "Validation windows": item["validation_windows"],
        } for item in cv.get("fold_details", [])]
        if fold_rows:
            st.dataframe(pd.DataFrame(fold_rows).round(4), hide_index=True, use_container_width=True)
            with st.expander("Inspect recording IDs assigned to each CV fold"):
                for item in cv["fold_details"]:
                    st.markdown(f"**Fold {item['fold']}**")
                    st.write({
                        "Training recording IDs": item["train_recording_ids"],
                        "Validation recording IDs": item["validation_recording_ids"],
                    })
    elif cv.get("status") == "not_requested":
        st.info("Grouped cross-validation was not requested during training.")
    else:
        st.warning(cv.get("reason", "Grouped cross-validation was not available for this dataset."))

    st.subheader("Feature importance")
    importance = selected.get("importance")
    if importance is not None and not importance.empty:
        st.bar_chart(importance.set_index("feature")["importance_mean"].head(15))
        st.dataframe(importance.round(6), hide_index=True, use_container_width=True)
        st.caption("Permutation importance is calculated on held-out windows. It measures model dependence, not physical causation.")
    else:
        st.caption("Feature importance has not been calculated for this artifact.")

    st.subheader("Reproducibility and provenance")
    provenance_rows = [{"Provenance": key, "Training windows": value} for key, value in artifact.get("dataset_provenance", {}).items()]
    p, q, r = st.columns(3)
    p.metric("Random seed", artifact.get("random_state", "—"))
    q.metric("Feature schema", artifact.get("feature_schema_version", "—"))
    r.metric("Training recordings", len(artifact.get("training_recordings", [])))
    st.write("**Preprocessing settings**")
    st.json(artifact.get("preprocessing", {}))
    st.write("**Dataset provenance**")
    st.dataframe(pd.DataFrame(provenance_rows), hide_index=True, use_container_width=True)
    st.caption(f"Dataset fingerprint: `{artifact.get('dataset_fingerprint', 'not stored')}`")

    st.subheader("Download evaluation report")
    report_payload = {
        "model_name": artifact.get("model_name"),
        "trained_at_utc": artifact.get("trained_at_utc"),
        "dataset_fingerprint": artifact.get("dataset_fingerprint"),
        "evaluation_signature": artifact.get("evaluation_signature"),
        "test_size_requested": artifact.get("test_size_requested"),
        "dataset_provenance": artifact.get("dataset_provenance"),
        "random_state": artifact.get("random_state"),
        "model_parameters": artifact.get("model_parameters"),
        "preprocessing": artifact.get("preprocessing"),
        "metrics": metrics,
    }
    st.download_button(
        "Download evaluation report (JSON)",
        data=json.dumps(report_payload, indent=2, default=str).encode("utf-8"),
        file_name="faultsense_evaluation_report.json",
        mime="application/json",
    )
    st.download_button(
        "Download per-class metrics (CSV)",
        data=selected["report"].to_csv(index=True).encode("utf-8"),
        file_name="faultsense_classification_report.csv",
        mime="text/csv",
    )

    results = st.session_state.get("model_results", [])
    if results:
        st.subheader("Model comparison")
        result_frame = pd.DataFrame(results)
        distinct_fingerprints = result_frame["dataset_fingerprint"].dropna().unique() if "dataset_fingerprint" in result_frame else []
        distinct_signatures = result_frame["evaluation_signature"].dropna().unique() if "evaluation_signature" in result_frame else []
        st.dataframe(result_frame.drop(columns=["dataset_fingerprint", "evaluation_signature"], errors="ignore").sort_values("f1_weighted", ascending=False), hide_index=True, use_container_width=True)
        if len(distinct_fingerprints) > 1:
            st.warning("The models shown were trained on different dataset snapshots. Compare their scores only with that limitation in mind.")
        elif len(distinct_signatures) > 1:
            st.warning("The dataset fingerprint matches, but the holdout fraction, random seed or recording partitions differ. These are separate experiments, not a controlled classifier comparison.")
        else:
            st.caption("The listed models share one dataset fingerprint, random seed, holdout fraction and recording partitions. Their grouped holdout scores are directly comparable within this dataset.")
