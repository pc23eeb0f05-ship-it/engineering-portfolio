from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import dataset_quality_report, recordings_summary


def render() -> None:
    st.title("FaultSense AI")
    st.caption("Intelligent condition monitoring through signal processing and machine learning")
    records = st.session_state.get("recordings", [])
    features = st.session_state.get("feature_table")
    trained = st.session_state.get("trained_models", {})
    result_rows = st.session_state.get("model_results", [])
    labelled = sum(record.label is not None for record in records)
    class_count = len({record.label for record in records if record.label})
    windows = len(features) if isinstance(features, pd.DataFrame) else 0
    quality = dataset_quality_report(
        records, import_errors=st.session_state.get("latest_import_errors", [])
    ) if records else None

    cols = st.columns(6)
    cols[0].metric("Recording files", len(records))
    cols[1].metric("Independent acquisitions", quality["independent_recording_groups"] if quality else 0)
    cols[2].metric("Labelled files", labelled)
    cols[3].metric("Signal windows", windows)
    cols[4].metric("Fault categories", class_count)
    cols[5].metric("Trained models", len(trained))

    st.subheader("Project workflow")
    workflow = pd.DataFrame([
        {"Step": "01 · Dataset Explorer", "Purpose": "Import CSV/MAT files, assign labels, sample rates and acquisition IDs."},
        {"Step": "02 · Signal Analysis", "Purpose": "Inspect waveforms, FFT, Welch PSD and spectrograms."},
        {"Step": "03 · Feature Engineering", "Purpose": "Segment recordings and calculate reusable signal features."},
        {"Step": "04 · Model Training", "Purpose": "Train classical classifiers with recording-level holdout evaluation."},
        {"Step": "05 · Model Evaluation", "Purpose": "Audit held-out recordings, metrics, cross-validation and feature importance."},
        {"Step": "06 · Fault Detection", "Purpose": "Apply a compatible saved artifact to a new recording."},
    ])
    st.dataframe(workflow, hide_index=True, use_container_width=True)

    st.subheader("Workspace status")
    status = [
        ("Dataset", "Loaded" if records else "Not loaded"),
        ("Feature table", "Ready" if windows else "Not generated"),
        ("Trained models", str(len(trained))),
        ("Latest evaluation", "Available" if result_rows else "Not run"),
        ("Dataset source", " · ".join(sorted(quality["provenance_counts"])) if quality else "Not available"),
    ]
    st.dataframe(pd.DataFrame(status, columns=["Component", "Status"]), hide_index=True, use_container_width=True)

    if records:
        st.subheader("Dataset snapshot")
        st.dataframe(recordings_summary(records), hide_index=True, use_container_width=True)
        distribution = pd.DataFrame([{"Fault class": key, "Recordings": value} for key, value in quality["class_counts"].items()])
        if not distribution.empty:
            st.bar_chart(distribution.set_index("Fault class"))
        st.subheader("Data quality snapshot")
        metric_cols = st.columns(5)
        metric_cols[0].metric("Unlabelled files", quality["unlabelled_recordings"])
        metric_cols[1].metric("Short recordings", quality["short_recordings"])
        metric_cols[2].metric("Repeated ID groups", len(quality["duplicate_id_groups"]))
        metric_cols[3].metric("Sampling rates", len(quality["sampling_rates_hz"]))
        metric_cols[4].metric("Files rejected · latest import", quality["latest_import"]["rejected_files"])
        st.caption(f"Rejected non-finite samples in loaded records: {quality['invalid_values']:,} · Missing samples in loaded records: {quality['missing_samples']:,}. Files with invalid samples are rejected during ingestion and listed as import errors.")
        st.caption("Provenance: " + " · ".join(f"{key}: {value}" for key, value in quality["provenance_counts"].items()))
        if quality["duplicate_id_groups"]:
            st.warning("Repeated recording IDs exist. Confirm that each repeated ID represents the same original acquisition; these groups are never split across train/test.")
    else:
        st.info("Start in Dataset Explorer. The synthetic demonstration dataset lets you test the workflow without claiming to use measured CWRU data.")

    if result_rows:
        st.subheader("Model comparison")
        comparison = pd.DataFrame(result_rows)
        fingerprints = comparison["dataset_fingerprint"].dropna().unique() if "dataset_fingerprint" in comparison else []
        signatures = comparison["evaluation_signature"].dropna().unique() if "evaluation_signature" in comparison else []
        st.dataframe(comparison.drop(columns=["dataset_fingerprint", "evaluation_signature"], errors="ignore").sort_values("f1_weighted", ascending=False), hide_index=True, use_container_width=True)
        if len(fingerprints) > 1:
            st.warning("Models in this comparison came from different dataset snapshots; their scores are not a controlled model comparison.")
        elif len(signatures) > 1:
            st.warning("Dataset snapshots match, but the holdout fraction, random seed or recording partitions differ. Compare these as separate experiments.")
        else:
            st.caption("All models shown use the same dataset fingerprint and exact recording-level holdout signature.")

    st.warning("FaultSense AI is a research and portfolio demonstrator. It is not a certified condition-monitoring system and must not be used as the sole basis for equipment-safety decisions.")
