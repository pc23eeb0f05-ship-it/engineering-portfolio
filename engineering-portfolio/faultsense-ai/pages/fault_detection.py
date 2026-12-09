from __future__ import annotations

from pathlib import Path
import json
from io import BytesIO
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import loadmat

from src.data_loader import inspect_mat_bytes, load_csv_bytes, load_mat_bytes, preview_csv, stable_upload_id
from src.model_training import load_model
from src.prediction import predict_recording


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def render() -> None:
    st.title("Fault Detection")
    st.caption("Classify a compatible vibration recording using a previously trained model artifact.")
    trained = st.session_state.get("trained_models", {})
    saved_paths = sorted(MODELS_DIR.glob("*.joblib")) if MODELS_DIR.exists() else []
    model_options = list(trained.keys())
    trained_path_names = {Path(value["path"]).name for value in trained.values()}
    model_options.extend([f"Saved file · {path.name}" for path in saved_paths if path.name not in trained_path_names])
    if not model_options:
        st.info("Train a model first. A compatible saved artifact can also be selected after restarting the application.")
        return

    model_id = st.selectbox("Model artifact", model_options)
    artifact = trained[model_id]["artifact"] if model_id in trained else None
    if artifact is None:
        path = MODELS_DIR / model_id.split(" · ", 1)[1]
        try:
            artifact = load_model(path)
        except Exception as exc:
            st.error(f"Saved model could not be loaded: {exc}")
            return
    st.caption(f"Model: {artifact.get('model_name', 'Unknown')} · expected window size: {artifact['preprocessing']['window_size']} samples · overlap: {artifact['preprocessing']['overlap']:.0%}")

    upload = st.file_uploader("New vibration recording", type=["csv", "mat"], key="inference_upload")
    if not upload:
        st.info("Upload one CSV or standard MATLAB v7 recording. MATLAB v7.3/HDF5 files must be exported to v7 MAT or CSV first.")
        return

    content = upload.getvalue()
    a, b = st.columns(2)
    sampling_rate = a.number_input("Sampling frequency (Hz)", min_value=1.0, value=12000.0, step=100.0, key="inference_fs")
    recording_id = b.text_input("Recording ID", value=stable_upload_id(upload.name, content), key="inference_recording_id")
    signal_column = None
    variable_name = None
    sensor = "DE"
    if upload.name.lower().endswith(".csv"):
        try:
            preview = preview_csv(content, upload.name, rows=100)
            numeric_columns = preview.select_dtypes(include=[np.number]).columns.astype(str).tolist()
            if not numeric_columns:
                st.error("No numeric signal column was found in this CSV.")
                return
            options = (["— Select signal column —"] if len(numeric_columns) > 1 else []) + numeric_columns
            signal_column = st.selectbox("Vibration signal column", options, key="inference_signal_column")
            if signal_column.startswith("—"):
                st.warning("Select the vibration signal column explicitly before analysis.")
                return
            st.dataframe(preview[[signal_column]].head(8), hide_index=True, use_container_width=True)
        except Exception as exc:
            st.error(f"CSV preview failed: {exc}")
            return
    else:
        sensor = st.selectbox("Preferred MATLAB sensor", ["DE", "FE", "BA"], key="inference_sensor")
        try:
            inspected = inspect_mat_bytes(content, upload.name, sensor_preference=sensor)
            variables = inspected["variables"]
            if not variables:
                st.error("No supported vibration variables were found in this MATLAB file.")
                return
            variable_name = st.selectbox("Actual MATLAB signal variable", variables, key="inference_mat_variable")
            actual_sensor = inspected["sensors"].get(variable_name, "unknown")
            if actual_sensor != sensor:
                st.warning(f"Requested {sensor} sensor is unavailable for this selection; `{variable_name}` is {actual_sensor}. Confirm this fallback is intentional.")
            else:
                st.caption(f"Selected sensor: {actual_sensor} · variable: `{variable_name}`")
            if inspected.get("motor_rpm") is not None:
                st.caption(f"RPM metadata: {inspected['motor_rpm']:.0f} rpm")
            mat = loadmat(BytesIO(content), squeeze_me=True, variable_names=[variable_name])
            signal_preview = np.asarray(mat[variable_name], dtype=float).reshape(-1)
            st.line_chart(pd.Series(signal_preview[:500], name="Selected vibration signal"), height=150)
        except Exception as exc:
            st.error(f"MATLAB inspection failed: {exc}")
            return

    if st.button("Analyse recording", type="primary", key="analyse_inference_recording"):
        try:
            if upload.name.lower().endswith(".csv"):
                recording = load_csv_bytes(
                    upload.name, content, float(sampling_rate), signal_column=signal_column,
                    label_override="Unlabelled", assigned_recording_id=recording_id or None,
                    provenance="user_inference",
                )
            else:
                recording = load_mat_bytes(
                    upload.name, content, float(sampling_rate), label_override="Unlabelled",
                    sensor_preference=sensor, variable_name=variable_name,
                    assigned_recording_id=recording_id or None, provenance="user_inference",
                )
            prediction = predict_recording(recording, artifact)
            st.session_state["last_prediction_report"] = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "recording": {
                    "recording_id": recording.recording_id,
                    "source_name": recording.source_name,
                    "sampling_rate_hz": recording.sampling_rate,
                    "sensor": recording.sensor,
                    "provenance": recording.metadata.get("provenance", "unknown"),
                    "metadata": recording.metadata,
                    "samples": int(recording.signal.size),
                },
                "model_artifact": {
                    "model_name": artifact.get("model_name"),
                    "trained_at_utc": artifact.get("trained_at_utc"),
                    "dataset_fingerprint": artifact.get("dataset_fingerprint"),
                    "evaluation_signature": artifact.get("evaluation_signature"),
                    "split_strategy": artifact.get("split_strategy"),
                    "preprocessing": artifact.get("preprocessing"),
                    "random_state": artifact.get("random_state"),
                    "training_provenance": artifact.get("training_provenance"),
                },
                "prediction": prediction,
            }
            st.subheader("Predicted condition")
            st.metric("Classification", prediction["predicted_condition"])
            info_cols = st.columns(4)
            info_cols[0].metric("Windows analysed", prediction["windows_analysed"])
            info_cols[1].metric("Input sampling rate", f"{recording.sampling_rate:,.0f} Hz")
            info_cols[2].metric("Sensor", recording.sensor)
            info_cols[3].metric("RPM", f"{recording.metadata.get('motor_rpm', 'Not recorded')}")

            if recording.metadata.get("sensor_selection_warning"):
                st.warning(recording.metadata["sensor_selection_warning"])
            for warning in prediction["warnings"]:
                st.warning(warning)

            st.subheader("Window-level prediction distribution")
            distribution = pd.DataFrame([
                {"Predicted class": label, "Windows": values["count"], "Share": values["fraction"]}
                for label, values in prediction["window_distribution"].items()
            ])
            st.bar_chart(distribution.set_index("Predicted class")["Windows"])
            st.dataframe(distribution.assign(Share=distribution["Share"].map(lambda value: f"{value:.1%}")), hide_index=True, use_container_width=True)

            if prediction["probabilities_available"]:
                st.subheader("Mean model class estimates")
                probability_frame = pd.DataFrame({
                    "Class": list(prediction["class_probabilities"].keys()),
                    "Mean model estimate": list(prediction["class_probabilities"].values()),
                }).sort_values("Mean model estimate", ascending=False)
                st.bar_chart(probability_frame.set_index("Class"))
                st.dataframe(probability_frame.assign(**{"Mean model estimate": probability_frame["Mean model estimate"].map(lambda value: f"{value:.1%}")}), hide_index=True, use_container_width=True)
                st.caption("These are model-estimated class probabilities averaged over windows. They are not guaranteed physical confidence values.")
            else:
                st.info("This classifier does not expose class probabilities. Only its window predictions are shown.")

            st.download_button(
                "Download prediction report (JSON)",
                data=json.dumps(st.session_state["last_prediction_report"], indent=2, default=str).encode("utf-8"),
                file_name="faultsense_prediction_report.json",
                mime="application/json",
            )
            prediction_rows = []
            report = st.session_state["last_prediction_report"]
            for class_name, values in prediction["window_distribution"].items():
                prediction_rows.append({
                    "generated_at_utc": report["generated_at_utc"],
                    "recording_id": recording.recording_id,
                    "source_name": recording.source_name,
                    "provenance": recording.metadata.get("provenance", "unknown"),
                    "sampling_rate_hz": recording.sampling_rate,
                    "sensor": recording.sensor,
                    "model_name": artifact.get("model_name"),
                    "model_trained_at_utc": artifact.get("trained_at_utc"),
                    "dataset_fingerprint": artifact.get("dataset_fingerprint"),
                    "split_strategy": artifact.get("split_strategy"),
                    "predicted_recording_condition": prediction["predicted_condition"],
                    "class": class_name,
                    "window_count": values["count"],
                    "window_fraction": values["fraction"],
                    "mean_class_probability": prediction["class_probabilities"].get(class_name) if prediction["probabilities_available"] else None,
                })
            st.download_button(
                "Download prediction summary (CSV)",
                data=pd.DataFrame(prediction_rows).to_csv(index=False).encode("utf-8"),
                file_name="faultsense_prediction_summary.csv",
                mime="text/csv",
            )
            st.caption(prediction["note"])
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    st.warning("A model prediction is a research result, not a maintenance instruction or certified safety diagnosis. Validate real equipment concerns with suitable instruments and qualified personnel.")
