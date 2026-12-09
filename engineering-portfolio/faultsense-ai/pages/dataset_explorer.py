from __future__ import annotations

from pathlib import Path
from io import BytesIO
import json

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import (
    FAULT_CLASSES,
    dataset_quality_report,
    discover_recording_files,
    infer_fault_label,
    inspect_mat_bytes,
    load_csv_bytes,
    load_mat_bytes,
    load_recording_directory_detailed,
    preview_csv,
    recordings_summary,
    stable_upload_id,
    validate_recordings,
)
from src.demo_data import make_synthetic_demo_recordings


LABEL_OPTIONS = ["Unlabelled", "Auto-detect", *FAULT_CLASSES]
SENSOR_OPTIONS = ["DE", "FE", "BA"]
PROVENANCE_OPTIONS = {
    "CWRU Bearing Data Center (source verified by user)": "cwru_verified",
    "User-collected experimental measurements": "user_experimental",
    "Other user-supplied dataset (source not verified)": "local_experimental_or_dataset",
}


def _default_label(name: str) -> str:
    return infer_fault_label(name) or "Unlabelled"


def _select_label(name: str, key: str) -> str:
    guessed = _default_label(name)
    options = LABEL_OPTIONS
    default_index = options.index(guessed) if guessed in options else 0
    return st.selectbox(
        "Fault label",
        options,
        index=default_index,
        key=f"{key}_label",
        help="Auto-detect uses explicit class words in the filename/folder only. Numeric CWRU record IDs are never mapped automatically.",
    )


def _render_upload_configuration(item, index: int) -> dict:
    name = item.name
    content = item.getvalue()
    key = f"upload_{index}"
    config = {
        "name": name,
        "content": content,
        "label": None,
        "sampling_rate": 12000.0,
        "recording_id": stable_upload_id(name, content, index),
        "signal_column": None,
        "sensor_preference": "DE",
        "variable_name": None,
        "ready": False,
        "ordinal": index,
        "provenance": "user_experimental",
    }
    with st.expander(f"{name} · configure recording", expanded=(index == 0)):
        label_col, fs_col = st.columns([1, 1])
        with label_col:
            selected_label = _select_label(name, key)
        with fs_col:
            sample_rate = st.number_input(
                "Sampling frequency (Hz)", min_value=1.0, value=12000.0, step=100.0,
                key=f"{key}_fs", help="CWRU drive-end measurements include 12 kHz and 48 kHz groups; fan-end measurements are 12 kHz. Confirm the source record's actual rate.",
            )
        rid = st.text_input(
            "Recording ID / acquisition group",
            value=config["recording_id"],
            key=f"{key}_rid",
            help="Keep the unique default for an independent recording. Reuse an ID only when multiple files truly come from the same original acquisition; those files will stay in one ML split.",
        )
        config.update({
            "label": selected_label,
            "sampling_rate": float(sample_rate),
            "recording_id": rid.strip(),
        })
        provenance_label = st.selectbox(
            "Dataset provenance",
            list(PROVENANCE_OPTIONS),
            index=1,
            key=f"{key}_provenance",
            help="Choose CWRU only after you have verified the record origin and class against the official dataset tables. The app does not authenticate dataset provenance from a filename.",
        )
        config["provenance"] = PROVENANCE_OPTIONS[provenance_label]

        if name.lower().endswith(".csv"):
            try:
                preview = preview_csv(content, name, rows=100)
                numeric_columns = preview.select_dtypes(include=[np.number]).columns.astype(str).tolist()
                if not numeric_columns:
                    st.error("No numeric columns were found. This file cannot be used as a vibration recording until its signal column is numeric.")
                else:
                    default_signal = numeric_columns[0] if len(numeric_columns) == 1 else "— Select signal column —"
                    signal_options = (["— Select signal column —"] if len(numeric_columns) > 1 else []) + numeric_columns
                    chosen_signal = st.selectbox("Vibration signal column", signal_options, index=signal_options.index(default_signal), key=f"{key}_signal")
                    config["signal_column"] = None if chosen_signal.startswith("—") else chosen_signal
                    st.caption(f"Detected numeric columns in this file: {', '.join(numeric_columns)}")
                    if config["signal_column"]:
                        st.dataframe(preview[[config["signal_column"]]].head(8), hide_index=True, use_container_width=True)
                        st.line_chart(pd.to_numeric(preview[config["signal_column"]], errors="coerce").dropna().head(500), height=140)
                        config["ready"] = True
                    else:
                        st.warning("Select this file's vibration column before loading. Column choices are independent for every file.")
            except Exception as exc:
                st.error(f"CSV preview failed: {exc}")
        else:
            sensor = st.selectbox("Preferred MATLAB sensor", SENSOR_OPTIONS, index=0, key=f"{key}_sensor")
            config["sensor_preference"] = sensor
            try:
                inspected = inspect_mat_bytes(content, name, sensor_preference=sensor)
                variables = inspected["variables"]
                if not variables:
                    st.error("No supported MATLAB vibration variables were found. Expected variables ending in _DE_time, _FE_time or _BA_time.")
                else:
                    chosen_variable = st.selectbox("Actual MATLAB signal variable", variables, key=f"{key}_variable")
                    config["variable_name"] = chosen_variable
                    actual_sensor = inspected["sensors"].get(chosen_variable, "unknown")
                    if actual_sensor != sensor:
                        st.warning(f"Requested sensor {sensor} is unavailable for this selection. The selected variable is {chosen_variable} ({actual_sensor}). Confirm this fallback is intentional.")
                    else:
                        st.caption(f"Selected channel: {actual_sensor} · MATLAB variable: `{chosen_variable}`")
                    if inspected.get("motor_rpm") is not None:
                        st.caption(f"RPM metadata found: {inspected['motor_rpm']:.0f} rpm")
                    from scipy.io import loadmat
                    mat = loadmat(BytesIO(content), squeeze_me=True, variable_names=[chosen_variable])
                    selected_signal = np.asarray(mat[chosen_variable], dtype=float).reshape(-1)
                    st.line_chart(pd.Series(selected_signal[:500], name="Selected vibration signal"), height=140)
                    config["ready"] = True
            except Exception as exc:
                st.error(f"MATLAB inspection failed: {exc}")

    return config


def _store_loaded_recordings(loaded, errors: list[str], source_description: str) -> None:
    st.session_state["latest_import_errors"] = list(errors)
    if loaded:
        identity_valid = True
        try:
            diagnostics = validate_recordings(loaded)
        except ValueError as exc:
            identity_valid = False
            st.error(f"Recording identity validation failed: {exc}")
            st.info("Parsed recordings are retained for inspection, but model training remains blocked until conflicting IDs/labels are corrected and the files are reloaded.")
        else:
            duplicates = diagnostics["duplicate_groups"]
            if duplicates:
                st.warning(
                    "Repeated recording IDs were found: " + ", ".join(f"{rid} ({count} files)" for rid, count in duplicates.items())
                    + ". These files will be treated as one original acquisition for grouped evaluation. Confirm this is intentional."
                )
        st.session_state["recordings"] = loaded
        st.session_state["feature_table"] = None
        st.session_state["feature_settings"] = None
        st.session_state["trained_models"] = {}
        st.session_state["model_results"] = []
        st.session_state["active_model_id"] = None
        if identity_valid:
            st.success(f"Loaded {len(loaded)} recording file(s) from {source_description}.")
        else:
            st.warning(f"Parsed {len(loaded)} recording file(s) from {source_description}, but acquisition identity validation needs correction before training.")
    if errors:
        st.warning(f"{len(errors)} file(s) were not loaded. Valid files were retained.")
        for message in errors:
            st.error(message)


def render() -> None:
    st.title("Dataset Explorer")
    st.caption("Import one independently acquired vibration recording per file. The app preserves source IDs, sensor metadata, sampling frequency and provenance.")

    uploaded = st.file_uploader(
        "Upload vibration recordings",
        type=["csv", "mat"],
        accept_multiple_files=True,
        key="dataset_upload",
        help="Every upload is configured independently. CSV files with multiple numeric columns require an explicit vibration-column selection.",
    )
    if uploaded:
        st.info("Configure every file separately. A unique file-specific recording ID is generated by default; reuse an ID only for files belonging to the same original acquisition.")
        configs = [_render_upload_configuration(item, index) for index, item in enumerate(uploaded)]
        if st.button("Load validated recordings", type="primary", key="load_uploaded_recordings"):
            loaded = []
            errors = []
            for config in configs:
                try:
                    if not config["ready"]:
                        raise ValueError("File configuration is incomplete. Select a valid signal column or MATLAB variable.")
                    if not config["recording_id"]:
                        raise ValueError("Recording ID cannot be blank. Keep the generated unique ID or enter an acquisition-group ID.")
                    label_arg = config["label"]
                    if config["name"].lower().endswith(".csv"):
                        record = load_csv_bytes(
                            config["name"], config["content"], config["sampling_rate"],
                            signal_column=config["signal_column"],
                            label_override=label_arg,
                            assigned_recording_id=config["recording_id"],
                            provenance=config["provenance"],
                            upload_ordinal=config["ordinal"],
                        )
                    else:
                        record = load_mat_bytes(
                            config["name"], config["content"], config["sampling_rate"],
                            label_override=label_arg,
                            sensor_preference=config["sensor_preference"],
                            variable_name=config["variable_name"],
                            assigned_recording_id=config["recording_id"],
                            provenance=config["provenance"],
                            upload_ordinal=config["ordinal"],
                        )
                    loaded.append(record)
                except Exception as exc:
                    errors.append(f"{config['name']}: {exc}")
            _store_loaded_recordings(loaded, errors, "uploaded files")

    st.divider()
    st.subheader("Import a local dataset directory")
    st.caption("Useful for a locally organised CWRU folder. Scan the directory, then set the label, sample rate, ID and sensor/column for each file before importing.")
    local_directory = st.text_input("Local dataset path", value="data/raw", key="local_directory_path")
    if st.button("Scan local directory", key="scan_local_directory"):
        try:
            paths = discover_recording_files(local_directory)
            st.session_state["local_scan_root"] = str(Path(local_directory).expanduser())
            st.session_state["local_scan_paths"] = [str(path) for path in paths]
            if not paths:
                st.warning("No CSV or MATLAB files were found in this directory.")
            else:
                st.success(f"Found {len(paths)} supported file(s). Configure each one below.")
        except Exception as exc:
            st.error(str(exc))

    scan_paths = st.session_state.get("local_scan_paths", [])
    scan_root = st.session_state.get("local_scan_root")
    if scan_paths and scan_root:
        local_configs = []
        with st.form("local_directory_import_form"):
            for index, raw_path in enumerate(scan_paths):
                path = Path(raw_path)
                relative = str(path.relative_to(Path(scan_root)))
                key = f"local_{index}"
                guessed = infer_fault_label(relative) or "Unlabelled"
                with st.expander(f"{relative} · configure recording", expanded=(index == 0)):
                    a, b = st.columns(2)
                    label = a.selectbox("Fault label", LABEL_OPTIONS, index=LABEL_OPTIONS.index(guessed), key=f"{key}_label")
                    sample_rate = b.number_input("Sampling frequency (Hz)", min_value=1.0, value=12000.0, step=100.0, key=f"{key}_fs")
                    recording_id = st.text_input("Recording ID / acquisition group", value=str(Path(relative).with_suffix("")), key=f"{key}_rid")
                    provenance_label = st.selectbox(
                        "Dataset provenance",
                        list(PROVENANCE_OPTIONS),
                        index=2,
                        key=f"{key}_provenance",
                        help="Choose CWRU only after verifying this file against the official source tables. This selection is recorded as a user assertion, not independently authenticated.",
                    )
                    entry = {
                        "relative": relative,
                        "path": path,
                        "label": label,
                        "sampling_rate": float(sample_rate),
                        "recording_id": recording_id.strip(),
                        "provenance": PROVENANCE_OPTIONS[provenance_label],
                    }
                    try:
                        content = path.read_bytes()
                        entry["content"] = content
                    except OSError as exc:
                        entry["preview_error"] = f"Could not read this file: {exc}"
                        st.error(entry["preview_error"])
                        local_configs.append(entry)
                        continue
                    if path.suffix.lower() == ".csv":
                        try:
                            preview = preview_csv(content, relative, rows=100)
                            numeric_columns = preview.select_dtypes(include=[np.number]).columns.astype(str).tolist()
                            default = numeric_columns[0] if len(numeric_columns) == 1 else "— Select signal column —"
                            opts = (["— Select signal column —"] if len(numeric_columns) > 1 else []) + numeric_columns
                            chosen = st.selectbox("Vibration signal column", opts, index=opts.index(default), key=f"{key}_column") if opts else "— Select signal column —"
                            entry["signal_column"] = None if chosen.startswith("—") else chosen
                            if entry["signal_column"]:
                                st.dataframe(preview[[entry["signal_column"]]].head(6), hide_index=True, use_container_width=True)
                                st.line_chart(pd.to_numeric(preview[entry["signal_column"]], errors="coerce").dropna().head(300), height=120)
                            elif not numeric_columns:
                                entry["preview_error"] = "No numeric columns were found in this CSV."
                        except Exception as exc:
                            entry["preview_error"] = str(exc)
                    else:
                        try:
                            sensor = st.selectbox("Preferred MATLAB sensor", SENSOR_OPTIONS, key=f"{key}_sensor")
                            inspected = inspect_mat_bytes(content, relative, sensor)
                            variables = inspected["variables"]
                            chosen_variable = st.selectbox("MATLAB signal variable", variables, key=f"{key}_variable") if variables else None
                            entry.update({"sensor_preference": sensor, "variable_name": chosen_variable})
                            if not variables:
                                entry["preview_error"] = "No supported MATLAB vibration variables were found."
                                st.error(entry["preview_error"])
                            elif chosen_variable and inspected["sensors"].get(chosen_variable) != sensor:
                                st.warning(f"Selected `{chosen_variable}` is not the requested {sensor} channel. Confirm fallback selection.")
                            if inspected.get("motor_rpm") is not None:
                                st.caption(f"RPM metadata found: {inspected['motor_rpm']:.0f} rpm")
                        except Exception as exc:
                            entry["preview_error"] = str(exc)
                    local_configs.append(entry)
            submitted = st.form_submit_button("Import configured directory", type="primary")
        if submitted:
            settings = {}
            errors = []
            for entry in local_configs:
                if entry.get("preview_error"):
                    errors.append(f"{entry['relative']}: {entry['preview_error']}")
                    continue
                if not entry.get("recording_id"):
                    errors.append(f"{entry['relative']}: recording ID cannot be blank.")
                    continue
                if entry["path"].suffix.lower() == ".csv" and not entry.get("signal_column"):
                    errors.append(f"{entry['relative']}: select a numeric vibration signal column.")
                    continue
                label_arg = entry["label"]
                if label_arg == "Auto-detect":
                    label_arg = None
                settings[entry["relative"]] = {
                    "label": label_arg,
                    "sampling_rate": entry["sampling_rate"],
                    "recording_id": entry["recording_id"],
                    "signal_column": entry.get("signal_column"),
                    "sensor_preference": entry.get("sensor_preference", "DE"),
                    "variable_name": entry.get("variable_name"),
                    "provenance": entry.get("provenance", "local_experimental_or_dataset"),
                }
            try:
                loaded, load_errors = load_recording_directory_detailed(scan_root, file_settings=settings)
                _store_loaded_recordings(loaded, errors + load_errors, "local directory")
            except Exception as exc:
                st.session_state["latest_import_errors"] = errors + [str(exc)]
                st.error(str(exc))
                for message in errors:
                    st.error(message)

    st.divider()
    st.subheader("Synthetic demonstration data")
    st.write("Generate reproducible artificial vibration signals to test the complete workflow. These are not CWRU measurements, experimental sensor data or factory recordings.")
    if st.button("Load synthetic demo dataset", key="load_synthetic_demo"):
        synthetic = make_synthetic_demo_recordings()
        _store_loaded_recordings(synthetic, [], "synthetic demonstration generator")

    records = st.session_state.get("recordings", [])
    if records:
        st.subheader("Loaded recording metadata")
        st.dataframe(recordings_summary(records), hide_index=True, use_container_width=True)
        import_errors = st.session_state.get("latest_import_errors", [])
        quality = dataset_quality_report(records, import_errors=import_errors)
        st.subheader("Dataset quality report")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Independent IDs", len({record.recording_id for record in records}))
        metric_cols[1].metric("Unlabelled", quality["unlabelled_recordings"])
        metric_cols[2].metric("Short recordings", quality["short_recordings"])
        metric_cols[3].metric("Repeated ID groups", len(quality["duplicate_id_groups"]))
        detail_cols = st.columns(4)
        detail_cols[0].metric("Invalid accepted samples", quality["invalid_values"])
        detail_cols[1].metric("Missing accepted samples", quality["missing_samples"])
        detail_cols[2].metric("Rejected files · latest import", quality["latest_import"]["rejected_files"])
        detail_cols[3].metric("Median recording length", f"{quality['length_samples_median']:,.0f} samples")
        rejected = quality["latest_import"]
        if rejected["rejected_files"]:
            st.warning(
                f"Latest import rejected {rejected['rejected_files']} file(s); "
                f"{rejected['missing_samples_rejected']} missing, "
                f"{rejected['non_numeric_samples_rejected']} non-numeric and "
                f"{rejected['non_finite_samples_rejected']} non-finite signal sample(s) were identified where available."
            )
        st.caption("Accepted recordings contain only finite numeric samples. The latest-import section of the downloadable report preserves file-level validation errors and detected signal defects.")
        st.write("**Class distribution (recordings)**")
        st.dataframe(pd.DataFrame([{"Fault class": key, "Recordings": value} for key, value in quality["class_counts"].items()]), hide_index=True, use_container_width=True)
        if quality["duplicate_id_groups"]:
            st.warning("Repeated IDs are treated as shared acquisition groups. Verify each repetition is intentional before model training.")
        if quality["unlabelled_recordings"]:
            st.warning(f"{quality['unlabelled_recordings']} recording(s) are unlabelled and cannot enter supervised model training.")
        if quality["short_recordings"]:
            st.warning(f"{quality['short_recordings']} recording(s) are shorter than 2,048 samples and may not support the default window size.")
        provenance = quality["provenance_counts"]
        st.caption("Dataset provenance: " + " · ".join(f"{name}: {count}" for name, count in provenance.items()))
        quality_export = json.dumps(quality, indent=2, default=str).encode("utf-8")
        st.download_button(
            "Download dataset quality report (JSON)",
            data=quality_export,
            file_name="faultsense_dataset_quality.json",
            mime="application/json",
        )
