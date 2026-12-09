from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

FAULT_CLASSES = ("Healthy", "Inner Race Fault", "Outer Race Fault", "Ball Fault")
MATLAB_V73_SIGNATURE = b"\x89HDF\r\n\x1a\n"
SUPPORTED_RECORDING_SUFFIXES = {".csv", ".mat"}


@dataclass
class Recording:
    """One original vibration acquisition (possibly represented by multiple files)."""

    recording_id: str
    signal: np.ndarray
    sampling_rate: float
    label: str | None = None
    source_name: str = "uploaded"
    sensor: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            raw_signal = np.asarray(self.signal)
            if np.iscomplexobj(raw_signal):
                raise ValueError("The selected vibration signal must contain real-valued samples, not complex values.")
            signal = np.asarray(raw_signal, dtype=float).reshape(-1)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and "real-valued" in str(exc):
                raise
            raise ValueError("The selected vibration signal must contain numeric values.") from exc
        recording_id = str(self.recording_id).strip()
        if not recording_id:
            raise ValueError("Recording ID cannot be empty.")
        if signal.size == 0:
            raise ValueError("The selected vibration signal is empty.")
        if not np.all(np.isfinite(signal)):
            raise ValueError("The vibration signal contains missing or non-finite values.")
        try:
            sampling_rate = float(self.sampling_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError("Sampling frequency must be a positive finite number in Hz.") from exc
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Sampling frequency must be a positive finite number in Hz.")
        if self.label is not None and self.label not in FAULT_CLASSES:
            raise ValueError(f"Unsupported label '{self.label}'. Choose one of: {', '.join(FAULT_CLASSES)}.")
        self.recording_id = recording_id
        self.signal = signal
        self.sampling_rate = sampling_rate
        self.metadata = dict(self.metadata or {})
        self.metadata.setdefault("provenance", "user_uploaded")
        self.metadata.setdefault("source_identifier", self.source_name)


def stable_upload_id(name: str, content: bytes, ordinal: int = 0) -> str:
    """Create a file-specific default group ID; users may override it to group related files."""
    digest = sha256(content).hexdigest()[:10]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_") or "recording"
    return f"upload_{ordinal + 1}_{stem}_{digest}"


def infer_fault_label(name: str) -> str | None:
    """Infer only from explicit class words/tokens, never from numeric CWRU record IDs."""
    text = str(name).lower().replace("_", " ").replace("-", " ")
    tokens = set(re.findall(r"[a-z0-9]+", text))
    if tokens.intersection({"healthy", "normal", "baseline"}):
        return "Healthy"
    if "inner" in tokens or any(re.fullmatch(r"ir\d*", token) for token in tokens if token.startswith("ir")):
        return "Inner Race Fault"
    if "outer" in tokens or any(re.fullmatch(r"or\d*", token) for token in tokens if token.startswith("or")):
        return "Outer Race Fault"
    if "ball" in tokens or ("rolling" in tokens and "element" in tokens):
        return "Ball Fault"
    return None


def _normalise_label(value: str) -> str | None:
    clean = str(value).strip()
    if clean in FAULT_CLASSES:
        return clean
    return infer_fault_label(clean)


def _label_from_frame(frame: pd.DataFrame, label_column: str | None, override: str | None, name: str) -> str | None:
    if override and override not in {"Auto-detect", "Unlabelled"}:
        if override not in FAULT_CLASSES:
            raise ValueError(f"Unsupported label override: {override}")
        return override
    if label_column:
        if label_column not in frame.columns:
            raise ValueError(f"Label column '{label_column}' does not exist in this CSV.")
        vals = frame[label_column].dropna().astype(str).str.strip().unique().tolist()
        if len(vals) != 1:
            raise ValueError("Each CSV file must represent one fault label; its label column must contain exactly one non-empty value.")
        mapped = _normalise_label(vals[0])
        if mapped is None:
            raise ValueError(f"Could not map label '{vals[0]}' to one of the four supported fault classes.")
        return mapped
    if override == "Unlabelled":
        return None
    return infer_fault_label(name)


def preview_csv(content: bytes, name: str = "uploaded.csv", rows: int = 8) -> pd.DataFrame:
    try:
        return pd.read_csv(BytesIO(content), nrows=rows)
    except Exception as exc:
        raise ValueError(f"Could not preview CSV '{name}': {exc}") from exc


def csv_numeric_columns(content: bytes, name: str = "uploaded.csv") -> list[str]:
    frame = preview_csv(content, name, rows=100)
    return frame.select_dtypes(include=[np.number]).columns.astype(str).tolist()


def load_csv_bytes(
    name: str,
    content: bytes,
    sampling_rate: float,
    signal_column: str | None = None,
    label_column: str | None = None,
    label_override: str | None = None,
    recording_id_column: str | None = None,
    assigned_recording_id: str | None = None,
    provenance: str = "user_uploaded",
    upload_ordinal: int = 0,
) -> Recording:
    try:
        frame = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise ValueError(f"Could not read CSV '{name}': {exc}") from exc
    if frame.empty:
        raise ValueError(f"CSV '{name}' contains no rows.")
    numeric = frame.select_dtypes(include=[np.number]).columns.tolist()
    if signal_column is None:
        if len(numeric) == 1:
            signal_column = str(numeric[0])
        elif not numeric:
            raise ValueError(f"CSV '{name}' has no numeric columns. Select or create a numeric vibration signal column.")
        else:
            raise ValueError(f"CSV '{name}' has multiple numeric columns ({', '.join(map(str, numeric))}). Select the vibration signal column explicitly.")
    if signal_column not in frame.columns:
        raise ValueError(f"Signal column '{signal_column}' does not exist in CSV '{name}'.")
    raw_signal = frame[signal_column]
    numeric_signal = pd.to_numeric(raw_signal, errors="coerce")
    missing_mask = raw_signal.isna() | raw_signal.astype(str).str.strip().eq("")
    non_numeric_mask = numeric_signal.isna() & ~missing_mask
    non_finite_mask = numeric_signal.notna() & ~np.isfinite(numeric_signal)
    missing_count = int(missing_mask.sum())
    non_numeric_count = int(non_numeric_mask.sum())
    non_finite_count = int(non_finite_mask.sum())
    if missing_count or non_numeric_count or non_finite_count:
        raise ValueError(
            f"Signal column '{signal_column}' contains {missing_count} missing, "
            f"{non_numeric_count} non-numeric, and {non_finite_count} non-finite value(s). "
            "Clean the data before loading."
        )
    signal = numeric_signal.to_numpy(dtype=float)

    if assigned_recording_id is not None:
        recording_id = str(assigned_recording_id).strip()
        if not recording_id:
            raise ValueError("Recording ID cannot be blank. Keep the generated unique ID or enter an acquisition-group ID.")
        id_assignment = "user_assigned"
    elif recording_id_column:
        if recording_id_column not in frame.columns:
            raise ValueError(f"Recording ID column '{recording_id_column}' does not exist in this CSV.")
        ids = frame[recording_id_column].dropna().astype(str).str.strip().unique().tolist()
        if len(ids) != 1 or not ids[0]:
            raise ValueError("A CSV upload must represent exactly one non-empty recording ID. Split separate acquisitions into separate files.")
        recording_id = ids[0]
        id_assignment = "csv_column"
    else:
        recording_id = stable_upload_id(name, content, upload_ordinal)
        id_assignment = "file_default_hash"

    label = _label_from_frame(frame, label_column, label_override, name)
    return Recording(
        recording_id=recording_id,
        signal=signal,
        sampling_rate=sampling_rate,
        label=label,
        source_name=name,
        sensor="CSV signal",
        metadata={
            "format": "CSV",
            "signal_column": str(signal_column),
            "rows": int(len(frame)),
            "provenance": provenance,
            "source_identifier": name,
            "recording_id_assignment": id_assignment,
        },
    )


def _mat_candidates(mat: dict[str, Any], sensor_preference: str = "DE") -> list[tuple[str, np.ndarray]]:
    candidates: list[tuple[str, np.ndarray]] = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.size < 8 or not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr) or arr.ndim > 2:
            continue
        if re.search(r"_(DE|FE|BA)_time$", key, flags=re.IGNORECASE) or key.endswith("_time"):
            candidates.append((key, arr.astype(float).reshape(-1)))
    preference = str(sensor_preference).upper()
    candidates.sort(key=lambda item: (0 if re.search(fr"_{re.escape(preference)}_time$", item[0], re.I) else 1, item[0]))
    return candidates


def _is_matlab_v73(content: bytes) -> bool:
    """Detect MATLAB v7.3 files, whose HDF5 signature is normally at byte 512."""
    header = content[:128].lower()
    if header.startswith(b"matlab 7.3 mat-file"):
        return True
    # MATLAB v7.3 commonly uses a 512-byte user block before the HDF5 signature.
    if len(content) >= 520 and content[512:520] == MATLAB_V73_SIGNATURE:
        return True
    # Also handle raw HDF5 files and HDF5 files with another standard user-block offset.
    if content.startswith(MATLAB_V73_SIGNATURE):
        return True
    for offset in (1024, 2048, 4096):
        if len(content) >= offset + len(MATLAB_V73_SIGNATURE) and content[offset:offset + len(MATLAB_V73_SIGNATURE)] == MATLAB_V73_SIGNATURE:
            return True
    return False


def _read_mat(content: bytes, name: str) -> dict[str, Any]:
    if _is_matlab_v73(content):
        raise ValueError("This is a MATLAB v7.3/HDF5 file. The current loader supports standard MATLAB v7 .mat files; export this recording to v7 MAT or CSV first.")
    try:
        return loadmat(BytesIO(content), squeeze_me=True)
    except NotImplementedError as exc:
        raise ValueError("This appears to be a MATLAB v7.3/HDF5 file. Export it as a standard v7 MAT file or convert the vibration array to CSV.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read MATLAB file '{name}': {exc}") from exc


def inspect_mat_bytes(content: bytes, name: str = "uploaded.mat", sensor_preference: str = "DE") -> dict[str, Any]:
    mat = _read_mat(content, name)
    candidates = _mat_candidates(mat, sensor_preference)
    return {
        "variables": [key for key, _ in candidates],
        "sensors": {key: (re.search(r"_(DE|FE|BA)_time$", key, re.I).group(1).upper() if re.search(r"_(DE|FE|BA)_time$", key, re.I) else "unknown") for key, _ in candidates},
        "all_variables": [key for key in mat if not key.startswith("__")],
        "motor_rpm": _extract_rpm(mat),
    }


def _extract_rpm(mat: dict[str, Any]) -> float | None:
    for key, value in mat.items():
        if key.startswith("__") or "RPM" not in key.upper():
            continue
        try:
            values = np.asarray(value, dtype=float).reshape(-1)
            finite = values[np.isfinite(values)]
            if finite.size:
                return float(finite[0])
        except (TypeError, ValueError):
            continue
    return None


def load_mat_bytes(
    name: str,
    content: bytes,
    sampling_rate: float,
    label_override: str | None = None,
    sensor_preference: str = "DE",
    variable_name: str | None = None,
    assigned_recording_id: str | None = None,
    provenance: str = "user_uploaded",
    upload_ordinal: int = 0,
) -> Recording:
    mat = _read_mat(content, name)
    candidates = _mat_candidates(mat, sensor_preference)
    if not candidates:
        raise ValueError("No supported vibration array was found. Expected variables such as X105_DE_time, X105_FE_time, or X105_BA_time.")
    candidate_map = dict(candidates)
    if variable_name:
        if variable_name not in candidate_map:
            raise ValueError(f"Selected MATLAB variable '{variable_name}' is unavailable or is not a supported vibration array.")
        key, signal = variable_name, candidate_map[variable_name]
    else:
        key, signal = candidates[0]
    if not np.all(np.isfinite(signal)):
        raise ValueError(f"MATLAB signal '{key}' contains missing or non-finite values.")

    requested_sensor = str(sensor_preference).upper()
    selected_match = re.search(r"_(DE|FE|BA)_time$", key, re.I)
    selected_sensor = selected_match.group(1).upper() if selected_match else "unknown"
    fallback_warning = None
    if selected_sensor != requested_sensor:
        fallback_warning = f"Requested {requested_sensor} sensor was unavailable; selected {selected_sensor} channel '{key}' instead. Verify that this is the intended measurement."

    rpm = _extract_rpm(mat)
    inferred = infer_fault_label(name)
    label = label_override if label_override and label_override not in {"Auto-detect", "Unlabelled"} else (None if label_override == "Unlabelled" else inferred)
    metadata: dict[str, Any] = {
        "format": "MATLAB",
        "signal_variable": key,
        "requested_sensor": requested_sensor,
        "selected_sensor": selected_sensor,
        "available_signal_variables": [candidate for candidate, _ in candidates],
        "provenance": provenance,
        "source_identifier": name,
        "recording_id_assignment": "user_assigned" if assigned_recording_id is not None else "file_default_hash",
    }
    if fallback_warning:
        metadata["sensor_selection_warning"] = fallback_warning
    if rpm is not None:
        metadata["motor_rpm"] = rpm
    if assigned_recording_id is not None:
        recording_id = str(assigned_recording_id).strip()
        if not recording_id:
            raise ValueError("Recording ID cannot be blank. Keep the generated unique ID or enter an acquisition-group ID.")
    else:
        recording_id = stable_upload_id(name, content, upload_ordinal)
    return Recording(
        recording_id=recording_id,
        signal=signal,
        sampling_rate=sampling_rate,
        label=label,
        source_name=name,
        sensor=selected_sensor,
        metadata=metadata,
    )


def recording_id_diagnostics(records: list[Recording]) -> dict[str, Any]:
    """Describe repeated group IDs and label conflicts without guessing user intent."""
    counts: dict[str, int] = {}
    labels_by_id: dict[str, set[str | None]] = {}
    for record in records:
        counts[record.recording_id] = counts.get(record.recording_id, 0) + 1
        labels_by_id.setdefault(record.recording_id, set()).add(record.label)
    duplicate_groups = {key: count for key, count in counts.items() if count > 1}
    conflicts = {
        key: sorted(str(value) for value in labels)
        for key, labels in labels_by_id.items()
        if len(labels) > 1
    }
    return {
        "duplicate_groups": duplicate_groups,
        "duplicate_recording_rows": int(sum(count for count in duplicate_groups.values())),
        "conflicting_label_ids": conflicts,
    }


def validate_recordings(records: list[Recording]) -> dict[str, Any]:
    """Validate group identity; repeated same-label IDs are allowed as intentional groups."""
    if not records:
        raise ValueError("No recordings are loaded.")
    diagnostics = recording_id_diagnostics(records)
    conflicts = diagnostics["conflicting_label_ids"]
    if conflicts:
        details = "; ".join(f"{key}: {', '.join(values)}" for key, values in conflicts.items())
        raise ValueError(
            "A recording ID cannot contain multiple fault labels (including labelled/unlabelled mixtures). "
            "Assign distinct IDs to unrelated acquisitions or correct the labels. Conflicts: " + details
        )
    return diagnostics


def discover_recording_files(directory: str | Path) -> list[Path]:
    """List supported files under a local dataset directory in deterministic order."""
    root = Path(directory).expanduser()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    return [path for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in SUPPORTED_RECORDING_SUFFIXES]


def load_recording_directory_detailed(
    directory: str | Path,
    sampling_rate: float = 12000.0,
    file_settings: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[Recording], list[str]]:
    """Load local CSV/MAT files with optional per-relative-path metadata settings."""
    root = Path(directory).expanduser()
    paths = discover_recording_files(root)
    if not paths:
        raise ValueError("No .csv or .mat files were found in the selected directory.")
    settings_by_path = file_settings or {}
    records: list[Recording] = []
    errors: list[str] = []
    for path in paths:
        relative = str(path.relative_to(root))
        settings = settings_by_path.get(relative, {})
        label = settings.get("label") or infer_fault_label(" ".join(path.relative_to(root).parts))
        fs = settings.get("sampling_rate", sampling_rate)
        if "recording_id" in settings:
            rid = str(settings["recording_id"]).strip()
        else:
            rid = str(path.relative_to(root).with_suffix(""))
        provenance = settings.get("provenance", "local_experimental_or_dataset")
        try:
            if not rid:
                raise ValueError("Recording ID cannot be blank. Enter a unique ID or a verified shared acquisition-group ID.")
            data = path.read_bytes()
            if path.suffix.lower() == ".csv":
                rec = load_csv_bytes(
                    path.name,
                    data,
                    fs,
                    signal_column=settings.get("signal_column"),
                    label_override=label,
                    assigned_recording_id=rid,
                    provenance=provenance,
                )
            else:
                rec = load_mat_bytes(
                    path.name,
                    data,
                    fs,
                    label_override=label,
                    sensor_preference=settings.get("sensor_preference", "DE"),
                    variable_name=settings.get("variable_name"),
                    assigned_recording_id=rid,
                    provenance=provenance,
                )
            rec.metadata["source_identifier"] = relative
            records.append(rec)
        except Exception as exc:
            errors.append(f"{relative}: {exc}")
    if records:
        try:
            validate_recordings(records)
        except ValueError as exc:
            errors.append(str(exc))
    if not records:
        raise ValueError("No recordings could be loaded:\n" + "\n".join(errors[:20]))
    return records, errors


def load_recording_directory(directory: str | Path, sampling_rate: float = 12000.0) -> list[Recording]:
    """Backwards-compatible local directory loader; use the detailed variant to surface per-file errors."""
    records, errors = load_recording_directory_detailed(directory, sampling_rate=sampling_rate)
    if errors and not records:
        raise ValueError("No recordings could be loaded:\n" + "\n".join(errors[:20]))
    return records


def recordings_summary(records: list[Recording]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "recording_id": r.recording_id,
            "source": r.source_name,
            "label": r.label or "Unlabelled",
            "samples": int(r.signal.size),
            "sampling_rate_hz": r.sampling_rate,
            "duration_s": r.signal.size / r.sampling_rate,
            "sensor": r.sensor,
            "provenance": r.metadata.get("provenance", "unknown"),
            **{f"meta_{k}": v for k, v in r.metadata.items() if np.isscalar(v)},
        }
        for r in records
    ])


def _summarise_import_errors(errors: list[str]) -> dict[str, Any]:
    """Keep file-level failures visible; count signal defects when the loader reports them."""
    missing = non_numeric = non_finite = 0
    for error in errors:
        match = re.search(r"contains (\d+) missing, (\d+) non-numeric, and (\d+) non-finite value", str(error))
        if match:
            missing += int(match.group(1))
            non_numeric += int(match.group(2))
            non_finite += int(match.group(3))
    return {
        "rejected_files": len(errors),
        "missing_samples_rejected": missing,
        "non_numeric_samples_rejected": non_numeric,
        "non_finite_samples_rejected": non_finite,
        "errors": list(errors),
    }


def dataset_quality_report(
    records: list[Recording], window_size: int = 2048, import_errors: list[str] | None = None
) -> dict[str, Any]:
    """Summarise accepted recordings plus file-level errors from the latest import."""
    if not records:
        return {
            "recordings": 0, "independent_recording_groups": 0, "labelled_recordings": 0, "unlabelled_recordings": 0,
            "duplicate_recording_ids": 0, "duplicate_id_groups": {}, "conflicting_label_ids": {},
            "short_recordings": 0, "invalid_values": 0, "missing_samples": 0,
            "sampling_rates_hz": [], "class_counts": {}, "provenance_counts": {},
            "length_samples_min": None, "length_samples_median": None, "length_samples_max": None,
            "class_imbalance_ratio": None,
            "latest_import": _summarise_import_errors(import_errors or []),
        }
    summary = recordings_summary(records)
    labelled_groups = summary.loc[summary["label"] != "Unlabelled", ["recording_id", "label"]].drop_duplicates()
    labels = labelled_groups.groupby("label")["recording_id"].nunique().astype(int).to_dict()
    provenance = summary["provenance"].value_counts().to_dict()
    diagnostics = recording_id_diagnostics(records)
    minimum_label_count = min(labels.values()) if labels else 0
    maximum_label_count = max(labels.values()) if labels else 0
    return {
        "recordings": len(records),
        "independent_recording_groups": int(summary["recording_id"].nunique()),
        "labelled_recordings": int(sum(record.label is not None for record in records)),
        "unlabelled_recordings": int(sum(record.label is None for record in records)),
        "duplicate_recording_ids": diagnostics["duplicate_recording_rows"],
        "duplicate_id_groups": diagnostics["duplicate_groups"],
        "conflicting_label_ids": diagnostics["conflicting_label_ids"],
        "short_recordings": int(sum(record.signal.size < window_size for record in records)),
        # Missing/non-finite values are rejected at ingestion, so these should remain zero.
        "invalid_values": int(sum((~np.isfinite(record.signal)).sum() for record in records)),
        "missing_samples": 0,
        "sampling_rates_hz": sorted({float(record.sampling_rate) for record in records}),
        "class_counts": labels,
        "provenance_counts": provenance,
        "length_samples_min": int(summary["samples"].min()),
        "length_samples_median": float(summary["samples"].median()),
        "length_samples_max": int(summary["samples"].max()),
        "class_imbalance_ratio": (maximum_label_count / minimum_label_count) if minimum_label_count else None,
        "latest_import": _summarise_import_errors(import_errors or []),
    }
