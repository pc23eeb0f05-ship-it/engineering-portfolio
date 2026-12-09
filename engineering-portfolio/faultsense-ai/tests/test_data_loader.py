from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from src.data_loader import infer_fault_label, load_csv_bytes, load_mat_bytes


def test_csv_loader_uses_selected_signal_and_explicit_label():
    frame = pd.DataFrame({"time": np.arange(100), "accel": np.sin(np.arange(100)), "label": ["healthy"] * 100})
    rec = load_csv_bytes("sample.csv", frame.to_csv(index=False).encode(), 12000, signal_column="accel", label_column="label")
    assert rec.label == "Healthy"
    assert rec.signal.size == 100
    assert rec.sampling_rate == 12000


def test_csv_loader_rejects_non_numeric_signal_values():
    csv = b"vibration\n1\n2\nnope\n4\n"
    with pytest.raises(ValueError, match="non-numeric"):
        load_csv_bytes("sample.csv", csv, 12000, signal_column="vibration")


def test_mat_loader_selects_drive_end_and_rpm():
    buffer = BytesIO()
    savemat(buffer, {"X105_DE_time": np.sin(np.arange(2048)), "X105_FE_time": np.cos(np.arange(2048)), "X105RPM": np.array([[1797]])})
    rec = load_mat_bytes("105.mat", buffer.getvalue(), 12000, label_override="Inner Race Fault", sensor_preference="DE")
    assert rec.metadata["signal_variable"] == "X105_DE_time"
    assert rec.metadata["motor_rpm"] == 1797
    assert rec.label == "Inner Race Fault"


def test_mat_loader_selects_requested_sensor():
    buffer = BytesIO()
    savemat(buffer, {"X105_DE_time": np.ones(100), "X105_FE_time": np.full(100, 2.0)})
    rec = load_mat_bytes("105.mat", buffer.getvalue(), 12000, sensor_preference="FE")
    assert rec.metadata["signal_variable"] == "X105_FE_time"
    assert np.all(rec.signal == 2.0)


def test_fault_label_inference_uses_whole_tokens():
    assert infer_fault_label("Outer_Race_Fault_021.mat") == "Outer Race Fault"
    assert infer_fault_label("IR007_0.mat") == "Inner Race Fault"
    assert infer_fault_label("recording_healthy.csv") == "Healthy"
    assert infer_fault_label("rotor_recording_17.mat") is None


def test_local_directory_loader_uses_explicit_class_folders(tmp_path):
    from src.data_loader import load_recording_directory

    healthy_dir = tmp_path / "Healthy"
    inner_dir = tmp_path / "Inner Race Fault"
    healthy_dir.mkdir()
    inner_dir.mkdir()
    pd.DataFrame({"vibration": np.sin(np.arange(128))}).to_csv(healthy_dir / "healthy_a.csv", index=False)
    pd.DataFrame({"vibration": np.cos(np.arange(128))}).to_csv(inner_dir / "inner_a.csv", index=False)
    records = load_recording_directory(tmp_path, sampling_rate=12000)
    assert {record.label for record in records} == {"Healthy", "Inner Race Fault"}
    assert len({record.recording_id for record in records}) == 2


def test_csv_loader_does_not_guess_between_multiple_numeric_columns():
    frame = pd.DataFrame({"time_s": np.arange(50), "accel_x": np.sin(np.arange(50)), "temperature": np.full(50, 25.0)})
    with pytest.raises(ValueError, match="multiple numeric columns"):
        load_csv_bytes("mixed.csv", frame.to_csv(index=False).encode(), 12000)
    rec = load_csv_bytes("mixed.csv", frame.to_csv(index=False).encode(), 12000, signal_column="accel_x")
    assert rec.metadata["signal_column"] == "accel_x"


def test_default_csv_recording_ids_are_file_specific():
    from src.data_loader import stable_upload_id

    a = b"vibration\n1\n2\n3\n"
    b = b"vibration\n4\n5\n6\n"
    id_a = stable_upload_id("same.csv", a, ordinal=0)
    id_b = stable_upload_id("same.csv", b, ordinal=1)
    assert id_a != id_b
    rec_a = load_csv_bytes("same.csv", a, 12000, signal_column="vibration", upload_ordinal=0)
    rec_b = load_csv_bytes("same.csv", b, 12000, signal_column="vibration", upload_ordinal=1)
    assert rec_a.recording_id != rec_b.recording_id


def test_mat_loader_warns_when_requested_sensor_is_missing():
    buffer = BytesIO()
    savemat(buffer, {"X105_FE_time": np.cos(np.arange(128))})
    rec = load_mat_bytes("recording.mat", buffer.getvalue(), 12000, sensor_preference="DE")
    assert rec.metadata["signal_variable"] == "X105_FE_time"
    assert "Requested DE sensor was unavailable" in rec.metadata["sensor_selection_warning"]


def test_matlab_v73_files_receive_actionable_error():
    from src.data_loader import load_mat_bytes

    with pytest.raises(ValueError, match="v7.3/HDF5"):
        load_mat_bytes("new_format.mat", b"\x89HDF\r\n\x1a\n" + b"0" * 32, 12000)


def test_recording_ids_cannot_mix_fault_labels():
    from src.data_loader import Recording, validate_recordings

    records = [
        Recording("shared", np.ones(100), 12000, "Healthy"),
        Recording("shared", np.ones(100), 12000, "Ball Fault"),
    ]
    with pytest.raises(ValueError, match="cannot contain multiple fault labels"):
        validate_recordings(records)


def test_repeated_same_label_ids_are_reported_as_shared_groups():
    from src.data_loader import Recording, recording_id_diagnostics, validate_recordings

    records = [
        Recording("same-acquisition", np.ones(100), 12000, "Healthy"),
        Recording("same-acquisition", np.zeros(100), 12000, "Healthy"),
    ]
    diagnostics = validate_recordings(records)
    assert diagnostics["duplicate_groups"] == {"same-acquisition": 2}
    assert recording_id_diagnostics(records)["duplicate_recording_rows"] == 2


def test_directory_loader_accepts_per_recording_sampling_rate_and_signal_column(tmp_path):
    from src.data_loader import load_recording_directory_detailed

    class_dir = tmp_path / "Healthy"
    class_dir.mkdir()
    path = class_dir / "normal.csv"
    pd.DataFrame({"clock": np.arange(100), "accel": np.sin(np.arange(100))}).to_csv(path, index=False)
    records, errors = load_recording_directory_detailed(
        tmp_path,
        file_settings={
            "Healthy/normal.csv": {
                "label": "Healthy",
                "sampling_rate": 48000,
                "recording_id": "healthy-load-1",
                "signal_column": "accel",
            }
        },
    )
    assert not errors
    assert records[0].sampling_rate == 48000
    assert records[0].recording_id == "healthy-load-1"
    assert records[0].metadata["signal_column"] == "accel"


def test_directory_loader_returns_good_files_and_individual_errors(tmp_path):
    from src.data_loader import load_recording_directory_detailed

    healthy_dir = tmp_path / "Healthy"
    healthy_dir.mkdir()
    pd.DataFrame({"vibration": np.sin(np.arange(100))}).to_csv(healthy_dir / "good.csv", index=False)
    pd.DataFrame({"x": ["bad", "not numeric"]}).to_csv(healthy_dir / "bad.csv", index=False)
    records, errors = load_recording_directory_detailed(tmp_path, sampling_rate=12000)
    assert len(records) == 1
    assert len(errors) == 1
    assert "bad.csv" in errors[0]


def test_matlab_v73_header_with_hdf5_signature_at_512_is_detected():
    from src.data_loader import load_mat_bytes

    prefix = b"MATLAB 7.3 MAT-file, Platform: GLNXA64"
    header = prefix + (b" " * (512 - len(prefix))) + b"\x89HDF\r\n\x1a\n" + (b"0" * 32)
    with pytest.raises(ValueError, match="v7.3/HDF5"):
        load_mat_bytes("matlab73.mat", header, 12000)


def test_quality_report_counts_independent_acquisitions_not_sensor_files():
    from src.data_loader import Recording, dataset_quality_report

    records = [
        Recording("acq-1", np.ones(100), 12000, "Healthy", "de.csv", "DE"),
        Recording("acq-1", np.ones(100), 12000, "Healthy", "fe.csv", "FE"),
        Recording("acq-2", np.ones(100), 12000, "Healthy", "another.csv", "DE"),
    ]
    report = dataset_quality_report(records)
    assert report["recordings"] == 3
    assert report["independent_recording_groups"] == 2
    assert report["class_counts"] == {"Healthy": 2}


def test_complex_vibration_samples_are_rejected_instead_of_truncated():
    from src.data_loader import Recording

    with pytest.raises(ValueError, match="real-valued"):
        Recording("complex", np.ones(32, dtype=complex) * (1 + 2j), 12000)


def test_uploaded_csv_preserves_user_selected_provenance():
    record = load_csv_bytes(
        "cwru_verified.csv", b"vibration\n0.1\n0.2\n0.3\n", 12000,
        signal_column="vibration", label_override="Healthy",
        assigned_recording_id="cwru-normal-1", provenance="cwru_verified",
    )
    assert record.metadata["provenance"] == "cwru_verified"
    assert record.metadata["source_identifier"] == "cwru_verified.csv"


def test_directory_loader_preserves_per_file_provenance_and_source_identity(tmp_path):
    from src.data_loader import load_recording_directory_detailed

    folder = tmp_path / "Healthy"
    folder.mkdir()
    (folder / "normal.csv").write_text("vibration\n0.1\n0.2\n0.3\n", encoding="utf-8")
    records, errors = load_recording_directory_detailed(
        tmp_path,
        file_settings={
            "Healthy/normal.csv": {
                "label": "Healthy", "sampling_rate": 12000,
                "recording_id": "normal-acquisition",
                "signal_column": "vibration", "provenance": "cwru_verified",
            }
        },
    )
    assert not errors
    assert records[0].metadata["provenance"] == "cwru_verified"
    assert records[0].metadata["source_identifier"] == "Healthy/normal.csv"


def test_synthetic_records_are_explicitly_marked_as_synthetic():
    from src.demo_data import make_synthetic_demo_recordings

    records = make_synthetic_demo_recordings(recordings_per_class=2, sampling_rate=3000, duration_seconds=0.2)
    assert all(record.metadata["provenance"] == "synthetic_demo" for record in records)
    assert all("not measured" in record.metadata["provenance_note"] for record in records)


def test_csv_error_reports_missing_non_numeric_and_non_finite_samples():
    csv = b'vibration\n1.0\n""\nunknown\ninf\n'
    with pytest.raises(ValueError, match=r"1 missing, 1 non-numeric, and 1 non-finite"):
        load_csv_bytes("bad.csv", csv, 12000, signal_column="vibration")


def test_quality_report_includes_latest_import_rejection_details():
    from src.data_loader import Recording, dataset_quality_report

    records = [Recording("healthy-1", np.sin(np.arange(128)), 12000, "Healthy")]
    errors = [
        "bad.csv: Signal column 'vibration' contains 2 missing, 1 non-numeric, and 3 non-finite value(s). Clean the data before loading.",
        "broken.mat: Unsupported format",
    ]
    report = dataset_quality_report(records, import_errors=errors)
    assert report["latest_import"]["rejected_files"] == 2
    assert report["latest_import"]["missing_samples_rejected"] == 2
    assert report["latest_import"]["non_numeric_samples_rejected"] == 1
    assert report["latest_import"]["non_finite_samples_rejected"] == 3


def test_local_directory_loader_rejects_explicit_blank_recording_id(tmp_path):
    from src.data_loader import load_recording_directory_detailed

    folder = tmp_path / "Healthy"
    folder.mkdir()
    (folder / "normal.csv").write_text("vibration\n0.1\n0.2\n0.3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Recording ID cannot be blank"):
        load_recording_directory_detailed(
            tmp_path,
            file_settings={
                "Healthy/normal.csv": {
                    "label": "Healthy", "sampling_rate": 12000,
                    "recording_id": "", "signal_column": "vibration",
                }
            },
        )


def test_local_directory_supports_different_signal_columns_per_csv(tmp_path):
    from src.data_loader import load_recording_directory_detailed

    healthy = tmp_path / "Healthy"
    inner = tmp_path / "Inner Race Fault"
    healthy.mkdir()
    inner.mkdir()
    (healthy / "one.csv").write_text("time,accel_x\n0,0.1\n1,0.2\n2,0.3\n", encoding="utf-8")
    (inner / "two.csv").write_text("timestamp,vibration_y\n0,0.4\n1,0.5\n2,0.6\n", encoding="utf-8")
    records, errors = load_recording_directory_detailed(
        tmp_path,
        file_settings={
            "Healthy/one.csv": {"label": "Healthy", "recording_id": "one", "sampling_rate": 12000, "signal_column": "accel_x"},
            "Inner Race Fault/two.csv": {"label": "Inner Race Fault", "recording_id": "two", "sampling_rate": 48000, "signal_column": "vibration_y"},
        },
    )
    assert not errors
    assert {record.metadata["signal_column"] for record in records} == {"accel_x", "vibration_y"}
    assert {record.sampling_rate for record in records} == {12000.0, 48000.0}
