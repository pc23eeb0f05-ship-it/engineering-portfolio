# Dataset directory and CWRU import notes

Raw measurements are not bundled. Do not commit CWRU or other third-party measurement files unless the applicable terms allow redistribution.

## Suggested local layout

```text
data/
  raw/
    Healthy/
      normal_recording_1.mat
    Inner Race Fault/
      inner_race_recording_1.mat
    Outer Race Fault/
      outer_race_recording_1.mat
    Ball Fault/
      ball_recording_1.mat
```

The folder names above are explicit class names understood by the local scanner. Numeric CWRU file IDs are **not** interpreted as class labels. Confirm each label from the official source tables. In Dataset Explorer, scan the folder and configure each file's fault class, sample rate, acquisition ID, sensor and MATLAB variable (or CSV signal column).

## CWRU MATLAB files

Official reference: <https://engineering.case.edu/bearingdatacenter/download-data-file>.

Common MATLAB variable suffixes are:

- `DE_time`: drive-end accelerometer signal;
- `FE_time`: fan-end accelerometer signal;
- `BA_time`: base accelerometer signal;
- `RPM`: motor rotational speed metadata.

The official page specifies drive-end experiments at 12,000 and 48,000 samples/second, and fan-end measurements at 12,000 samples/second. Enter the correct sample rate for each specific record; do not assume all `.mat` files share one rate. The loader preserves the selected MATLAB variable name and warns when the requested sensor is not available.

MATLAB v7.3 files are HDF5-based and are not supported directly by this lightweight reader. Export to standard MATLAB v7 `.mat` or convert the selected vibration channel to CSV.

## Recording IDs

Every independent source acquisition must have a unique `recording_id`. If multiple files contain channels or segments from the same original acquisition, give them the same ID so all derived windows remain in one evaluation group. Do not reuse an ID for unrelated records; a repeated ID with different labels is rejected.

## Provenance

Dataset Explorer asks for provenance independently for each file. Choose `cwru_verified` only after personally confirming the source record and class in the official CWRU tables; this is recorded as a user assertion, not independently authenticated by the software. User-collected lab data can be marked `user_experimental`; other local sources remain `local_experimental_or_dataset`. Preserve the source record/table reference, sensor location, load, defect type/severity and sampling rate in your dataset notes. The official download page describes the measurement format but does not state an explicit licence on that page; check usage and redistribution terms with the provider.
