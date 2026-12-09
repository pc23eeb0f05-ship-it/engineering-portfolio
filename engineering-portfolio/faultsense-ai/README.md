# FaultSense AI

**Intelligent Fault Detection & Predictive Maintenance Platform**

FaultSense AI is a Python and Streamlit engineering portfolio project. It imports rotating-machinery vibration measurements, performs signal processing and feature extraction, trains classical machine-learning classifiers, evaluates them with recording-level separation, and classifies a new compatible recording.

The initial scope is bearing-condition classification across four labels: **Healthy**, **Inner Race Fault**, **Outer Race Fault**, and **Ball Fault**. This is a research demonstrator, not a certified industrial monitoring or safety system.

## What is implemented

- CSV and standard MATLAB v7 `.mat` ingestion.
- Per-file selection of CSV vibration column, label, sampling frequency and acquisition ID.
- Per-file selection of the MATLAB sensor preference and exact signal variable, with a visible warning for sensor fallback.
- RPM metadata extraction where a suitable MATLAB RPM variable is present.
- Local-directory import with per-recording settings and individual file errors.
- Per-file provenance metadata for user-verified CWRU, user-collected experiments, unverified local datasets, synthetic demonstrations and inference uploads.
- Validation of numeric finite samples, sampling frequency, recording IDs and label consistency, with missing, non-numeric and non-finite sample counts retained in the latest-import quality report.
- Mean removal, optional per-recording z-score normalization and fixed-length overlapping windows.
- Time-domain features: mean, standard deviation, variance, RMS, peak, peak-to-peak, skewness, Pearson kurtosis, crest factor, shape factor and impulse factor.
- Frequency-domain features: dominant frequency, spectral centroid, spectral bandwidth, spectral energy, frequency RMS and five Nyquist-relative band-energy totals.
- Single-sided Hann-windowed FFT amplitude spectrum, Welch PSD and spectrogram visualization.
- Logistic Regression, Random Forest, Support Vector Machine and Gradient Boosting pipelines.
- Class-stratified recording-level holdout and optional `StratifiedGroupKFold` cross-validation.
- Accuracy, weighted and macro precision/recall/F1, confusion matrix, per-class report, class/group counts and split audit.
- Held-out permutation feature importance.
- Versioned Joblib artifacts with feature schema, preprocessing settings, per-recording metadata manifest, sample-rate metadata, dataset provenance, data fingerprint, exact holdout evaluation signature and software versions.
- Inference with the artifact's stored preprocessing settings, window-level prediction distribution, probability output when supported, and sample-rate/feature-range cautions.
- Dataset quality summary with latest-import error details, plus downloadable feature matrix (CSV), evaluation metrics/report (CSV/JSON), prediction distribution (CSV) and prediction report (JSON).
- Deterministic synthetic demonstration records for UI walkthroughs and tests. They are explicitly not CWRU or factory measurements.

## Dataset: CWRU Bearing Data Center

Primary reference: [Case Western Reserve University Bearing Data Center — Download a Data File](https://engineering.case.edu/bearingdatacenter/download-data-file).

The official page describes MATLAB-format records and explains the common signal variable suffixes:

- `DE`: drive-end accelerometer
- `FE`: fan-end accelerometer
- `BA`: base accelerometer
- `time`: time-series signal
- `RPM`: motor rotational speed during testing

The official page specifies 12,000 samples/second and 48,000 samples/second for drive-end experiments; fan-end data is sampled at 12,000 samples/second. Choose the rate that belongs to the exact record you load. The application does not infer sample rate or fault class from a numeric record ID.

**Actual CWRU measurements are not bundled with this repository.** Obtain the data from the official provider, confirm labels using the provider's tables, and import the records yourself. The initial implementation has not been trained or independently validated against genuine CWRU records.

The official download page documents data structure but does not state an explicit dataset licence on that page. Verify terms, attribution and redistribution permission with the provider before sharing the raw records or using them commercially.

## Requirements

- Python 3.10 or later (Python 3.11 recommended)
- Windows, macOS or Linux
- Packages listed in `requirements.txt`

Streamlit is the application framework. The package is not vendored into the repository; it is installed in your own virtual environment.

## Install and run on Windows PowerShell

Open PowerShell in the extracted `faultsense-ai` folder.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation for this terminal session, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The app normally opens at `http://localhost:8501`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Troubleshooting

- **`streamlit` not found:** confirm the virtual environment is active, then run `python -m pip show streamlit`. Install with `python -m pip install -r requirements.txt`.
- **Import or dependency conflict:** use a fresh `.venv`, upgrade pip, then install from `requirements.txt`. Avoid mixing system Python and virtual-environment packages.
- **PowerShell activation blocked:** use the process-scoped execution-policy command above; it does not change the machine-wide policy.
- **Port 8501 is busy:** run `python -m streamlit run app.py --server.port 8502` and open `http://localhost:8502`.
- **Upload exceeds the configured limit:** `.streamlit/config.toml` sets a 500 MB limit. Increase `server.maxUploadSize` only when adequate local memory and storage are available.
- **MATLAB v7.3/HDF5 error:** export the recording as a standard MATLAB v7 `.mat` file or convert the selected vibration channel to CSV. The lightweight loader does not currently parse HDF5-backed v7.3 files.

## Import genuine CWRU recordings

1. Download the required MATLAB records from the [official CWRU page](https://engineering.case.edu/bearingdatacenter/download-data-file).
2. Read the official tables and record the correct fault class, defect type/severity if relevant, sensor location, motor load and sampling rate for each file.
3. Open **Dataset Explorer** and upload one or more `.mat` files. Each file has its own configuration panel.
4. Select the preferred sensor (`DE`, `FE` or `BA`) and inspect the exact MATLAB variable chosen, such as `X105_DE_time`. If the requested sensor is missing, the app warns before import.
5. Enter the correct sample rate for each recording. CWRU drive-end measurements include both 12 kHz and 48 kHz groups; fan-end data uses 12 kHz.
6. Assign the fault label using the official metadata. Do not infer the class from a numeric ID alone.
7. Keep the generated unique recording ID for each independent acquisition. Reuse an ID only when multiple files/channels are genuinely part of the same original acquisition; the app will group them together and never split them across training and test partitions.
8. Confirm the loaded metadata and provenance before feature extraction.

For local directory import, use **Scan local directory** and set the label, sampling rate, recording ID and sensor/column for every file. A recommended layout is shown in `data/README.md`.

### Dataset provenance rules

- `cwru_verified`: selected by the user only after checking the record origin and fault label against the official CWRU source tables. This is a user assertion; the application does not independently authenticate downloaded files.
- `user_experimental`: measurements identified by the user as their own experimental data.
- `local_experimental_or_dataset`: other user-supplied/local data whose source has not been verified as CWRU.
- `synthetic_demo`: generated signals for testing the workflow; not measured data.
- `user_inference`: a new file being classified, not training data.

Dataset Explorer asks for provenance separately for every imported file. A numeric filename or MATLAB variable name never causes a recording to be labelled as CWRU automatically.

If one file fails validation, other valid files can still be imported. Review each error and do not treat an incomplete import as a complete dataset.

## Suggested demonstration workflow

1. **Dataset Explorer:** choose the synthetic demonstration dataset to exercise the application without external downloads.
2. **Signal Analysis:** inspect raw/preprocessed waveforms, FFT, Welch PSD and spectrogram.
3. **Feature Engineering:** set window length and overlap, extract the feature table, review the glossary and download the CSV.
4. **Model Training:** choose one of the four classifiers and set its parameters, split fraction, seed and grouped cross-validation preference.
5. **Model Evaluation:** review class-level metrics, confusion matrix, recording IDs on each side, class counts, cross-validation and held-out permutation importance.
6. **Fault Detection:** upload a separate compatible recording and inspect the predicted class and window-level distribution.

Synthetic model scores are only a smoke test of the software workflow. They are not evidence of CWRU or field performance.

## Signal processing and feature definitions

The application validates every selected signal as a finite numeric vector and validates that sampling frequency is positive and finite. Mean removal is a constant detrend. Optional normalization uses the mean and standard deviation of each complete recording before segmentation; it is not a dataset-wide fitted transform.

The FFT is mean-removed and Hann-windowed. Its single-sided amplitude spectrum is corrected by the window coherent gain; interior positive-frequency bins are doubled, while DC and (for even-length signals) the Nyquist bin are not. Welch's PSD uses density scaling (input-amplitude squared per Hz).

The spectral-energy feature is the sum of one-sided Hann-window-normalized power bins. It approximates a window-weighted mean-square amplitude and has input-amplitude-squared units; it is not physical energy in joules. Band energies are sums of bins over five fixed bands expressed as fractions of Nyquist frequency. The feature glossary in the dashboard gives a short engineering interpretation of each calculated feature.

## Evaluation and leakage prevention

A window-level random split can leak information if windows from one original acquisition are divided between training and test data. FaultSense AI therefore:

- retains `recording_id` for every window;
- rejects a recording ID associated with multiple labels;
- creates a class-stratified holdout from whole recording groups;
- requires at least two independent recordings per class so every class can appear in both partitions;
- reports group IDs, recording counts and window counts for each side; and
- never silently falls back to a window-level random split.

Optional `StratifiedGroupKFold` cross-validation uses whole recording IDs. Median imputation and scaling are inside each scikit-learn pipeline, so their fitted values are learned independently inside each CV training fold. Signal detrending/normalization are performed independently within each original recording before window-level features are calculated.

A recording-level split is necessary but does not demonstrate generalization to unseen machines, loads, mounting arrangements, sensors or environments. CWRU is a controlled laboratory dataset; any cross-load or cross-machine claim requires a separately designed experiment.

## Model artifacts and inference

Model artifacts are stored under `models/` and excluded from Git by default. Each artifact records:

- model name, hyperparameters, random seed and UTC training timestamp;
- artifact and feature-schema versions;
- ordered feature column names;
- window size, overlap, detrending and normalization settings;
- training sampling rates, dataset provenance and source identifiers;
- group split membership and evaluation metrics;
- a dataset fingerprint including source identity and extracted feature values; and
- Python / NumPy / pandas / scikit-learn versions.

Prediction applies the stored preprocessing and feature order. A mismatch in sampling rate or training feature reference is surfaced as a caution; the simple percentile check is not a validated out-of-distribution detector. Model probability outputs are estimates and are not guaranteed to be calibrated for new equipment or operating conditions. Only load Joblib artifacts from sources you trust.

## Tests

Run the regression suite:

```powershell
python -m pytest -q
```

Or on macOS/Linux:

```bash
python -m pytest -q
```

Tests use small deterministic generated signals and do not require downloading CWRU files.

## Deployment readiness

The repository contains a Streamlit entry point, pinned-compatible dependency ranges and relative paths. For Streamlit Community Cloud, push the repository to your own GitHub repository, create a new Streamlit app, select `app.py` as the main file and deploy. Raw data and local model artifacts are not included; upload the data during the session or provide a deliberate external storage solution for a persistent deployment. Do not commit private datasets, credentials or trained artifacts without permission.

This source project has **not** been deployed. No hosted URL is claimed. See `DEPLOYMENT.md` for a deployment checklist and `VALIDATION.md` for the verified checks and remaining local validation steps.

## Project structure

```text
faultsense-ai/
├── app.py
├── .streamlit/config.toml
├── pages/                 # Eight Streamlit pages
├── src/                   # Data, DSP, features, models, evaluation, inference
├── tests/                 # Deterministic unit and regression tests
├── models/                # Local model artifacts (gitignored)
├── data/                  # Dataset usage notes and empty data directories
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
├── VALIDATION.md
├── DEPLOYMENT.md
└── .gitignore
```

## Citation

When using genuine CWRU recordings, cite the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter) and follow its applicable terms. FaultSense AI is an independent portfolio project and is not affiliated with or endorsed by CWRU.
