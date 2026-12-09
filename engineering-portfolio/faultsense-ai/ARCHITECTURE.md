# FaultSense AI — Architecture

## End-to-end data flow

```mermaid
flowchart TD
    A[CSV or standard MATLAB v7 file] --> B[Per-file configuration]
    B --> C[Signal-column / MATLAB-variable selection]
    C --> D[Sampling rate, sensor, label and acquisition ID]
    D --> E[Numeric and finite-value validation]
    E --> F[Provenance and recording identity checks]
    F --> G[Per-record detrending / optional normalization]
    G --> H[Fixed-length segmentation]
    H --> I[Time-domain and frequency-domain features]
    I --> J[Feature table with recording_id]
    J --> K[Class-stratified recording-level holdout]
    K --> L[Imputer / optional scaler pipeline]
    L --> M[Classical ML classifier]
    M --> N[Holdout metrics and split audit]
    M --> O[Versioned Joblib model artifact]
    O --> P[New CSV / MATLAB recording]
    P --> Q[Artifact compatibility validation]
    Q --> R[Same preprocessing and feature schema]
    R --> S[Window predictions and class estimates]
    S --> T[Streamlit dashboard and downloadable reports]
```

## Modules

| Module | Responsibility |
|---|---|
| `src/data_loader.py` | `Recording` data model, CSV/MAT parsing, per-file metadata, MATLAB sensor selection, provenance, local-directory import and group identity diagnostics. |
| `src/preprocessing.py` | finite-value validation, constant detrending, optional per-record z-score normalization and fixed-window segmentation. |
| `src/signal_features.py` | time-domain statistics, one-sided FFT, Welch PSD, spectrogram support and feature glossary. |
| `src/feature_extraction.py` | shared feature-table generation for training and inference; preserves recording/source metadata. |
| `src/evaluation.py` | stratified recording-group holdout and classification metrics. |
| `src/model_training.py` | four estimator pipelines, grouped cross-validation, artifact provenance and compatibility validation. |
| `src/prediction.py` | artifact-checked inference, window-level results, class probability averages and cautious feature-range checks. |
| `src/visualization.py` | reusable Plotly charts. |
| `pages/` | Overview, Dataset Explorer, Signal Analysis, Feature Engineering, Model Training, Model Evaluation, Fault Detection and Methodology pages. |

## Recording identity and leakage prevention

Every input file receives a unique generated recording ID unless the user explicitly supplies an ID. Multiple files may share an ID only when they are derived from the same original acquisition (for example, separately imported channels/segments). A shared ID with conflicting fault labels is rejected. Repeated IDs with a consistent label are visible in the quality report and are treated as one group.

The holdout is stratified at the recording-group level, not at the window level. It requires at least two independent recording IDs per class so every supported class can appear in training and holdout. Whole IDs are assigned to one partition only. Optional `StratifiedGroupKFold` cross-validation applies the same grouping constraint. A dataset fingerprint captures source identifiers, source names, sensor, sample-rate, RPM, provenance and extracted feature values; an evaluation signature additionally captures the random seed, requested holdout fraction and exact train/holdout recording IDs, so model comparisons can distinguish a shared dataset from a genuinely identical test split.

## Signal and feature calculations

Signal preprocessing is applied independently to each source recording before it is segmented. It does not estimate a global transform using data from the other recordings. Each window is described by its time-domain and frequency-domain features. The FFT amplitude spectrum uses a Hann window and coherent-gain correction. Spectral power bins are normalized by window energy and folded into a one-sided spectrum; their sum approximates window-weighted mean-square amplitude.

The model estimator is a scikit-learn pipeline. Median imputation and standardization (for Logistic Regression and SVM) are fitted during training and within each cross-validation fold, rather than before the split.

## Model artifact

Each artifact contains:

- artifact schema and feature schema versions;
- fitted estimator pipeline and ordered feature columns;
- class names;
- window size, overlap, detrending and normalization settings;
- per-recording metadata manifest (labels, sample rates, sensor, provenance, source identifiers and window counts), provenance counts and source identifiers;
- dataset fingerprint calculated from source identity and feature values;
- train/holdout recording IDs and per-class counts;
- random seed, model parameters, evaluation metrics and UTC timestamp; and
- key software versions.

Inference validates the artifact and reuses the saved preprocessing and feature order. It warns on unseen sampling rates and feature medians outside the training reference range. This range check is only a simple caution, not a validated novelty detector.

## Data quality and exports

The Dataset Explorer reports quality metrics for accepted recordings and preserves rejected files from the latest import, including missing, non-numeric and non-finite signal counts when available. Feature matrices, evaluation reports and prediction summaries can be exported.

## Provenance model

The application distinguishes user-verified CWRU provenance (`cwru_verified`), user-collected experimental data (`user_experimental`), other local/user-supplied datasets (`local_experimental_or_dataset`), generated demo signals (`synthetic_demo`) and inference recordings (`user_inference`). The CWRU selection is explicitly a user assertion, not a cryptographic or provider-authenticated validation. A `.mat` suffix, numeric filename or MATLAB variable never causes a file to be labelled CWRU automatically.

## Known limitations

- MATLAB v7.3/HDF5 is detected but not parsed; the file must be exported to standard v7 MAT or CSV. The v7.3 detector checks the MATLAB header and the HDF5 signature at the typical 512-byte user-block offset.
- CWRU data are not bundled and actual CWRU model validation has not been performed in this repository.
- Sample rate and fault label must be correctly assigned by the user.
- A group-disjoint split does not prove generalization to new machines, loads or environments.
- The percentile range check is not a formal out-of-distribution detector.
- Streamlit hosting and model/dataset persistence require a separate deployment environment.
