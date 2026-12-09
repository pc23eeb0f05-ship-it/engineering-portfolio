# FaultSense AI — Validation record

This document distinguishes checks completed in the build environment from checks that still require a local installation or real measurement data.

## Checks completed

- Automated tests: **50 passed** using `python -m pytest -q`.
- Python syntax compilation: `python -m compileall -q app.py src pages tests` completed successfully.
- Core modules and all Streamlit page modules imported with a lightweight Streamlit API stub.
- `app.py` import/navigation wiring smoke test passed with a Streamlit API stub.
- Deterministic synthetic-data workflows exercised all four classifiers: Logistic Regression, Random Forest, Support Vector Machine and Gradient Boosting.
- Recording-group holdout and grouped cross-validation tests checked that a recording ID cannot appear in both partitions.
- Signal-processing tests checked a known sinusoid's FFT peak/amplitude and spectral-energy normalization, plus zero/near-constant and invalid-input cases.
- Import tests checked per-file CSV signal columns, per-record sample rates and provenance, MATLAB sensor preferences/fallback warnings, v7.3/HDF5 detection, recording-ID conflicts and file-level import errors.
- Artifact tests checked serialization, loading, feature-schema compatibility, shared preprocessing for inference and provenance/reproducibility metadata.
- ZIP archive integrity should be checked after packaging with `unzip -t faultsense-ai.zip`.

## Not verified in this environment

- **Real Streamlit launch:** Streamlit is not installed in the build environment (`No module named streamlit`). External package installation was unavailable, so the app was not launched in a browser. Static imports and the entry-point wiring smoke test are not substitutes for a real UI launch.
- **Actual CWRU training/evaluation:** No real CWRU measurements are bundled, downloaded or used in model training for this validation. Synthetic tests validate software mechanics only; they do not establish real bearing-fault classification performance.
- **Deployment:** The project has not been deployed. No hosted URL is claimed.
- **End-to-end real-file verification:** The MATLAB v7 loader and CSV ingestion are covered by small deterministic fixtures, but the actual CWRU download corpus has not been exercised here.

## Environment used for checks

| Package | Version |
|---|---:|
| Python | 3.13.5 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| Plotly | 6.5.2 |
| joblib | 1.5.3 |
| pytest | 9.0.2 |
| Streamlit | Not installed |

`pip check` also reported an environment-level conflict between globally installed MoviePy 2.2.1 (which requires Pillow below 12) and Pillow 12.3.0. MoviePy and Pillow are not FaultSense AI dependencies; this unrelated global conflict was not changed by the project repair.

## Required local verification

1. Create a fresh Python 3.11 virtual environment and install `requirements.txt`.
2. Run `python -m pytest -q`.
3. Launch with `python -m streamlit run app.py` and verify every page interactively.
4. Exercise the synthetic demo workflow, then import a small genuine CWRU subset after checking each record's class, sensor variable and sample rate against the official source tables.
5. Record genuine CWRU model results separately from synthetic demonstration results. Use recording IDs that identify independent original acquisitions; do not give multiple channels/windows from one acquisition separate IDs.

See `README.md`, `data/README.md` and `DEPLOYMENT.md` for installation, data preparation and hosting instructions.
