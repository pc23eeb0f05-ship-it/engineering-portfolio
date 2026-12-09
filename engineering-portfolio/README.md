# Engineering Portfolio

A compact portfolio of software, applied machine-learning, analytics and embedded-systems work.

The projects are organised so that a reviewer can inspect the source, understand what was implemented, and see where demo data or prototype limitations apply.

## Featured projects

### 1. FaultSense AI — Vibration-Based Fault Detection
**Python · Streamlit · NumPy · SciPy · scikit-learn · signal processing**

A machine-learning workflow for analysing vibration recordings, extracting time/frequency-domain features, training classifiers and evaluating them with recording-group-aware splits to reduce data leakage. Includes data import, signal analysis, feature engineering, model training/evaluation and inference pages.

- Source: [`faultsense-ai/`](faultsense-ai/)
- Validation: `python -m pytest -q` — **50 tests passed** in the preparation environment.
- Scope note: the automated regression tests passed; a live Streamlit launch and hosted deployment were not verified as part of this bundle. Real CWRU measurements must be imported and labelled by the user before making dataset-performance claims.

### 2. MarketPulse — E-Commerce Analytics Dashboard
**HTML · CSS · JavaScript · Chart.js**

An interactive dashboard for e-commerce KPIs, channel and campaign analysis, customer segmentation and reporting.

- [Open the dashboard](marketpulse/index.html)
- [Read project notes](marketpulse/README.md)
- Data note: the included application uses deterministic simulated data, not live business records.

### 3. FurniFind — Furniture Discovery & Comparison
**HTML · CSS · JavaScript · browser storage**

A front-end prototype for exploring a sample furniture catalogue with search, filtering, sorting, comparison and wishlist interactions.

- [Open the prototype](furnifind/index.html)
- [Read project notes](furnifind/README.md)
- Scope note: this portfolio copy contains a sample in-page catalogue and simulated data-service function; it does not include the separate Flask/SQL scraping backend.

### 4. GPS-Based Location Tracker — MPMC Course Project
**Arduino Uno · NEO-6M GPS · SIM800L GSM · UART**

A hardware project that reads location data from a GPS module and transmits coordinates through a GSM module.

- [Open the detailed visual case study](gps-tracker/index.html)
- [Read project notes](gps-tracker/README.md)
- Scope note: the case study is included, but verified firmware and circuit source files were not available for this bundle.

## Running the projects

- FaultSense AI: see [`faultsense-ai/README.md`](faultsense-ai/README.md). Install dependencies from `requirements.txt`, then run `python -m streamlit run app.py`.
- MarketPulse: open `marketpulse/index.html` in a modern browser. Internet access is needed for its CDN-loaded libraries.
- FurniFind: open `furnifind/index.html` in a modern browser. Internet access is needed for its CDN-loaded libraries.
- GPS tracker: open `gps-tracker/index.html` for the illustrated case study; see its README for concise project notes.

## Portfolio principles

- Demo and simulated data are labelled clearly.
- No performance metrics are claimed unless they were produced by a recorded test.
- Raw datasets, model artifacts, secrets, virtual environments and personal information are not included.
