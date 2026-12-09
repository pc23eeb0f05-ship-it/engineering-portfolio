import streamlit as st


def render() -> None:
    st.title("About & Methodology")
    st.markdown("""
### Project scope
FaultSense AI is a portfolio research application for classifying four bearing conditions from vibration signals: **Healthy**, **Inner Race Fault**, **Outer Race Fault**, and **Ball Fault**. It does not claim to diagnose every possible machine fault.

### Dataset and provenance
The primary research reference is the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file). The official data page describes MATLAB files containing drive-end (DE), fan-end (FE), and base (BA) accelerometer signals plus motor rotational speed (RPM). It specifies 12,000 samples/second and 48,000 samples/second for drive-end experiments; fan-end data is sampled at 12,000 samples/second. Select the rate matching the exact record and sensor. The application preserves the MATLAB variable actually selected and warns when a requested sensor is unavailable.

Every recording retains a provenance label: CWRU is not automatically asserted from a filename; user uploads and synthetic demo records are separately identified. Numeric CWRU IDs are not interpreted as fault labels. Assign each label using the official dataset tables and keep a note of the source table/record ID when preparing results.

### Signal processing
The loader rejects empty, non-numeric and non-finite vibration arrays. Optional preprocessing removes the mean (constant detrending) and may apply per-recording z-score normalization. Segmentation creates fixed-length windows with a configurable overlap. FFT uses a Hann window and coherent-gain-corrected one-sided amplitude scaling. Welch's method estimates power spectral density (PSD); PSD is a density per Hz and should not be confused with raw FFT amplitude.

### Feature engineering
- **Mean:** average signed amplitude.
- **Standard deviation / variance:** spread of the sample amplitudes (population variance, `ddof=0`).
- **RMS:** root mean square amplitude, representing overall vibration magnitude.
- **Peak / peak-to-peak:** largest absolute sample / maximum minus minimum.
- **Skewness:** distribution asymmetry.
- **Pearson kurtosis:** normal-distribution reference value is 3; impulsive signals can have higher values.
- **Crest factor:** peak divided by RMS.
- **Shape factor:** RMS divided by mean absolute amplitude.
- **Impulse factor:** peak divided by mean absolute amplitude.
- **Dominant frequency:** non-DC frequency bin with the greatest window-normalized spectral power.
- **Spectral centroid / bandwidth:** power-weighted frequency centre and spread.
- **Spectral energy:** sum of one-sided Hann-normalized power bins; it approximates window-weighted mean-square amplitude, with input-amplitude-squared units, not joules.
- **Frequency RMS:** square root of the power-weighted mean squared frequency.
- **Band energy:** power summed in five fixed bands defined as fractions of Nyquist frequency. Band totals are bin sums, not energy per Hz.

### Models
The supported classifiers are Logistic Regression, Random Forest, Support Vector Machine and Gradient Boosting. Median imputation and (where appropriate) standardization are inside each scikit-learn pipeline. For cross-validation, imputation/scaling parameters are fitted independently within each training fold.

### Evaluation and leakage prevention
Windows from one original recording are correlated. A random window-level split can put highly related windows in both training and test sets. FaultSense AI therefore keeps `recording_id` groups intact in a class-stratified holdout and uses `StratifiedGroupKFold` when each class has enough independent recordings. It refuses to silently fall back to a random window split. The app displays train/test recording IDs and per-class recording/window counts.

Recording-level separation is necessary but not sufficient to prove deployment generalization. It does not automatically test unseen machines, loads, sensor locations, mounting arrangements or environments. A dedicated cross-load or cross-machine experiment requires correctly labelled metadata and a deliberately designed split.

### Inference and limitations
The model artifact stores feature order, feature-schema version, preprocessing settings, training sample-rate metadata, provenance, group split and evaluation information. Inference applies the stored configuration. A sampling-rate or feature-range warning is a caution only; the simple reference-range check is not a validated out-of-distribution detector. Model probabilities are estimates, not guaranteed or necessarily calibrated physical confidence.

Synthetic signals are only used to demonstrate the software pipeline and run deterministic tests. Synthetic evaluation scores must not be represented as CWRU or industrial performance. This application is not a certified industrial monitoring, maintenance or safety product.

### Dataset terms
The official CWRU data page documents the records and file structure but does not show an explicit dataset licence on that page. Verify permission and attribution requirements with the dataset provider before redistributing source files or using them commercially.
""")
