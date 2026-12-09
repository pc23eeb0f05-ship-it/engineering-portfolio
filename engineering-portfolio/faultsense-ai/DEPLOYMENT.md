# FaultSense AI — Deployment checklist

FaultSense AI is a local Streamlit application. This repository has not been deployed and no public URL is associated with it.

## Before deploying

1. Run the app locally using the README instructions.
2. Run `python -m pytest -q` and confirm the expected regression suite passes.
3. Do not put private raw measurements, personal information, credentials or unapproved CWRU files in the repository.
4. Check that `models/` artifacts and `data/raw/` contents are ignored by `.gitignore`.
5. Confirm the hosting platform's memory, upload-size, temporary-storage and privacy limitations.

## Streamlit Community Cloud outline

1. Create a GitHub repository containing the source project (not raw measurements or local Joblib artifacts).
2. Sign in to Streamlit Community Cloud using an account you control.
3. Create a new app, select the repository and branch, and set `app.py` as the main file.
4. Deploy using `requirements.txt` for dependency installation.
5. Open the app URL provided by the hosting provider and test the complete workflow with the synthetic demonstration dataset first.
6. If real measurements are uploaded, verify the provider's data retention and privacy terms. Community-hosted app files should not be treated as durable storage for datasets or models.

## Persistence considerations

The current application stores model artifacts under the local `models/` directory and accepts user uploads into the current Streamlit session. Hosted environments may use ephemeral filesystems; model artifacts and datasets may disappear when an instance restarts. Persistent storage requires a deliberate external storage design and access controls, which are not implemented in this project.

## No deployment claim

The source environment used to prepare this project did not have Streamlit installed and could not install packages because network access was unavailable. The dashboard was statically validated but not launched in that environment. Install dependencies locally and launch with `python -m streamlit run app.py` before calling a local or hosted deployment verified.
