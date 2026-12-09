from __future__ import annotations

import streamlit as st

from pages import (
    dataset_explorer,
    fault_detection,
    feature_engineering,
    methodology,
    model_evaluation,
    model_training,
    overview,
    signal_analysis,
)

st.set_page_config(
    page_title="FaultSense AI | Condition Monitoring",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1540px; padding-top: 1.35rem; padding-bottom: 2.4rem;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(100,116,139,.22);}
      [data-testid="stMetric"] {background: rgba(148,163,184,.08); border: 1px solid rgba(100,116,139,.22); padding: .85rem 1rem; border-radius: .7rem;}
      [data-testid="stMetricLabel"] {font-size: .82rem;}
      div[data-testid="stAlert"] {border-radius: .65rem;}
      .stButton > button, .stDownloadButton > button {border-radius: .55rem; font-weight: 600;}
      h1, h2, h3 {letter-spacing: -.025em;}
      code {border-radius: .3rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in {
    "recordings": [],
    "feature_table": None,
    "feature_settings": None,
    "trained_models": {},
    "model_results": [],
    "active_model_id": None,
    "last_prediction_report": None,
    "latest_import_errors": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.title("⚙️ FaultSense AI")
    st.caption("Intelligent Condition Monitoring")
    st.divider()
    st.caption("ENGINEERING WORKSPACE")
    st.caption("Portfolio research demonstrator · Not safety-certified")
    st.divider()
    st.caption("Workflow: import → analyse → engineer features → train → evaluate → predict")

navigation = st.navigation(
    [
        st.Page(overview.render, title="Overview", icon=":material/dashboard:", default=True),
        st.Page(dataset_explorer.render, title="Dataset Explorer", icon=":material/folder_open:"),
        st.Page(signal_analysis.render, title="Signal Analysis", icon=":material/monitor_heart:"),
        st.Page(feature_engineering.render, title="Feature Engineering", icon=":material/tune:"),
        st.Page(model_training.render, title="Model Training", icon=":material/model_training:"),
        st.Page(model_evaluation.render, title="Model Evaluation", icon=":material/analytics:"),
        st.Page(fault_detection.render, title="Fault Detection", icon=":material/troubleshoot:"),
        st.Page(methodology.render, title="About & Methodology", icon=":material/menu_book:"),
    ],
    position="sidebar",
)
navigation.run()
