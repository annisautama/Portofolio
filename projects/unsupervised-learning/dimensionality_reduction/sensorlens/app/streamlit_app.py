"""SensorLens: drift monitor and results explorer for the gas sensor array.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_loader import parse_batch_file  # noqa: E402

st.set_page_config(page_title="SensorLens", layout="wide")


@st.cache_resource
def load_artifacts():
    dep = joblib.load(config.MODELS_DIR / "sensorlens_deployment.joblib")
    metrics = json.loads((config.REPORTS_DIR / "final_metrics.json").read_text())
    tables = {n: pd.read_csv(config.TABLES_DIR / f"{n}.csv", index_col=0)
              for n in ("final_scorecard", "drift_remedies", "label_budget", "deployment_monitor_by_batch")}
    return dep, metrics, tables


dep, metrics, T = load_artifacts()
mon = metrics["drift_monitor"]
st.title("SensorLens")
st.caption("Representation learning and drift monitoring for a 16-sensor, 128-feature electronic nose "
           "(UCI Gas Sensor Array Drift dataset, 13,910 measurements over 36 months).")

c = st.columns(4)
proto = metrics["evaluation_protocols_macro_f1"]
c[0].metric("Macro F1 on calibration day", f"{proto['Reference hold-out (batches 1-2)']:.2f}")
c[1].metric("Macro F1 months later, no recalibration", f"{proto['Deployment, mean of batches 3-10']:.2f}")
c[2].metric("With 10 new labels per gas", f"{metrics['label_budget']['10']['macro F1']:.2f}")
c[3].metric("Drift alarm threshold (reconstruction ratio)", f"{mon['alarm_threshold']:g}")

tab_mon, tab_cmp, tab_fig = st.tabs(["Drift monitor", "Representation scorecard", "Figures"])

with tab_mon:
    st.subheader("Score a batch of unlabelled measurements")
    st.write("Upload a file in the UCI `batchN.dat` format (gas labels in the file are used only to report accuracy).")
    up = st.file_uploader("batch file", type=["dat", "txt"])
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as fh:
            fh.write(up.getvalue())
        df = parse_batch_file(Path(fh.name), batch=0)
        X = df[config.FEATURE_NAMES].to_numpy()
        s = dep["monitor"].score(X)
        pred = pd.Series(dep["classifier"].predict(X))
        cols = st.columns(3)
        cols[0].metric("Measurements", s["n"])
        cols[1].metric("Reconstruction ratio", f"{s['reconstruction_ratio']:.2f}")
        cols[2].metric("Status", "RECALIBRATE" if s["alarm"] else "OK")
        if s["alarm"]:
            st.warning("Drift alarm: run a short calibration with reference gases (about 10 samples per gas) "
                       "and refit the classifier on the reference data plus the new samples.")
        truth = df["gas_id"].map(config.GASES)
        st.write("Predicted gas mix:", pred.value_counts().rename("measurements"))
        st.write(f"Accuracy against the labels in the file: {(pred.to_numpy() == truth.to_numpy()).mean():.2f}")
    st.subheader("Monitor on the 10 historical batches")
    st.dataframe(T["deployment_monitor_by_batch"].style.format(precision=3), width="stretch")

with tab_cmp:
    st.dataframe(T["final_scorecard"].T.style.format(precision=3), width="stretch")
    st.subheader("What restores accuracy after drift")
    st.dataframe(T["drift_remedies"].style.format(precision=3), width="stretch")
    st.dataframe(T["label_budget"].style.format(precision=3), width="stretch")

with tab_fig:
    figs = sorted(config.FIGURES_DIR.glob("*.png"))
    pick = st.selectbox("figure", [f.name for f in figs])
    st.image(str(config.FIGURES_DIR / pick))
