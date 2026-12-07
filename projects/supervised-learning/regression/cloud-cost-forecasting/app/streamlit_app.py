"""Cloud cost dashboard: forecasts with intervals, and anomaly checks.

Run:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.data.validate import load_clean  # noqa: E402
from src.predict import check_anomalies, forecast  # noqa: E402

st.set_page_config(page_title="Cloud Cost Forecasting", page_icon="☁️", layout="wide")
st.title("☁️ Cloud Cost Forecasting")
st.caption("Synthetic multi-workload cloud spend · forecasts with 90 % prediction intervals · anomaly checks")


@st.cache_data
def data() -> pd.DataFrame:
    return load_clean()


df = data()
dates = sorted(df[config.DATE].unique())
with st.sidebar:
    st.header("Settings")
    as_of = st.select_slider("Forecast as of (end of day)", options=[pd.Timestamp(d).date() for d in dates[60:-31]],
                             value=pd.Timestamp("2024-11-30").date())
    workload = st.selectbox("Workload", ["TOTAL"] + list(config.WORKLOADS))
    horizon = st.radio("Horizon", config.HORIZONS, index=1, format_func=lambda h: f"next {h} day{'s' * (h > 1)}")

history = df[df[config.DATE] <= pd.Timestamp(as_of)]
fc = forecast(history, [horizon])
row = fc[fc["workload"] == workload].iloc[0]
future = df[(df[config.DATE] > pd.Timestamp(as_of)) & (df[config.DATE] <= pd.Timestamp(as_of) + pd.Timedelta(days=horizon))]
actual = (future if workload == "TOTAL" else future[future[config.SERIES] == workload])[config.TARGET].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Forecast, next {horizon} d", f"${row['forecast']:,.0f}")
c2.metric("90 % interval", f"${row['lower']:,.0f} – ${row['upper']:,.0f}")
c3.metric("Actual (known later)", f"${actual:,.0f}", f"{(row['forecast'] / actual - 1) * 100:+.1f}% error")
c4.metric("Method", "ML (LightGBM)" if row["method"] == "ml" else "28-day run-rate")

series = history if workload == "TOTAL" else history[history[config.SERIES] == workload]
daily = series.groupby(config.DATE)[config.TARGET].sum().tail(120).rename("daily cost ($)")
st.subheader("Last 120 days")
st.line_chart(daily)

st.subheader("Forecast by workload")
st.dataframe(fc[["workload", "method", "forecast", "lower", "upper", "ml_forecast", "run_rate"]]
             .style.format({c: "${:,.0f}" for c in ["forecast", "lower", "upper", "ml_forecast", "run_rate"]}),
             hide_index=True, use_container_width=True)

st.subheader(f"Anomaly check for {as_of}")
results = check_anomalies(history[history[config.DATE] > pd.Timestamp(as_of) - pd.Timedelta(days=60)])
flagged = [r for r in results if r["is_anomaly"]]
if not flagged:
    st.success("No cost anomaly detected on this day.")
for r in flagged:
    st.warning(f"**{r['workload']}**: observed ${r['observed_cost']:,.0f} vs expected ${r['expected_cost']:,.0f} "
               f"({r['deviation_pct']:+.1f}%) · triggered by {', '.join(r['triggered_by'])}")
    for d in r["drivers"]:
        st.write("•", d)
