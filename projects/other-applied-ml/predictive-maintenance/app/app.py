"""Streamlit decision-support app for machine failure risk.

Run from the project root:  streamlit run app/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.predict import load_artifact, predict_failure  # noqa: E402

st.set_page_config(page_title="Predictive Maintenance", page_icon="🏭", layout="centered")


@st.cache_resource
def get_artifact():
    return load_artifact()


artifact = get_artifact()
meta = artifact["metadata"]

st.title("🏭 Machine Failure Risk")
st.caption(
    f"Model: calibrated {meta['model_family']} · alert threshold {artifact['threshold']:.2f} "
    f"(cost-optimal) · trained {meta['trained_at'][:10]}"
)

with st.form("machine"):
    c1, c2 = st.columns(2)
    product_type = c1.selectbox("Product type", ["L", "M", "H"], index=1)
    air = c1.number_input("Air temperature [K]", 290.0, 310.0, 300.0, 0.1)
    process = c1.number_input("Process temperature [K]", 300.0, 320.0, 310.0, 0.1)
    rpm = c2.number_input("Rotational speed [rpm]", 1000, 3000, 1500, 10)
    torque = c2.number_input("Torque [Nm]", 0.0, 90.0, 40.0, 0.5)
    wear = c2.number_input("Tool wear [min]", 0, 260, 100, 1)
    submitted = st.form_submit_button("🔮 Assess failure risk", use_container_width=True)

if submitted:
    record = {
        "Type": product_type, "Air temperature [K]": air, "Process temperature [K]": process,
        "Rotational speed [rpm]": rpm, "Torque [Nm]": torque, "Tool wear [min]": wear,
    }
    row = predict_failure(record, artifact).iloc[0]
    prob, level = row["failure_probability"], row["risk_level"]
    icon = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}[level]
    action = {
        "LOW": "Continue monitoring.",
        "MEDIUM": "Schedule an inspection within the shift.",
        "HIGH": "Prioritise maintenance at the next safe window.",
    }[level]
    if row["alert"] and level == "LOW":
        action = "Above the cost-optimal alert threshold: schedule an inspection."

    st.subheader(f"{icon} {level} risk")
    st.metric("Calibrated failure probability", f"{prob:.1%}")
    st.progress(min(float(prob), 1.0))
    st.info(f"**Recommended action:** {action}")

    with st.expander("Engineered physics features"):
        power = torque * rpm * 2 * 3.141592653589793 / 60
        limit = {"L": 11_000, "M": 12_000, "H": 13_000}[product_type]
        st.write(
            {
                "Temperature gap ΔT [K]": round(process - air, 2),
                "Mechanical power [W]": round(power),
                "Overstrain ratio (wear × torque / limit)": round(wear * torque / limit, 3),
            }
        )
        st.caption("Safe power band ≈ 3.5–9 kW · overstrain ratio > 1 exceeds the type-specific limit.")

st.divider()
st.caption(
    "Decision-support proof of concept trained on the public AI4I 2020 dataset. "
    f"Cost assumptions: missed failure ${config.COST_FALSE_NEGATIVE:,}, false alarm ${config.COST_FALSE_POSITIVE:,}."
)
