"""Streamlit UBI risk card: score a trip second by second and aggregate it into a driver risk tier.

Run from the project root:  streamlit run app/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_loader import _standardise  # noqa: E402
from src.features import add_engineered_features  # noqa: E402
from src.predict import load_artifact, predict_proba, score_trip  # noqa: E402

st.set_page_config(page_title="UBI Driver Risk", page_icon="🚗", layout="wide")


@st.cache_resource
def get_artifact():
    return load_artifact()


@st.cache_data
def available_trips():
    if not (config.RAW_DIR / config.SOURCE_FILES[0]).exists():
        return None
    from src.data_loader import load_trips
    return load_trips()


artifact = get_artifact()
st.title("🚗 Usage-Based Insurance: Driver Risk Card")
st.caption(f"Model: {artifact['metadata'].get('model_family', 'CatBoost')} · 14 telematics, driver and context signals · "
           "decision support only, does not set premiums")

trips = available_trips()
source = st.radio("Trip source", ["Sample trip from POLIDriving", "Upload a trip CSV"], horizontal=True,
                  index=0 if trips is not None else 1)
trip = None
if source.startswith("Sample"):
    if trips is None:
        st.warning("Dataset not downloaded. Run `python scripts/download_data.py`, or upload a CSV.")
    else:
        tid = st.selectbox("Trip", sorted(trips.trip_id.unique()))
        trip = trips[trips.trip_id == tid]
else:
    up = st.file_uploader("CSV with one row per second and the 14 POLIDriving signals", type="csv")
    if up is not None:
        raw = _standardise(pd.read_csv(up))
        missing = [c for c in config.RAW_FEATURES if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            trip = raw.assign(trip_id="uploaded", driver="uploaded", second=np.arange(len(raw)))

if trip is not None:
    trip = add_engineered_features(trip)
    card = score_trip(trip, artifact, explain=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("UBI risk score", f"{card['risk_score']:.1f} / 100")
    c2.metric("Tier", card["tier"])
    c3.metric("Time at High or Very High", f"{card['share_high'] + card['share_very_high']:.1%}")

    p = predict_proba(trip, artifact)
    timeline = pd.DataFrame(p, columns=config.RISK_LABELS)
    timeline.index = trip["second"].to_numpy() / 60
    timeline.index.name = "minute"
    st.subheader("Risk probability over the trip")
    st.area_chart(timeline.rolling(30, min_periods=1).mean(), color=["#b9d5f5", "#6aa6ea", "#257de0", "#123f73"])

    st.subheader("Main contributors to elevated risk")
    st.write(card.get("top_drivers") or "No feature pushes this trip towards elevated risk.")
    st.caption("SHAP contributions describe model behaviour, not causes of accidents.")
