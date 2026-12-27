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

st.set_page_config(page_title="UBI Driver Risk & Telematics Tariff", page_icon="🚗", layout="wide")


@st.cache_resource
def get_artifact():
    return load_artifact()


@st.cache_data
def available_trips():
    if not (config.RAW_DIR / config.SOURCE_FILES[0]).exists():
        return None
    from src.data_loader import load_trips
    return load_trips()


tab1, tab2 = st.tabs(["Trip risk card (Part 1)", "Telematics tariff (Part 2)"])

with tab1:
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

with tab2:
    from src.claims import settings as CS, tariff as T

    st.title("📈 Telematics Tariff Card (claims-based, Indonesia)")
    st.caption("Poisson GLM fitted on 100,000 policies (So, Boucher & Valdez 2021). Relative risk only: the source "
               "portfolio is synthetic and Canadian. Prices stay inside the OJK band you enter.")
    if not CS.TARIFF_CARD_PATH.exists():
        st.warning("Tariff card not found. Run `python -m src.claims.train` first.")
        st.stop()
    card = T.load_card()
    K = CS.MILES_TO_KM

    c1, c2, c3 = st.columns(3)
    price = c1.number_input("Vehicle price / sum insured (Rp)", 50_000_000, 5_000_000_000, 200_000_000, 10_000_000)
    lo = c2.number_input("OJK lower bound (%)", 0.5, 10.0, 3.82, 0.01) / 100
    hi = c3.number_input("OJK upper bound (%)", 0.5, 10.0, 4.20, 0.01) / 100
    st.caption("Default band = one published example under SEOJK 6/SEOJK.05/2017. Use the band for the vehicle's "
               "category and wilayah.")

    left, right = st.columns(2)
    with left:
        st.subheader("Policy")
        age = st.slider("Driver age", 18, 85, 35)
        sex = st.selectbox("Gender", ["Female", "Male"])
        marital = st.selectbox("Marital status", ["Married", "Single"])
        use = st.selectbox("Car use", ["Private", "Commute", "Commercial", "Farmer"])
        region = st.selectbox("Area", ["Urban", "Rural"])
        car_age = st.slider("Car age (years)", 0, 20, 4)
        ync = st.slider("Years without claims", 0, 50, 10)
        declared_km = st.number_input("Declared km per year", 1_000, 80_000, 13_000, 1_000)
        credit = st.slider("Credit score (not used by most Indonesian insurers: keep the median)", 450, 900, 825)
    with right:
        st.subheader("Telematics (one year)")
        km = st.number_input("Measured km driven", 100, 80_000, 13_000, 500)
        days = st.slider("Share of days the car is used", 0.05, 1.0, 0.7)
        am = st.slider("Share of km in morning rush (07-09)", 0.0, 0.6, 0.08)
        pm = st.slider("Share of km in evening rush (16-18)", 0.0, 0.6, 0.13)
        wkend = st.slider("Share of km at the weekend", 0.0, 1.0, 0.25)
        brake = st.slider("Harsh brakes (≥ 13 km/h per second) per 1,000 km", 0.0, 60.0, 4.0, 0.5)
        accel = st.slider("Harsh accelerations (≥ 13 km/h per second) per 1,000 km", 0.0, 40.0, 1.0, 0.5)

    policy = dict(insured_sex=sex, marital=marital, car_use=use, region=region, insured_age=age, car_age=car_age,
                  credit_score=credit, annual_miles_drive=declared_km / K, years_noclaims=ync,
                  total_miles_driven=km / K, annual_pct_driven=days, pct_drive_rush_am=am, pct_drive_rush_pm=pm,
                  pct_drive_wkend=wkend, brake_08miles=brake * K, accel_08miles=accel * K)
    r = T.rate(card, policy)
    pct = T.percentile(card, r)
    rate = lo + (hi - lo) * pct
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected claims per year", f"{r:.3f}", f"{r / card['portfolio_mean_rate'] - 1:+.0%} vs portfolio",
              delta_color="inverse")
    m2.metric("Risk percentile", f"{pct:.0%}", help="0 % = safest policy in the portfolio")
    m3.metric("Rate inside the OJK band", f"{rate:.2%}")
    m4.metric("Annual premium", f"Rp {rate * price:,.0f}", f"Rp {(rate - (lo + hi) / 2) * price:+,.0f} vs mid-band",
              delta_color="inverse")

    contrib = T.contributions(card, policy)
    better = {**policy, "brake_08miles": policy["brake_08miles"] / 2, "accel_08miles": policy["accel_08miles"] / 2}
    rb = T.rate(card, better)
    st.subheader("Coaching what-if")
    st.write(f"If this driver **halved harsh braking and acceleration**, expected claims would fall by "
             f"**{1 - rb / r:.0%}** and the policy would move from the {pct:.0%} to the "
             f"{T.percentile(card, rb):.0%} percentile. This is the model's association, not a measured effect.")
    terms = {k: v for k, v in contrib.items() if k != "base"}
    st.subheader("Rating factors (log scale; positive = raises expected claims)")
    st.bar_chart(pd.Series(terms).sort_values(), horizontal=True, color="#257de0")
