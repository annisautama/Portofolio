"""Telematics tariff card for an Indonesian motor insurer.

Quote one policy with the champion GLM tariff, place it inside the OJK band, and explain the price
factor by factor.
Run from the project root:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import settings as cfg  # noqa: E402
from src import tariff as trf

st.set_page_config(page_title="Telematics Tariff Card", page_icon="🚗", layout="wide")
st.title("🚗 Telematics Tariff Card · Indonesian Motor Insurance")
st.caption(
    "For pricing actuaries and underwriters. Champion Poisson GLM (no gender, no credit score) "
    "fitted on 100,000 policies (So, Boucher & Valdez 2021). The source portfolio is synthetic "
    "and Canadian: use the relative risk, and refit on local claims before real pricing."
)
if not cfg.TARIFF_CARD_PATH.exists():
    st.warning("Tariff card not found. Run `python -m src.train` first.")
    st.stop()
card = trf.load_card()
K = cfg.MILES_TO_KM
ref = card.get("reference_policy", {})

c1, c2, c3 = st.columns(3)
price = c1.number_input(
    "Vehicle price / sum insured (Rp)", 50_000_000, 5_000_000_000, 200_000_000, 10_000_000
)
lo = c2.number_input("OJK lower bound (%)", 0.5, 10.0, 3.82, 0.01) / 100
hi = c3.number_input("OJK upper bound (%)", 0.5, 10.0, 4.20, 0.01) / 100
st.caption(
    "Default band = one published example under SEOJK 6/SEOJK.05/2017. "
    "Use the band for the vehicle's category and wilayah."
)

left, right = st.columns(2)
with left:
    st.subheader("Policy")
    age = st.slider("Driver age", 18, 85, 35)
    marital = st.selectbox("Marital status", ["Married", "Single"])
    use = st.selectbox("Car use", ["Private", "Commute", "Commercial", "Farmer"])
    region = st.selectbox("Area", ["Urban", "Rural"])
    car_age = st.slider("Car age (years)", 0, 20, 4)
    ync = st.slider("Years without claims", 0, 50, 10)
    declared_km = st.number_input("Declared km per year", 1_000, 80_000, 12_000, 1_000)

with right:
    st.subheader("Telematics (one year)")
    drivers = (
        pd.read_csv(cfg.DRIVER_VARIABLES_PATH, index_col=0)
        if cfg.DRIVER_VARIABLES_PATH.exists()
        else None
    )
    options = ["Enter manually"] + (
        [f"Measured: POLIDriving driver '{d}'" for d in drivers.index]
        if drivers is not None
        else []
    )
    source = st.selectbox("Source of the driving behaviour", options)
    measured = None if source == "Enter manually" else drivers.loc[source.split("'")[1]]
    d_brake = float(measured.brakes_per_1000km) if measured is not None else 4.0
    d_accel = float(measured.accels_per_1000km) if measured is not None else 1.0
    d_am = float(measured.pct_drive_rush_am) if measured is not None else 0.08
    d_pm = float(measured.pct_drive_rush_pm) if measured is not None else 0.13
    d_wk = float(measured.pct_drive_wkend) if measured is not None else 0.25
    key = source  # reset the widgets when the source changes
    km = st.number_input("Measured km driven per year", 100, 80_000, 12_000, 500)
    days = st.slider("Share of days the car is used", 0.05, 1.0, 0.7)
    am = st.slider("Share of km in morning rush (07-09)", 0.0, 1.0, d_am, key=f"am{key}")
    pm = st.slider("Share of km in evening rush (16-18)", 0.0, 1.0, d_pm, key=f"pm{key}")
    wkend = st.slider("Share of km at the weekend", 0.0, 1.0, d_wk, key=f"wk{key}")
    brake = st.slider(
        "Harsh brakes (≥ 13 km/h in one second) per 1,000 km",
        0.0,
        60.0,
        d_brake,
        0.5,
        key=f"b{key}",
    )
    accel = st.slider(
        "Harsh accelerations (≥ 13 km/h in one second) per 1,000 km",
        0.0,
        40.0,
        d_accel,
        0.5,
        key=f"a{key}",
    )
    if measured is not None:
        cred = measured.km_for_credibility_25pct
        cred_txt = (
            f"About {cred:,.0f} km are needed before this rate is known within ±25 %."
            if np.isfinite(cred)
            else "No harsh brake was recorded yet, so the rate cannot be scored on its own."
        )
        st.info(
            f"Measured from {measured.trips:.0f} trip(s), {measured.km:,.0f} km of raw 1 Hz data. "
            f"Harsh brakes per 1,000 km: {measured.brakes_per_1000km:.1f} "
            f"(95 % CI {measured.brakes_per_1000km_ci_low:.1f}-"
            f"{measured.brakes_per_1000km_ci_high:.1f}). {cred_txt} Quito traffic and this device "
            "record far more events than the Canadian portfolio: recalibrate thresholds or "
            "relativities on local data."
        )

policy = dict(
    marital=marital,
    car_use=use,
    region=region,
    insured_age=age,
    car_age=car_age,
    annual_miles_drive=declared_km / K,
    years_noclaims=ync,
    total_miles_driven=km / K,
    annual_pct_driven=days,
    pct_drive_rush_am=am,
    pct_drive_rush_pm=pm,
    pct_drive_wkend=wkend,
    brake_08miles=brake * K,
    accel_08miles=accel * K,
)
r = trf.rate(card, policy)
pct = trf.percentile(card, r)
rate = lo + (hi - lo) * pct
st.divider()
m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Expected claims per year",
    f"{r:.3f}",
    f"{r / card['portfolio_mean_rate'] - 1:+.0%} vs portfolio",
    delta_color="inverse",
)
m2.metric("Risk percentile", f"{pct:.0%}", help="0 % = safest policy in the portfolio")
m3.metric("Rate inside the OJK band", f"{rate:.2%}")
m4.metric(
    "Annual premium",
    f"Rp {rate * price:,.0f}",
    f"Rp {(rate - (lo + hi) / 2) * price:+,.0f} vs mid-band",
    delta_color="inverse",
)

better = {
    **policy,
    "brake_08miles": policy["brake_08miles"] / 2,
    "accel_08miles": policy["accel_08miles"] / 2,
}
rb = trf.rate(card, better)
st.subheader("Coaching what-if")
st.write(
    f"If this driver **halved harsh braking and acceleration**, expected claims would fall by "
    f"**{1 - rb / r:.0%}** and the policy would move from the {pct:.0%} to the "
    f"{trf.percentile(card, rb):.0%} percentile. "
    "This is the model's association, not a measured effect."
)

names = {
    "marital": "marital status",
    "car_use": "car use",
    "region": "area",
    "age_band": "age band",
    "car_age": "car age",
    "log_annual_miles_drive": "declared km",
    "years_noclaims": "years without claims",
    "log_total_miles_driven": "measured km",
    "annual_pct_driven": "share of days driven",
    "pct_drive_rush_am": "morning rush",
    "pct_drive_rush_pm": "evening rush",
    "pct_drive_wkend": "weekend",
    "log_brake_08miles": "harsh braking",
    "log_accel_08miles": "harsh acceleration",
}
rel = pd.Series(
    {names.get(k, k): v for k, v in trf.relative_contributions(card, policy).items()}
).sort_values()
st.subheader("Why this price: each factor vs the portfolio's typical policy")
st.caption("1.00 = same as the typical policy; 1.30 = raises expected claims by 30 %.")
st.bar_chart((rel - 1).rename("relativity - 1"), horizontal=True, color="#257de0")
st.dataframe(rel.rename("multiplier").to_frame().style.format("{:.2f}"), use_container_width=True)
