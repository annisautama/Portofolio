"""Cost anomaly detection, scored walk-forward (models refit monthly, only past data is ever used).

Detectors, from simplest to most specific:
  rule          cost / trailing 28-day mean            (the common FinOps rule of thumb)
  rolling_z     robust z-score of log cost vs. trailing 28 days (median / MAD)
  forecast_z    residual of the 1-day-ahead forecast, scaled by past residuals: "more than expected"
  rate_z        billed cost vs. usage x contracted price: "paying more for the same usage"
  component_z   rolling z-score of each cost component (compute, storage, network): small but specific spikes
  combined      forecast_z OR rate_z OR component_z
Labels are never used to fit any detector. They are used only to choose one threshold per detector on
2023-H2 and to evaluate on 2024.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from src import config
from src.features.build_features import price_schedule

SCORE_START = "2023-07-01"
WALK_START = "2023-01-01"
TUNE_END = "2023-12-31"
EVAL_START = "2024-01-01"
DETECTORS = ["rule", "rolling_z", "forecast_z", "rate_z", "component_z"]
COMPONENTS = ["compute_cost", "storage_cost", "network_cost"]


def _robust_z(x: pd.Series, window: int = 28) -> pd.Series:
    past = x.shift(1).rolling(window, min_periods=14)
    med = past.median()
    mad = (x.shift(1) - med).abs().rolling(window, min_periods=14).median()
    return (x - med) / (1.4826 * mad + 1e-9)


def _usage_design(g: pd.DataFrame) -> pd.DataFrame:
    w = g[config.SERIES].iloc[0]
    prices = price_schedule(g[config.DATE], w)
    p = config.WORKLOADS[w]
    compute_rate = prices["compute_price_idx"].to_numpy()
    if w == "ml-training":   # price_schedule expresses GPU migration per unit of work; bill per instance here
        compute_rate = np.where(g[config.DATE] >= config.GPU_MIGRATION_START, config.GPU_MIGRATION_PRICE, p["price"])
    return pd.DataFrame({
        "compute_at_contract": g["instance_count"].to_numpy() * 24 * compute_rate,
        "storage_at_contract": g["storage_gb"].to_numpy() * prices["storage_price_idx"].to_numpy() / 30.4,
        "egress_at_list": g["network_gb"].to_numpy() * config.EGRESS_PRICE_GB,
        "deployments": g["deployment_count"].to_numpy(),
    }, index=g.index)


def _scaled_residual(resid: pd.Series, dates: pd.Series, score_mask: pd.Series) -> pd.Series:
    """z-score of a residual using the median / MAD of the previous 180 days of the same residual."""
    r = pd.Series(resid.to_numpy(), index=pd.DatetimeIndex(dates))
    past = r.shift(1).rolling(180, min_periods=60)
    med = past.median()
    mad = (r.shift(1) - med).abs().rolling(180, min_periods=60).median()
    z = ((r - med) / (1.4826 * mad + 1e-9)).to_numpy()
    return pd.Series(np.where(score_mask, z, np.nan), index=resid.index)


def walk_forward_scores(df: pd.DataFrame, h1_table: pd.DataFrame) -> pd.DataFrame:
    """Score every workload-day from SCORE_START with all detectors, refitting models monthly."""
    from src.models import train as tr

    df = df.sort_values([config.SERIES, config.DATE]).reset_index(drop=True)
    out = df[[config.DATE, config.SERIES, config.TARGET, "is_anomaly", "anomaly_type", "event_id", "excess_cost"]
             + COMPONENTS + config.USAGE_COLUMNS].copy()

    # --- simple statistical detectors
    g = df.groupby(config.SERIES)[config.TARGET]
    out["rule"] = df[config.TARGET] / g.transform(lambda s: s.shift(1).rolling(28).mean())
    out["rolling_z"] = g.transform(lambda s: _robust_z(np.log(s)))
    comp = []
    for c in COMPONENTS:
        comp.append(df.groupby(config.SERIES)[c].transform(lambda s: _robust_z(np.log(s.clip(lower=0.01)))))
    out["component_z"] = np.nanmax(np.vstack([c.to_numpy() for c in comp]), axis=0)
    out["component_driver"] = np.array(COMPONENTS)[np.nanargmax(np.nan_to_num(np.vstack([c.to_numpy() for c in comp]), nan=-np.inf), axis=0)]

    # --- 1-day-ahead forecast, refit at each month start on rows whose target day is already observed
    h1 = h1_table.dropna(subset=["target"]).copy()
    h1["target_date"] = h1[config.DATE] + pd.Timedelta(days=1)
    cfg = tr.HORIZON_CONFIG[1]
    preds = []
    for m in pd.date_range(WALK_START, df[config.DATE].max(), freq="MS"):
        fit_rows = h1[h1["target_date"] < m]
        rows = h1[(h1["target_date"] >= m) & (h1["target_date"] < m + pd.offsets.MonthBegin(1))]
        model = tr.fit(tr.make_pipeline(tr.final_estimator(1), cfg["target"]), fit_rows, cfg["target"])
        preds.append(pd.DataFrame({config.DATE: rows["target_date"], config.SERIES: rows[config.SERIES],
                                   "forecast": tr.predict_cost(model, rows, cfg["target"])}))
    out = out.merge(pd.concat(preds), on=[config.DATE, config.SERIES], how="left")

    # --- effective-rate model: billed cost explained by usage at contracted prices (robust linear, per workload)
    out["expected_at_usage"] = np.nan
    for w, idx in out.groupby(config.SERIES).groups.items():
        gw = out.loc[idx]
        X = _usage_design(gw)
        for m in pd.date_range(WALK_START, df[config.DATE].max(), freq="MS"):
            fit_mask = (gw[config.DATE] < m).to_numpy()
            pred_mask = ((gw[config.DATE] >= m) & (gw[config.DATE] < m + pd.offsets.MonthBegin(1))).to_numpy()
            reg = HuberRegressor(fit_intercept=True, max_iter=500).fit(X[fit_mask], gw[config.TARGET][fit_mask])
            out.loc[gw.index[pred_mask], "expected_at_usage"] = reg.predict(X[pred_mask])

    for name, col in [("forecast_z", "forecast"), ("rate_z", "expected_at_usage")]:
        out[name] = np.nan
        for w, gw in out.groupby(config.SERIES):
            resid = np.log(gw[config.TARGET] / gw[col])
            mask = gw[config.DATE] >= pd.Timestamp(SCORE_START)
            out.loc[gw.index, name] = _scaled_residual(resid, gw[config.DATE], mask)
    return out[out[config.DATE] >= pd.Timestamp(SCORE_START)].reset_index(drop=True)


def alerts(scores: pd.DataFrame, thresholds: dict, combined: dict | None = None) -> pd.DataFrame:
    a = pd.DataFrame(index=scores.index)
    for d in DETECTORS:
        a[d] = scores[d] > thresholds[d]
    c = combined or {k: thresholds[k] for k in ["forecast_z", "rate_z", "component_z"]}
    a["combined"] = (scores["forecast_z"] > c["forecast_z"]) | (scores["rate_z"] > c["rate_z"]) | (scores["component_z"] > c["component_z"])
    return a


def evaluate_alerts(scores: pd.DataFrame, flags: pd.Series, events: pd.DataFrame, start: str, end: str) -> dict:
    """Event-level recall and delay, day-level precision, false alerts per month and dollars caught."""
    period = (scores[config.DATE] >= start) & (scores[config.DATE] <= end)
    s, f = scores[period], flags[period]
    ev = events[(events["start"] >= start) & (events["start"] <= end)]
    detected, delays, avoided = 0, [], 0.0
    for _, e in ev.iterrows():
        m = (s["event_id"] == e["event_id"])
        hit = s[m & f]
        if len(hit):
            detected += 1
            first = hit[config.DATE].min()
            delays.append((first - e["start"]).days)
            # assume the incident is fixed the day after the first alert
            avoided += s[m & (s[config.DATE] > first)]["excess_cost"].sum()
    months = (pd.Timestamp(end) - pd.Timestamp(start)).days / 30.44
    false_alerts = int((f & ~s["is_anomaly"]).sum())
    return {"events": int(len(ev)), "events_detected": detected,
            "event_recall": detected / max(len(ev), 1) * 100,
            "precision": float((f & s["is_anomaly"]).sum() / max(f.sum(), 1) * 100),
            "false_alerts_per_month": false_alerts / months,
            "median_delay_days": float(np.median(delays)) if delays else np.nan,
            "excess_cost": float(ev["excess_cost"].sum()), "excess_cost_avoidable": float(avoided),
            "share_of_excess_avoidable": float(avoided / max(ev["excess_cost"].sum(), 1) * 100)}


def choose_thresholds(scores: pd.DataFrame, events: pd.DataFrame, max_false_per_month: float = 2.0) -> pd.DataFrame:
    """Per detector: the threshold with the best event recall on 2023-H2 within a false-alert budget."""
    grids = {"rule": np.round(np.arange(1.10, 2.01, 0.05), 2)}
    for d in DETECTORS[1:]:
        grids[d] = np.round(np.arange(2.0, 10.01, 0.25), 2)
    rows = []
    for d, grid in grids.items():
        for k in grid:
            r = evaluate_alerts(scores, scores[d] > k, events, SCORE_START, TUNE_END)
            rows.append({"detector": d, "threshold": k, **r})
    grid = pd.DataFrame(rows)
    ok = grid[grid["false_alerts_per_month"] <= max_false_per_month]
    # best recall, then most dollars avoidable, then the fewest false alerts (highest threshold)
    best = (ok.sort_values(["event_recall", "share_of_excess_avoidable", "false_alerts_per_month"],
                           ascending=[False, False, True]).groupby("detector").head(1))
    return grid, best.set_index("detector")["threshold"].to_dict()


def choose_combined(scores: pd.DataFrame, events: pd.DataFrame, max_false_per_month: float = 4.0) -> tuple[pd.DataFrame, dict]:
    """Joint thresholds for the combined detector on 2023-H2, within one false-alert budget for all eight workloads."""
    grid = np.arange(3.0, 10.01, 0.5)
    rows = []
    for kf in grid:
        for kr in grid:
            for kc in grid:
                flags = (scores["forecast_z"] > kf) | (scores["rate_z"] > kr) | (scores["component_z"] > kc)
                r = evaluate_alerts(scores, flags, events, SCORE_START, TUNE_END)
                rows.append({"forecast_z": kf, "rate_z": kr, "component_z": kc, **r})
    res = pd.DataFrame(rows)
    ok = res[res["false_alerts_per_month"] <= max_false_per_month]
    best = ok.sort_values(["event_recall", "share_of_excess_avoidable", "false_alerts_per_month"],
                          ascending=[False, False, True]).iloc[0]
    return res, {k: float(best[k]) for k in ["forecast_z", "rate_z", "component_z"]}


def explain(scores_row: pd.Series, history: pd.DataFrame, top_n: int = 3) -> list[str]:
    """Plain-language drivers: which usage metrics and cost components moved most vs. the previous 28 days."""
    ref = history.tail(28)
    drivers = []
    labels = {"instance_count": "Instance count", "network_gb": "Network egress", "storage_gb": "Storage",
              "cpu_utilization": "CPU utilization", "compute_cost": "Compute cost", "storage_cost": "Storage cost",
              "network_cost": "Network cost"}
    for c, lab in labels.items():
        base = ref[c].median()
        if base and np.isfinite(scores_row[c]):
            change = (scores_row[c] / base - 1) * 100
            drivers.append((abs(change), f"{lab} {'+' if change >= 0 else ''}{change:.0f}% vs. 28-day median"))
    if np.isfinite(scores_row.get("rate_z", np.nan)) and scores_row["rate_z"] > 4:
        drivers.append((1e6, "Billed above contracted rate for the same usage (check pricing / commitments)"))
    return [d for _, d in sorted(drivers, reverse=True)[:top_n]]


# --------------------------------------------------------------------------- production detector
def fit_detector(df: pd.DataFrame, scores: pd.DataFrame, thresholds: dict, combined: dict) -> dict:
    """Everything needed to score a new day: effective-rate models and residual scales per workload."""
    det = {"thresholds": thresholds, "combined": combined, "workloads": {}}
    for w, g in df.groupby(config.SERIES):
        g = g.sort_values(config.DATE)
        reg = HuberRegressor(max_iter=500).fit(_usage_design(g), g[config.TARGET])
        sw = scores[scores[config.SERIES] == w].tail(180)
        stats = {}
        for name, col in [("forecast", "forecast"), ("rate", "expected_at_usage")]:
            r = np.log(sw[config.TARGET] / sw[col]).dropna()
            med = float(r.median())
            stats[name] = (med, float(1.4826 * (r - med).abs().median()))
        det["workloads"][w] = {"rate_model": reg, "resid": stats}
    return det


def score_day(history: pd.DataFrame, forecast_for_day: float, detector: dict) -> dict:
    """Score the LAST day of one workload's history (at least 29 days, oldest first)."""
    history = history.sort_values(config.DATE).reset_index(drop=True)
    w = history[config.SERIES].iloc[-1]
    wd = detector["workloads"][w]
    day = history.iloc[-1]
    comp = []
    for c in COMPONENTS:
        comp.append(float(_robust_z(np.log(history[c].clip(lower=0.01))).iloc[-1]))
    expected = float(wd["rate_model"].predict(_usage_design(history.tail(1)))[0])
    z = {}
    for name, pred in [("forecast", forecast_for_day), ("rate", expected)]:
        med, scale = wd["resid"][name]
        z[name] = (np.log(day[config.TARGET] / pred) - med) / (scale + 1e-9)
    scores = {"forecast_z": float(z["forecast"]), "rate_z": float(z["rate"]), "component_z": float(np.nanmax(comp))}
    c = detector["combined"]
    triggered = [k for k in c if scores[k] > c[k]]
    row = day.copy()
    row["rate_z"] = scores["rate_z"]
    return {"workload": w, "date": str(pd.Timestamp(day[config.DATE]).date()),
            "observed_cost": float(day[config.TARGET]), "expected_cost": float(forecast_for_day),
            "deviation_pct": float((day[config.TARGET] / forecast_for_day - 1) * 100),
            "is_anomaly": bool(triggered), "triggered_by": triggered, "scores": scores,
            "drivers": explain(row, history.iloc[:-1]) if triggered else []}
