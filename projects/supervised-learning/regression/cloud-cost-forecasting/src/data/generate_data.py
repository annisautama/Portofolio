"""Generate a synthetic but realistic daily cloud cost and usage dataset.

Why synthetic: real billing exports are confidential, and they never come with ground truth. Simulating the
data-generating process lets us measure what real data cannot tell us: whether an anomaly detector finds the
incidents that actually happened, and whether a 90 % prediction interval really covers 90 % of outcomes.

The process is built to be hard in the ways real cloud spend is hard:
  * 8 workloads with different scale, growth, weekly and month-end patterns
  * pricing regime changes, some known in advance (savings plan, storage tiering, GPU migration)
    and one that is not (dev-test auto-shutdown)
  * seasonal events (Black Friday, holiday freeze, quarter end)
  * 5 kinds of injected cost incidents with labelled excess cost
  * data quality issues (missing metrics, a re-ingested billing export)

Run:  python -m src.data.generate_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

ANOMALY_TYPES = {
    # type: (eligible workloads, min days, max days)
    "idle_resources": (["web-api", "streaming", "data-warehouse", "dev-test", "batch-etl", "ci-cd"], 5, 14),
    "runaway_job": (["ml-training", "batch-etl", "data-warehouse"], 1, 3),
    "egress_spike": (["web-api", "streaming", "storage-archive"], 1, 3),
    "pricing_misconfig": (["web-api", "streaming", "data-warehouse", "batch-etl", "ml-training"], 3, 10),
    "logging_explosion": (["web-api", "streaming", "batch-etl", "storage-archive"], 4, 8),
}


def _calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    cal = pd.DataFrame(index=dates)
    cal["dow"] = dates.day_of_week
    cal["is_weekend"] = cal["dow"] >= 5
    cal["days_to_month_end"] = (dates + pd.offsets.MonthEnd(0) - dates).days
    cal["is_month_end"] = cal["days_to_month_end"] <= 2
    cal["is_quarter_end"] = cal["is_month_end"] & dates.month.isin([3, 6, 9, 12])
    # Black Friday week (Friday after the 4th Thursday of November, plus Cyber Monday).
    bf = pd.Series(False, index=dates)
    for y in sorted(set(dates.year)):
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        thanksgiving = nov[nov.day_of_week == 3][3]
        bf |= (dates >= thanksgiving + pd.Timedelta(days=1)) & (dates <= thanksgiving + pd.Timedelta(days=4))
    cal["is_black_friday"] = bf.values
    cal["is_holiday_freeze"] = ((dates.month == 12) & (dates.day >= 23)) | ((dates.month == 1) & (dates.day <= 1))
    return cal


def _schedule_anomalies(dates: pd.DatetimeIndex, rng: np.random.Generator, n_events: int = 36) -> list[dict]:
    """Place non-overlapping incidents per workload, spread over the whole period."""
    events, taken = [], {w: np.zeros(len(dates), bool) for w in config.WORKLOADS}
    types = list(ANOMALY_TYPES)
    # Spread evenly over time: one event per ~30-day slot, with jitter.
    slots = np.linspace(60, len(dates) - 20, n_events).astype(int)
    for i, start in enumerate(slots):
        a_type = types[i % len(types)]
        eligible, dmin, dmax = ANOMALY_TYPES[a_type]
        for _ in range(50):
            w = rng.choice(eligible)
            s = int(start + rng.integers(-10, 10))
            d = int(rng.integers(dmin, dmax + 1))
            if s + d < len(dates) and not taken[w][max(0, s - 14): s + d + 14].any():
                taken[w][s: s + d] = True
                events.append(dict(event_id=f"E{i + 1:02d}", workload=w, anomaly_type=a_type,
                                   start=dates[s], days=d, severity=float(rng.uniform(0.4, 1.0))))
                break
    return events


def generate(seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(config.START_DATE, config.END_DATE, freq="D")
    n = len(dates)
    cal = _calendar(dates)
    t_years = np.arange(n) / 365.25
    events = _schedule_anomalies(dates, rng)

    frames = []
    for w, p in config.WORKLOADS.items():
        # ---- demand (latent load, in "instances needed at 60 % CPU")
        growth = (1 + p["growth"]) ** t_years
        weekly = np.where(cal["is_weekend"], p["weekend"], 1.0)
        load = p["base"] * growth * weekly
        if w == "web-api":
            load *= np.where(cal["is_black_friday"], 1.6, 1.0) * np.where(cal["is_holiday_freeze"], 0.85, 1.0)
        if w == "streaming":
            load *= np.where(cal["is_black_friday"], 1.4, 1.0)
        if w == "batch-etl":
            load *= np.where(cal["is_month_end"], 1.8, 1.0)
        if w == "data-warehouse":
            load *= np.where(cal["is_quarter_end"], 1.3, 1.0)
        if w == "ci-cd":
            load *= np.where(cal["is_holiday_freeze"], 0.2, 1.0)
        if w == "dev-test":
            after = dates >= config.DEV_AUTOSHUTDOWN_START
            load *= np.where(cal["is_holiday_freeze"], 0.3, 1.0)
            load *= np.where(after & cal["is_weekend"], 0.12 / p["weekend"], 1.0) * np.where(after, 0.75, 1.0)
        if w == "ml-training":
            # Training campaigns: weeks on and off, a persistent AR(1) regime.
            campaign = np.zeros(n)
            state = 1.0
            for i in range(n):
                if i % 7 == 0:
                    state = 0.95 * state + 0.05 * 1.0 + rng.normal(0, 0.35)
                campaign[i] = np.clip(state, 0.3, 2.2)
            load *= campaign
        # AR(1) business noise: demand wanders, it does not jump independently every day.
        ar = np.zeros(n)
        for i in range(1, n):
            ar[i] = 0.85 * ar[i - 1] + rng.normal(0, 0.035)
        load = load * np.exp(ar)

        price = np.full(n, p["price"])
        scale = np.ones(n)
        if w == "ml-training":
            mig = dates >= config.GPU_MIGRATION_START
            price = np.where(mig, config.GPU_MIGRATION_PRICE, price)
            scale = np.where(mig, config.GPU_MIGRATION_SCALE, 1.0)
        instance_type = np.where((w == "ml-training") & (dates >= config.GPU_MIGRATION_START), "g5.2xlarge", p["instance_type"])

        instances = np.maximum(1, np.round(load * scale * np.exp(rng.normal(0, 0.03, n))))
        cpu = np.clip(60 * load * scale / instances + rng.normal(0, 3, n), 3, 97)
        egress = load * p["egress_per_inst"] * np.exp(rng.normal(0, 0.12, n))
        storage = p["storage_tb"] * 1000 * (1 + 0.6 * p["growth"]) ** t_years * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
        deploys = rng.poisson(np.where(cal["is_weekend"], 0.3, 4.0 if w == "ci-cd" else 1.2))
        discount = np.where((dates >= config.SAVINGS_PLAN_START) & (w in config.SAVINGS_PLAN_WORKLOADS),
                            config.SAVINGS_PLAN_DISCOUNT, 0.0)
        storage_price = np.where((w == "storage-archive") & (dates >= config.STORAGE_TIERING_START),
                                 config.STORAGE_TIERING_PRICE, config.STORAGE_PRICE_GB_MONTH)
        price_multiplier = np.ones(n)

        df = pd.DataFrame({"date": dates, "workload": w, "workload_type": p["workload_type"],
                           "instance_type": instance_type})
        df["is_anomaly"] = False
        df["anomaly_type"] = ""
        df["event_id"] = ""

        # Counterfactual copies: the same day without any incident, for exact excess-cost labels.
        base_arrays = dict(instances=instances.copy(), egress=egress.copy(), storage=storage.copy())

        # ---- inject incidents
        for e in (e for e in events if e["workload"] == w):
            idx = np.where((dates >= e["start"]) & (dates < e["start"] + pd.Timedelta(days=e["days"])))[0]
            s = e["severity"]
            if e["anomaly_type"] == "idle_resources":       # forgotten instances: more machines, lower CPU
                extra = np.round(instances[idx] * (0.4 + 0.6 * s))
                cpu[idx] = cpu[idx] * instances[idx] / (instances[idx] + extra)
                instances[idx] += extra
            elif e["anomaly_type"] == "runaway_job":        # a job that never stops: machines and CPU up
                instances[idx] = np.round(instances[idx] * (2 + 2 * s))
                cpu[idx] = np.clip(cpu[idx] * 1.3, 0, 97)
            elif e["anomaly_type"] == "egress_spike":       # misrouted data transfer
                egress[idx] *= 6 + 10 * s
            elif e["anomaly_type"] == "pricing_misconfig":  # usage normal, but billed at a wrong rate
                price_multiplier[idx] = 1.3 + 0.4 * s
            elif e["anomaly_type"] == "logging_explosion":  # debug logs written to storage
                storage[idx] += np.arange(1, len(idx) + 1) * storage[idx[0]] * 0.15 * s  # purged when fixed
            df.loc[idx, ["is_anomaly", "anomaly_type", "event_id"]] = [True, e["anomaly_type"], e["event_id"]]

        mem = np.clip(0.55 * cpu + 28 + rng.normal(0, 4, n), 5, 98)
        df["cpu_utilization"] = cpu.round(1)
        df["memory_utilization"] = mem.round(1)
        df["storage_gb"] = storage.round(0)
        df["network_gb"] = egress.round(1)
        df["instance_count"] = instances.astype(int)
        df["deployment_count"] = deploys
        df["savings_plan_discount"] = discount
        noise = np.exp(rng.normal(0, 0.015, n))

        def costs(inst, egr, stor, mult):
            compute = inst * 24 * price * (1 - discount) * mult
            storage_c = stor * storage_price / 30.4
            return dict(compute_cost=compute * noise, storage_cost=storage_c * noise,
                        network_cost=egr * config.EGRESS_PRICE_GB * noise,
                        other_cost=(0.04 * (compute + storage_c) + 6 * deploys) * noise)

        actual = costs(instances, egress, storage, price_multiplier)
        counterfactual = costs(base_arrays["instances"], base_arrays["egress"], base_arrays["storage"], 1.0)
        for c in config.COST_COMPONENTS:
            df[c] = actual[c].round(2)
        df[config.TARGET] = df[config.COST_COMPONENTS].sum(axis=1).round(2)
        df["excess_cost"] = (df[config.TARGET] - sum(counterfactual.values())).where(df["is_anomaly"], 0).clip(lower=0).round(2)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # ---- data quality issues, as found in real billing exports
    usage_cols = ["cpu_utilization", "memory_utilization", "network_gb"]
    for c in usage_cols:
        miss = rng.random(len(data)) < 0.004
        data.loc[miss, c] = np.nan
    reingested = data[(data["date"] >= "2023-10-02") & (data["date"] <= "2023-10-04")]
    data = pd.concat([data, reingested], ignore_index=True).sort_values(["workload", "date"]).reset_index(drop=True)

    ev = pd.DataFrame(events)
    ev["end"] = ev["start"] + pd.to_timedelta(ev["days"] - 1, unit="D")
    totals = data.drop_duplicates(["workload", "date"]).groupby("event_id")["excess_cost"].sum()
    ev["excess_cost"] = ev["event_id"].map(totals).round(0)
    return data, ev


def main() -> None:
    data, events = generate()
    config.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(config.RAW_PATH, index=False)
    events.to_csv(config.RAW_PATH.parent / "anomaly_events.csv", index=False)
    print(f"wrote {config.RAW_PATH} ({len(data):,} rows), {len(events)} incidents")


if __name__ == "__main__":
    main()
