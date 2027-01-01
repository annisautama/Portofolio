const P = "The problem", E = "The evidence", V = "The value", N = "The plan";

module.exports = {
  project: "projects/other-applied-ml/cloud-cost-forecasting",
  title: "Cloud Cost Forecasting: Business Briefing",
  footer: "Cloud cost forecasting",
  appendix: false,
  slides: [
    {
      type: "cover",
      title: "Forecasting cloud spend and catching cost incidents early",
      subtitle: "1-, 7- and 30-day forecasts with honest uncertainty, and daily anomaly alerts, tested on six untouched months",
      date: "January 2027",
    },
    {
      type: "summary", sec: P, title: "Executive summary: next-day spend within 3 %, every incident caught",
      stats: [
        { value: "3.0 %", label: "next-day forecast error", sub: "against 6.9 % for the same weekday last week", tone: "blue" },
        { value: "12 / 12", label: "2024 cost incidents caught", sub: "against 4 / 12 for the usual FinOps rule" },
        { value: "63 %", label: "of incident cost avoidable", sub: "with next-day action; the usual rule: 16 %" },
      ],
      rec: "**Recommendation:** a 90-day shadow pilot on the real billing export; monthly budgets stay on the run-rate until machine learning wins two quarters.",
    },
    {
      type: "split", sec: P, title: "Usage grows, but price changes flattened the bill",
      chart: { kind: "col", cats: ["2022 H1", "2022 H2", "2023 H1", "2023 H2", "2024 H1", "2024 H2"], series: [{ name: "US$ per day", values: [5263, 5497, 6287, 6221, 5798, 5716] }],
               fmt: "#,##0", title: "Average daily cloud spend, 8 workloads (US$)" },
      figW: 7.0,
      points: [
        "**3** contracted price changes in 9 months: savings plan, storage tiering, GPU migration",
        "**1.5 %** of spend lost to 36 incidents: idle resources, runaway jobs, egress spikes, wrong pricing",
        "Today incidents only surface on the **monthly** invoice",
      ],
    },
    {
      type: "flow", sec: P, title: "From a billing export to forecasts, ranges and alerts",
      steps: [
        { head: "Validate export", body: "Duplicate export dropped; gaps filled" },
        { head: "No look-ahead", body: "Only what is known at the end of the day" },
        { head: "Monthly backtest", body: "Purge gap = horizon; test used once" },
        { head: "Honest ranges", body: "90 % intervals calibrated per team" },
        { head: "Daily alerts", body: "Three specialised detectors combined" },
      ],
      accent: 4,
      callout: "**Leakage check:** using the next day's usage halves the error (7.3 % → 3.6 %) but can never run in production. Rejected.",
    },
    {
      type: "split", sec: E, title: "1 · Machine learning wins for days and weeks, not yet for the month",
      chart: { kind: "col", cats: ["Next day", "Next 7 days", "Next 30 days"], legend: true, fmt: "0.0", title: "Company-level error (WAPE, %), test Jul–Dec 2024",
               series: [{ name: "Seasonal naive", values: [6.9, 4.7, 2.0], color: "5F6B7A" }, { name: "28-day run-rate", values: [9.1, 3.6, 2.0], color: "A9B1BC" }, { name: "LightGBM", values: [3.0, 3.1, 2.7], color: "257DE0" }] },
      figW: 7.2,
      points: [
        "**−56 %** next-day error against the seasonal naive; next week −35 %",
        "For budgets the run-rate stays champion; machine learning runs as challenger",
        "At 30 days the model was biased where cost levels changed (GPU migration, tiering, holiday freeze)",
      ],
    },
    {
      type: "split", sec: E, title: "2 · A 90 % range that really holds 90 % of outcomes",
      chart: { kind: "col", cats: ["Global conformal", "Per-team conformal", "Quantile regression"], legend: true, fmt: "0", min: 0, max: 100,
               title: "Share of outcomes inside the 90 % range, test set (%)",
               series: [{ name: "1 day", values: [92, 91, 83], color: "257DE0" }, { name: "7 days", values: [94, 91, 80], color: "5F6B7A" }] },
      figW: 7.0,
      points: [
        "**Per-team:** calibrated on each team's own errors, 90.8 % at 1 and 7 days",
        "**Global:** looks safe on average but under-covers volatile ML training (81 %)",
        "**Quantile:** narrowest, but over-confident on new data (67–83 %)",
      ],
    },
    {
      type: "split", sec: E, title: "3 · Specialised detectors together catch every incident",
      chart: { kind: "bar", cats: ["FinOps rule (k × average)", "Rolling z-score", "More than expected", "Same usage, higher bill", "One component jumps", "Combined"],
               series: [{ name: "Caught", values: [4, 6, 8, 2, 7, 12] }], highlight: [5], fmt: "0", max: 12, title: "2024 incidents caught (of 12), walk-forward" },
      figW: 7.0,
      points: [
        "**More than expected:** sudden jumps, runaway jobs, idle resources, egress",
        "**Same usage, higher bill:** the only one that sees wrong pricing",
        "**One component jumps:** small storage incidents invisible in total cost",
      ],
      callout: "Cost: 7.2 false alert-days a month, about 2 a week for FinOps.",
    },
    {
      type: "cards", sec: V, title: "What the system cannot do yet",
      cards: [
        { kicker: "Simulated", head: "Simulated data", body: "Ground truth made results measurable, but real bills have credits, refunds and late adjustments.", foot: "**Next:** shadow pilot on real billing data" },
        { kicker: "2.7 vs 2.0", head: "Month-ahead", body: "ML lost to the run-rate on test: biased after cost-level changes.", foot: "**Next:** a hybrid model on top of the run-rate" },
        { kicker: "7.2 / month", head: "Alert volume", body: "Thresholds tuned on 6 incidents; false alerts above plan (7.2 vs 4 per month).", foot: "**Next:** one alert per incident, owner feedback" },
      ],
      cardH: 3.2,
      callout: "Contracted price changes must be entered in a contract calendar to be used as known-future inputs.",
    },
    {
      type: "proven", sec: N, title: "What is proven, and what only the real bill can show",
      rows: [
        ["Forecast error and interval coverage", "Six untouched test months", "Simulation"],
        ["Incident detection, walk-forward", "12 injected 2024 incidents", "Simulation"],
        ["Cost of incidents avoided", "Simulated incident costs", "Scenario"],
        ["Accuracy on your accounts, teams and contracts", "Cost and Usage Report, contract calendar", "Needs billing data"],
      ],
      callout: "The billing data are simulated so that every incident is known; the methods, backtests and checks carry over to a real export.",
    },
    {
      type: "roadmap", sec: N, title: "Next 90 days: prove it on the real bill",
      phases: [
        { when: "Weeks 1–6", head: "Shadow pilot", body: "Connect the Cost and Usage Report; compute, do not send", exit: "Next-week error ≤ 5 %, data contract green" },
        { when: "Weeks 7–12", head: "Alerts live", body: "Daily alerts to FinOps and owners, one per incident", exit: "≥ 75 % of incidents caught, ≤ 1 false alert a day" },
        { when: "Next quarter", head: "Budgets", body: "Publish the ML month-ahead next to the run-rate", exit: "Promote ML after two winning quarters" },
      ],
      foot: "Monitoring from day one: weekly error and bias per team · interval coverage · alert feedback · monthly re-fit.",
    },
    {
      type: "closing", sec: N, path: "projects/other-applied-ml/cloud-cost-forecasting",
      skills: [
        { head: "Time-series forecasting", body: "LightGBM against naive and run-rate benchmarks, at three horizons" },
        { head: "Backtesting", body: "Walk-forward with a purge gap, a test set used once, no look-ahead" },
        { head: "Uncertainty", body: "Conformal intervals that hold their coverage per team" },
        { head: "Anomaly detection", body: "Three detectors, each for a kind of incident a total-cost rule misses" },
        { head: "FinOps", body: "Forecasts and alerts framed as budget and incident decisions" },
        { head: "Judgement", body: "Keeping the run-rate as champion where ML does not win yet" },
      ],
    },
  ],
};
