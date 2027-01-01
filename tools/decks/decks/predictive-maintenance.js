const P = "The problem", E = "The evidence", V = "The value", N = "The plan";

module.exports = {
  project: "projects/other-applied-ml/predictive-maintenance",
  title: "Predictive Maintenance: Business Briefing",
  footer: "Predictive maintenance",
  appendix: false,
  slides: [
    {
      type: "cover",
      title: "Predicting machine failure before it stops production",
      subtitle: "Machine-learning decision support for maintenance teams, validated on 10,000 machine cycles (AI4I 2020), with an alert rule chosen from maintenance costs",
      date: "January 2027",
    },
    {
      type: "summary", sec: P, title: "Executive summary: 9 in 10 failures flagged before they happen",
      stats: [
        { value: "89.7 %", label: "failures flagged in advance", sub: "61 of 68 on unseen test data" },
        { value: "−72 %", label: "estimated maintenance cost", sub: "US$ 680k → US$ 190k against reactive repair (illustrative costs)", tone: "blue" },
        { value: "0.905", label: "PR-AUC ranking quality", sub: "the no-skill baseline is 0.034" },
      ],
      rec: "**Recommendation:** a 12-week shadow-mode pilot on one production line, then roll out with an alert threshold Finance has signed off.",
      foot: "Illustrative costs: missed failure US$ 10,000 · false alarm US$ 500 · planned repair US$ 1,500.",
    },
    {
      type: "split", sec: P, title: "Failures are rare, but every miss is expensive",
      chart: { kind: "bar", cats: ["Heat dissipation", "Overstrain", "Power", "Tool wear", "Random"], series: [{ name: "Failures", values: [115, 98, 95, 46, 19] }],
               fmt: "0", title: "Failure records by mechanism, 10,000 cycles" },
      figW: 6.8,
      points: [
        "**3.4 %** of machine cycles end in failure: 339 of 10,000",
        "A model that never predicts failure is **96.6 %** accurate, so accuracy is the wrong KPI",
        "A missed failure costs about **20 ×** an unnecessary inspection",
      ],
      callout: "**So:** rank by risk, then set the alert where the cost of misses and false alarms is lowest.",
    },
    {
      type: "flow", sec: P, title: "From sensor readings to a maintenance decision",
      steps: [
        { head: "Validate data", body: "Quality checks; drop leaky failure-mode columns" },
        { head: "Physics features", body: "Thermal gap, mechanical power, overstrain ratio" },
        { head: "Compare 6 models", body: "5-fold cross-validation; best: HistGradientBoosting" },
        { head: "Calibrate", body: "A 7 % risk score means about 7 % of machines fail" },
        { head: "Cost-based alert", body: "Alert at ≥ 6 % risk, the cost-optimal point" },
      ],
      accent: 4,
      callout: "**Leakage check:** the failure-mode flags alone reach PR-AUC 0.85 with no sensor data, because they are only known after a failure. They were excluded.",
    },
    {
      type: "split", sec: E, title: "1 · Domain knowledge mattered 8 × more than tuning",
      chart: { kind: "col", cats: ["Decision tree", "Random forest", "HistGradientBoosting", "XGBoost"], legend: true, fmt: "0.00", min: 0, max: 1,
               title: "PR-AUC, 5-fold cross-validation",
               series: [{ name: "Raw sensors", values: [0.541, 0.744, 0.786, 0.78], color: "5F6B7A" }, { name: "Raw + physics features", values: [0.809, 0.894, 0.893, 0.865], color: "257DE0" }] },
      figW: 7.4,
      table: { head: ["Source of gain", "PR-AUC"], align: ["l", "r"], widths: [0.7, 0.3],
               rows: [["**Physics-informed features**", "**+0.107**"], ["Hyperparameter tuning", "+0.014"]] },
      points: ["HistGradientBoosting selected: best with the features, and fast to retrain"],
    },
    {
      type: "split", sec: E, title: "2 · 61 of 68 failures flagged, for 57 extra inspections",
      chart: { kind: "col", cats: ["No model", "Default threshold 0.5", "Cost-optimal threshold"], series: [{ name: "Total cost (US$ k)", values: [680, 195.5, 190] }],
               highlight: [2], fmt: "0", title: "Total cost on the 2,000-cycle test set, US$ k" },
      figW: 6.4,
      heading: "Hold-out test set, alert at ≥ 6 % risk",
      table: { head: ["", "Alert", "No alert"], align: ["l", "r", "r"], widths: [0.4, 0.3, 0.3],
               rows: [["**Failure**", "**61 caught**", "7 missed"], ["No failure", "57 inspections", "1,875 left alone"]] },
      points: ["The threshold comes from the cost of a miss against a false alarm, not from the default 0.5"],
    },
    {
      type: "wide", sec: E, title: "3 · Engineers can see why a machine is flagged",
      image: "reports/deck_assets/s07_1.png", figH: 2.9,
      caption: "SHAP dependence: the model's learned effects match the documented physics of milling-machine failure.",
      takeaways: [
        { value: "Power", text: "Risk rises outside the safe 3.5–9 kW band" },
        { value: "Overstrain", text: "Risk jumps once wear × torque passes the limit" },
        { value: "Thermal gap", text: "A small temperature gap at low speed raises risk" },
      ],
    },
    {
      type: "cards", sec: V, title: "What the model cannot do yet",
      cards: [
        { kicker: "4 of 10", head: "Tool-wear failures", body: "Rare (46 cases in total), in a narrow wear window.", foot: "**Next:** a time-series tool-life model" },
        { kicker: "0.1 %", head: "Random failures", body: "Unpredictable by design, independent of the sensors.", foot: "**Accept:** no sensor model can catch them" },
        { kicker: "Synthetic", head: "Generated data", body: "AI4I is generated from physical rules. Real plant data will be noisier.", foot: "**Next:** re-train and re-calibrate on plant history" },
      ],
      cardH: 3.2,
      callout: "**Cost figures are illustrative.** Finance must confirm the cost of a missed failure, which sets how aggressive alerting should be.",
    },
    {
      type: "proven", sec: N, title: "What is proven, and what only plant data can show",
      rows: [
        ["Failure ranking and calibration on unseen cycles", "AI4I 2020, 2,000-cycle hold-out", "Synthetic"],
        ["Physics features beat tuning", "5-fold cross-validation", "Synthetic"],
        ["Costs of a miss, a false alarm, a repair", "Illustrative levels", "Assumed"],
        ["Accuracy on your machines and sensors", "Plant history with failure logs", "Needs plant data"],
      ],
      callout: "AI4I is a recognised benchmark built from physical rules: it proves the method, not the level of accuracy on a real line.",
    },
    {
      type: "roadmap", sec: N, title: "Next 90 days: prove it on real plant data",
      phases: [
        { when: "Weeks 1–4", head: "Shadow mode", body: "Score one line live, take no action", exit: "PR-AUC ≥ 0.70 on plant data" },
        { when: "Weeks 5–8", head: "Pilot alerts", body: "Send alerts to one shift team", exit: "≥ 60 % of failures flagged, < 10 alerts per shift" },
        { when: "Weeks 9–12", head: "Review and roll out", body: "Cost review with Finance", exit: "Downtime hours avoided, measured" },
      ],
      foot: "Monitoring from day one: weekly PR-AUC · input drift on torque, speed and tool wear · alert-volume guardrails.",
    },
    {
      type: "closing", sec: N, path: "projects/other-applied-ml/predictive-maintenance",
      skills: [
        { head: "Imbalanced classification", body: "PR-AUC, not accuracy, for a 3.4 % event rate" },
        { head: "Feature engineering", body: "Physics-informed features worth 8 × more than tuning" },
        { head: "Calibration", body: "Risk scores that mean what they say, so thresholds can be set on cost" },
        { head: "Decision analysis", body: "An alert threshold chosen from the cost of misses and false alarms" },
        { head: "Explainability", body: "SHAP effects checked against the physics of the machine" },
        { head: "Rigour", body: "A leakage check that removed a feature worth 0.85 PR-AUC" },
      ],
    },
  ],
};
