const P = "The problem", E = "The evidence", V = "The value", N = "The plan";

module.exports = {
  project: "projects/other-applied-ml/sensorlens",
  title: "SensorLens: Business Briefing",
  footer: "SensorLens",
  appendix: false,
  slides: [
    {
      type: "cover",
      title: "Compression is not the problem. Drift is",
      subtitle: "Representation learning and drift monitoring for a 16-sensor, 128-feature electronic nose: 13,910 measurements over 36 months",
      date: "January 2027",
    },
    {
      type: "summary", sec: P, title: "Executive summary: small enough on day one; drift decides the rest",
      stats: [
        { value: "16 ×", label: "smaller, same accuracy", sub: "8 of 128 dimensions: macro F1 0.98 against 0.99 on calibration data", tone: "blue" },
        { value: "0.58", label: "F1 months later", sub: "down from 0.99, worst period 0.32, whatever the representation", tone: "bad" },
        { value: "0.94", label: "F1 with 10 labels per gas", sub: "keep the calibration data and add a short top-up each period" },
      ],
      rec: "**Recommendation:** ship the full-feature model with a label-free drift monitor and a 10-per-gas recalibration, not a compressed model.",
    },
    {
      type: "split", sec: P, title: "Random cross-validation hid a 40-point drop",
      chart: { kind: "col", cats: ["B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10"], series: [{ name: "Macro F1", values: [0.821, 0.797, 0.731, 0.569, 0.523, 0.317, 0.473, 0.421] }],
               fmt: "0.00", min: 0, max: 1, title: "Macro F1 per later batch (months 11–36), model calibrated in months 1–10" },
      figW: 7.2,
      points: [
        "**0.99** with random cross-validation: months mixed, every test point has a same-week twin",
        "**0.58** trained on months 1–10 and tested on months 11–36, as a device is used",
        "**No warning:** the model stays 78–97 % confident while F1 falls",
      ],
    },
    {
      type: "split", sec: E, title: "1 · 8 dimensions suffice; more do not help later",
      chart: { kind: "line", cats: ["1", "2", "3", "4", "6", "8", "12", "16", "24", "32", "48", "64", "96", "128"], legend: true, fmt: "0.0", min: 0, max: 1,
               title: "Macro F1 by number of PCA dimensions",
               series: [{ name: "Calibration hold-out", values: [0.128, 0.693, 0.714, 0.921, 0.974, 0.983, 0.991, 0.984, 0.98, 0.988, 0.988, 0.988, 0.991, 0.991], color: "257DE0" },
                        { name: "Later batches (mean)", values: [0.068, 0.374, 0.379, 0.428, 0.546, 0.517, 0.515, 0.569, 0.558, 0.549, 0.571, 0.576, 0.575, 0.577], color: "E8651F" }] },
      figW: 7.2,
      points: [
        "**PC1 = 57 %** of variance is concentration (how much gas), not which gas",
        "**PC2 is the gas:** 92 % of its variance is explained by the gas",
        "**7 PCs = 95 %** of variance; 8 PCs give F1 0.98 against 0.99",
      ],
    },
    {
      type: "table", sec: E, title: "2 · Nonlinear methods see more, and break first",
      table: { head: ["Representation", "Dims", "Gas clusters (ARI)", "Recon. error, later", "F1 calibration", "F1 later", "F1 later + 10 labels/gas"],
               align: ["l", "r", "r", "r", "r", "r", "r"], widths: [0.18, 0.08, 0.14, 0.15, 0.13, 0.11, 0.21], rowH: 0.46,
               rows: [["**Original**", "128", "0.30", "–", "0.99", "0.58", "**0.94**"], ["PCA", "8", "0.29", "0.15", "0.98", "0.53", "0.77"],
                      ["UMAP", "8", "0.35", "n/a", "0.93", "0.48", "0.52"], ["Autoencoder", "8", "0.56", "0.39", "0.98", "0.44", "0.33"]] },
      callout: "**Autoencoder:** best unsupervised gas clusters, but 2.5 × PCA's error once sensors drift. **UMAP:** shows drift as islands, but maps change with the seed (76 % overlap).",
      calloutH: 1.0,
      foot: "F1 columns use the best of logistic regression, RBF SVM and k-NN, except the top-up column (logistic regression). Reconstruction error: mean squared error in z-score units on batches 3–10.",
    },
    {
      type: "split", sec: E, title: "3 · Each gas drifts its own way",
      image: "reports/deck_assets/s06_1.png", figW: 6.4,
      caption: "Gas centroid trajectories across batches in the calibration PCA space.",
      points: [
        "**0.7–1.3** within-gas spreads: how far later batches sit from their calibration centroid",
        "**Not with time:** month 36 is closer to calibration than months 22–30; drift wanders",
        "**4 stable sensors** (s02, s09, s10, s04) drift least, and carry the gas axis",
      ],
    },
    {
      type: "split", sec: V, title: "A few fresh labels beat any representation",
      chart: { kind: "bar", cats: ["Do nothing", "Re-standardise (no labels)", "Relabel previous batch", "Top-up 2 per gas", "Top-up 5 per gas", "Top-up 10 per gas", "Top-up 20 per gas"],
               series: [{ name: "F1", values: [0.581, 0.622, 0.735, 0.863, 0.91, 0.942, 0.959] }], highlight: [5], fmt: "0.00", min: 0, max: 1,
               title: "Mean macro F1 on later batches, by remedy" },
      figW: 7.0,
      points: [
        "**About 56 labels** per period (10 per gas) lift F1 from 0.58 to 0.94; worst period 0.85",
        "A full relabel costs more and fails after a long gap (0.30)",
        "The same top-up with 8-D PCA: 0.77; UMAP 0.52; autoencoder 0.33",
      ],
    },
    {
      type: "split", sec: V, title: "Know when to recalibrate, and consider fewer sensors",
      chart: { kind: "line", cats: ["1", "2", "3", "4", "6", "8", "12", "16"], legend: true, fmt: "0.0", min: 0, max: 1, title: "Macro F1 on later batches by number of sensors",
               series: [{ name: "With top-up recalibration", values: [0.539, 0.742, 0.872, 0.913, 0.927, 0.925, 0.936, 0.941], color: "257DE0" },
                        { name: "Without recalibration", values: [0.401, 0.514, 0.601, 0.657, 0.635, 0.617, 0.583, 0.585], color: "5F6B7A" }] },
      figW: 7.0,
      points: [
        "**Monitor:** PCA reconstruction ratio tracks real F1 without labels (rho −0.56)",
        "**Alarm at ≥ 3** catches 92 % of drops below F1 0.80 across 45 period pairs",
        "**4 sensors:** 0.91 with top-up against 0.94 for all 16, a candidate for a cheaper array",
      ],
    },
    {
      type: "proven", sec: N, title: "What is proven, and what only field data can show",
      rows: [
        ["Drift, and the fall in accuracy it causes", "UCI gas sensor array drift, 36 months", "Real"],
        ["Top-up recalibration and the drift monitor", "Later batches, labels held back", "Real, out of sample"],
        ["4-sensor subset", "Chosen and tested on the same array", "Proxy"],
        ["Field conditions: mixtures, humidity, other arrays", "Timestamped field measurements", "Needs field data"],
      ],
      callout: "Laboratory data, one array, pure gases: the method and the monitor carry over; the levels must be confirmed in the field.",
    },
    {
      type: "roadmap", sec: N, title: "Ship, pilot, improve",
      phases: [
        { when: "Month 1", head: "Ship", body: "Full-feature classifier, PCA drift monitor and a 10-per-gas recalibration procedure", exit: "Monitor live on every device" },
        { when: "Months 2–4", head: "Pilot", body: "Field data with timestamps; a 4-sensor prototype alongside", exit: "Alarm recall confirmed in the field" },
        { when: "Quarter 2", head: "Improve", body: "Drift-invariant representations; choose which samples to label", exit: "Fewer labels at equal F1" },
      ],
      foot: "The recommendation is a process, not a model: monitor, top up, recalibrate.",
    },
    {
      type: "closing", sec: N, path: "projects/other-applied-ml/sensorlens",
      skills: [
        { head: "Representation learning", body: "PCA, UMAP and an autoencoder, compared on what matters downstream" },
        { head: "Honest evaluation", body: "Time-ordered tests that expose a 40-point drop random CV hid" },
        { head: "Drift monitoring", body: "A label-free alarm that catches 92 % of accuracy drops" },
        { head: "Active maintenance", body: "A 56-label top-up that restores F1 from 0.58 to 0.94" },
        { head: "Hardware insight", body: "A 4-sensor subset that keeps most of the accuracy" },
        { head: "Judgement", body: "Recommending against the compressed model the project set out to build" },
      ],
    },
  ],
};
