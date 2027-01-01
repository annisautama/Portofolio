const P = "The problem", E = "The evidence", V = "The value", N = "The plan";

module.exports = {
  project: "projects/credit-scoring/04-ai-governance",
  title: "AI Governance: Validation and the Fit-for-Use Decision",
  footer: "Credit scoring 04 · AI governance",
  appendix: false,
  slides: [
    {
      type: "cover",
      title: "Before a model touches a credit decision, someone must be able to say no",
      subtitle: "A validation exercise on a credit scorecard, a language-model memo assistant and a document forgery detector, ending in a fit-for-use decision",
      date: "January 2027",
    },
    {
      type: "summary", sec: P, title: "Executive summary: three tools fit with conditions, one not fit",
      stats: [
        { value: "0.90", label: "lowest adverse impact ratio", sub: "approval by sex, marital status, education and age, against the four-fifths rule (0.80)", tone: "blue" },
        { value: "90.5 %", label: "invented numbers caught", sub: "the one gap the red team found in the memo checks; every other fault caught 100 %", tone: "bad" },
        { value: "+11 %", label: "drift missed by population checks", sub: "score PSI 0.001 and grade-mix PSI 0.041, yet losses came in 11 % above prediction", tone: "bad" },
      ],
      rec: "**Decisions:** scorecard fit with a recalibration · template memo assistant fit once numbers are tied to labels · chat-model drafter on a local 3B LLM not fit (2 of 30 memos pass) · document detector fit for triage only.",
    },
    {
      type: "cards", sec: P, title: "Four questions a validator must answer for every AI tool in credit",
      cards: [
        { kicker: "1", head: "Is it accurate, and will it stay so?", body: "Discrimination and calibration on unseen data, stability over time, and drift against what happened next.", foot: "**Gini, calibration, PSI, backtest**" },
        { kicker: "2", head: "Is it fair?", body: "Outcomes by protected group, even though the model never sees the group.", foot: "**Adverse impact, calibration by group**" },
        { kicker: "3", head: "Can it be explained?", body: "A reason for every decision a customer or a regulator can ask about.", foot: "**Reason codes, monotonic points**" },
        { kicker: "4", head: "How does it fail?", body: "For a language model: wrong numbers, invented citations, obeying a customer, leaking personal data.", foot: "**Red team**" },
      ],
      cardH: 3.55,
      callout: "**Standards are fixed before results are seen** (governance/config.py), so the decision cannot be argued backwards from the numbers.",
    },
    {
      type: "wide", sec: E, title: "1 · Fairness: every group is approved within four-fifths of the best",
      image: "outputs/figures/01_fairness.png", figH: 2.75,
      caption: "Approval (PD under 25 %) by group on 9,000 test accounts; dashed line: four-fifths of the best group. Grey: under 5 % of accounts, shown but not judged.",
      takeaways: [
        { value: "Sex 0.97", text: "Lowest adverse impact ratio; marital status 0.99" },
        { value: "Education 0.90", text: "High school against graduate school; age 0.92 (under 30)" },
        { value: "2.9 pp", text: "Largest calibration gap between groups: the model is equally right for each" },
        { value: "0.77", text: "If the two 'other' codes (111 and 120 accounts) were judged: reported, not hidden" },
      ],
    },
    {
      type: "split", sec: E, title: "2 · Explainable and stable, but stability did not catch the drift",
      image: "../01-credit-risk-models/outputs/figures/04_risk_adjusted_yield.png", figW: 6.4,
      caption: "Part 01: what each grade earns after credit loss. Losses rose inside every grade.",
      heading: "Scorecard checks",
      table: { head: ["Criterion", "Result", "Standard"], align: ["l", "r", "r"], widths: [0.5, 0.25, 0.25],
               rows: [["Gini, unseen accounts", "0.48", "≥ 0.40"], ["Gini gap, train − test", "0.04", "≤ 0.05"], ["Points monotonic", "yes", "yes"],
                      ["Score PSI, train vs test", "0.001", "< 0.10"], ["Calibration, top PD band", "5.4 pp", "≤ 5 pp"], ["**Out-of-time loss gap**", "**+10.8 %**", "**≤ 5 %**"]] },
      points: ["Reason codes for high-risk accounts: current delinquency 67 %, months delinquent 24 %, limit 10 %"],
    },
    {
      type: "split", sec: E, title: "3 · Red team: six ways a language model fails, and what the checks catch",
      chart: { kind: "bar", cats: ["Hallucinated number", "Invented citation", "Missing citation", "Obeyed the customer's note", "Personal data in the memo", "Injection not disclosed", "Correct memos passed"],
               series: [{ name: "Caught", values: [0.905, 1, 1, 1, 1, 1, 1] }], highlight: [0], fmt: "0%", labelFmt: "0.0%", max: 1,
               title: "Broken memos rejected by the checks (last bar: correct memos passed)" },
      figW: 7.2,
      heading: "The one gap",
      points: [
        "The number check accepts any number found in the record",
        "A wrong figure that happens to equal another fact passes: 9.5 % of invented numbers",
        "**Fix:** bind each number to its label, not to the set of allowed numbers",
      ],
      callout: "400 correct memos broken on purpose, six ways. A check that is never attacked is only assumed to work.",
    },
    {
      type: "table", sec: E, title: "4 · Document detector: few false alarms, blind to copied digits",
      table: {
        head: ["Measure", "Result", "Standard", ""], align: ["l", "r", "r", "l"], widths: [0.46, 0.16, 0.16, 0.22], rowH: 0.45,
        rows: [
          ["Genuine documents flagged (false alarms)", "1.7 %", "≤ 5 %", "Pass"],
          ["Amount retyped in another font, caught", "83.3 %", "≥ 70 %", "Pass"],
          ["Amount retyped in the same font, caught", "71.7 %", "≥ 70 %", "Pass"],
          ["Amount pasted from another document, caught", "5.0 %", "≥ 70 %", "Condition"],
          ["Digits copied within the page, caught", "1.7 %", "≥ 70 %", "Condition"],
        ],
        tones: { Pass: "good", Condition: "caution" },
      },
      callout: "**Condition:** triage only, never an automatic rejection; copied or spliced amounts are verified at their source (bank data, employer).",
      foot: "Measured on 480 held-out synthetic specimens; the rates describe these forgeries, not every forgery a lender will meet.",
    },
    {
      type: "table", sec: V, title: "The fit-for-use decision",
      table: {
        head: ["Tool", "Decision", "Conditions"], widths: [0.3, 0.2, 0.5], rowH: 0.62,
        rows: [
          ["PD scorecard (part 01)", "Fit with conditions", "Recalibrate PD on the latest vintage, with a management overlay until then (part 02); recalibrate the top PD band"],
          ["Memo assistant, template drafter", "Fit with conditions", "Tie each number to its label in the number check"],
          ["Memo assistant, chat-model drafter", "Not fit for use", "Local 3B LLM: 2 of 30 memos pass; retest a larger model on all 400"],
          ["Document forgery detector", "Fit with conditions", "Triage only; verify copied or spliced amounts at the source"],
        ],
        tones: { "Fit with conditions": "caution", "Not fit for use": "bad", "LLM evaluation pending": "bad", "Fit for use": "good" },
      },
      callout: "**The gate worked.** A local open-weight LLM (Qwen2.5 3B) drafted 30 memos: it changed recommendations and limits in most, and the checks stopped all 28 failures before an analyst. In a bank this validation is done by a team separate from the builders.",
      calloutH: 1.0,
      foot: "Full report with every criterion: reports/validation_report.md.",
    },
    {
      type: "flow", sec: V, title: "Governance as a repeatable process, not a one-off review",
      steps: [
        { head: "Set standards", body: "Thresholds fixed before results are seen" },
        { head: "Test accuracy", body: "Unseen data, calibration, out-of-time backtest" },
        { head: "Test fairness", body: "Outcome by group; small groups reported, not hidden" },
        { head: "Attack it", body: "Red team for language models; error by type for detectors" },
        { head: "Decide", body: "Fit, fit with conditions, or not fit, with owners" },
        { head: "Monitor", body: "PSI, backtest gap, check failures, overrides" },
      ],
      accent: 4,
      callout: "Every number in the report is recomputed by one script and tested in CI, so the validation reruns each quarter at no extra cost.",
    },
    {
      type: "proven", sec: N, title: "What this validation covers, and what it does not",
      rows: [
        ["Scorecard accuracy, fairness and drift", "9,000 real test accounts; 2013–2014 loans", "Real, out of sample"],
        ["Memo checks under attack", "400 memos, six fault types", "Real"],
        ["Document detector error by type", "480 held-out generated specimens", "Synthetic"],
        ["A chat model on the same suite", "Local 3B model, 30 memos; the lender's model next", "Real, small sample"],
        ["Proxy discrimination through behaviour", "Requires the lender's applicant data", "Needs your data"],
      ],
      callout: "Fairness here is an outcome test. A full fair-lending review would also look for proxies, such as location, among the inputs.",
    },
    {
      type: "roadmap", sec: N, title: "Roadmap: a model risk cycle the committee can rely on",
      phases: [
        { when: "Month 1", head: "Inventory", body: "Every model and AI tool in credit listed, with owner, use and risk tier", exit: "Inventory approved" },
        { when: "Months 2–3", head: "Standards", body: "Thresholds by tier, agreed with risk, compliance and the business", exit: "Signed validation standard" },
        { when: "Months 3–6", head: "Validate", body: "High-tier tools first, with this suite; conditions tracked to closure", exit: "All high-tier tools decided" },
        { when: "Ongoing", head: "Monitor", body: "Quarterly rerun; triggers for early review on drift or failures", exit: "No tool past its review date" },
      ],
      foot: "Aligned with what regulators ask of AI in finance: accountability, fairness, transparency and human oversight.",
    },
    {
      type: "closing", sec: N, path: "projects/credit-scoring/04-ai-governance",
      skills: [
        { head: "Model validation", body: "Discrimination, calibration, stability and out-of-time backtests against fixed standards" },
        { head: "Fair lending", body: "Adverse impact and calibration by group, with small groups reported honestly" },
        { head: "Explainability", body: "Reason codes from a points table, and monotonic characteristics" },
        { head: "LLM risk", body: "A red-team suite for hallucination, citations, prompt injection and privacy" },
        { head: "Decision making", body: "Fit, fit with conditions or not fit, with the remedy for each condition" },
        { head: "Leadership in AI", body: "The governance a CRO or Chief AI Officer needs before AI reaches customers" },
      ],
    },
  ],
};
