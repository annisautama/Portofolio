# Business briefing decks

One template for every project deck: the same theme, slide types and structure (the problem, the evidence, the value,
the plan, what the project demonstrates, and an optional appendix).

| File | Purpose |
|---|---|
| `lib.js` | Theme, slide layouts and slide types (summary, split, table, cards, flow, proven, roadmap, next step, closing) |
| `theme.js` | Writes the colour scheme into the built file |
| `build.js` | Builds one or more decks from `decks/*.js` |
| `decks/*.js` | One content file per project: text, numbers, native charts and figures |

## Build

```bash
cd tools/decks
npm install
node build.js                  # all decks
node build.js credit-01 jakarta-walk
```

Each deck is written to `<project>/reports/deck.pptx`. A PDF copy is exported with LibreOffice:

```bash
soffice --headless --convert-to pdf --outdir <project>/reports <project>/reports/deck.pptx
```

Every number on a slide comes from the project's README, reports or metrics files; synthetic data, simulations and
assumed costs are labelled on the slide where they appear.
