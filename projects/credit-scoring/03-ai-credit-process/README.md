# 03 · AI in the Credit Process

AI that prepares the work of the credit analyst. **The analyst still decides.**

| Tool | What it does | Key result |
|---|---|---|
| [Credit memo assistant](credit-memo-assistant/) | Drafts the limit-review memo from the account record and the part 01 scorecard, citing the clause of the credit policy behind every recommendation | 400 of 400 template-drafted memos pass all eight checks; a local 3B LLM passes 2 of 30, the rest are stopped by the checks; every prompt-injection note flagged, no ordinary note flagged |
| [Document fraud](document-fraud/) | Flags payslips and bank statements whose key amount was edited, and shows the analyst where | Catches 72 % of retyped amounts and 83 % of font mismatches, flags 1.7 % of genuine documents; misses copy-move and splice edits |

Both are validated in [part 04](../04-ai-governance/).

Notebooks: [credit memo assistant](credit-memo-assistant/notebooks/01_memo_assistant_walkthrough.ipynb) · [document forensics](document-fraud/notebooks/01_document_forensics.ipynb)

📊 **Business briefing:** [slides (PDF)](reports/deck.pdf) · [PowerPoint (.pptx)](reports/deck.pptx)
