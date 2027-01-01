# Document Fraud: Edited Payslips and Bank Statements

[![Tests](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml/badge.svg)](https://github.com/annisautama/Portofolio/actions/workflows/credit-risk-tests.yml)

**Which supporting documents should the analyst look at twice?** The detector reads the image, not the text: it
looks for the traces an edit leaves and shows the analyst where they are.

<img src="outputs/figures/02_heatmap_example.png" />

## Key results

On 480 held-out documents, at a threshold set for 5 % of genuine documents flagged:

| Document | Flagged for review |
|---|---:|
| Genuine (some saved again or resized on the way) | 1.7 % |
| Amount retyped in the same font | 71.7 % |
| Amount retyped in another font | 83.3 % |
| Digits copied from elsewhere on the page (copy-move) | 1.7 % |
| Amount pasted from another document (splice) | 5.0 % |

<img src="outputs/figures/01_detection_by_type.png" width="600" />

**Retyping is caught; copying is not.** Copied digits carry the same print, blur and noise as the rest of the page,
so image forensics alone cannot see them. On the example above the analyst can still see the edit another way: the
net pay no longer equals the sum of the lines. [Part 04](../../04-ai-governance/) therefore limits the tool to
triage and asks for the amount to be checked at its source.

## How it works

Four traces of an edit are measured per 16 x 16 pixel block and compared with the rest of the same page:

| Trace | Why an edit shows |
|---|---|
| Error level | content saved fewer times as JPEG changes more when saved once more |
| Scan noise | a printed-and-scanned page has sensor noise everywhere; a repainted patch is too clean |
| Sharpness | text typed onto the file is crisper than printed-and-scanned text |
| JPEG grid | an edit not aligned to the 8 x 8 compression grid leaves block edges in odd places |

A gradient boosting classifier combines the most extreme blocks of each trace (42 features). The alert threshold is
set on out-of-fold scores of the training documents.

## Data: synthetic, and why

Real payslips and bank statements are personal data and cannot be published. The generator
([docfraud/documents.py](docfraud/documents.py)) makes 1,600 specimens with fictional names, employers and banks:
half genuine, half forged in four ways, each printed with "SPECIMEN: synthetic document for model testing". The error
rates describe these forgeries, not every forgery a lender will meet.

## Notebook

Each notebook runs on the project's own package and shows every step with its output. Run them from the `notebooks/` folder after installing `requirements.txt` and Jupyter.

| Notebook | Question |
|---|---|
| [01_document_forensics](notebooks/01_document_forensics.ipynb) | Four forgeries of a payslip, the traces they leave, the detector, and the analyst's heat map |

## Reproduce

```bash
pip install -r requirements.txt pytest
python scripts/run_all.py      # about three minutes
pytest -q
```
