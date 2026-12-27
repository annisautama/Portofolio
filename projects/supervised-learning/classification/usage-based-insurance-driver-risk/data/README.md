# Data

This project uses **POLIDriving** (Marcillo, Arciniegas-Ayala, Valdivieso Caraguay, Sánchez-Gordon &
Hernández-Álvarez, *POLIDriving: A Public-Access Driving Dataset for Road Traffic Safety Analysis*,
Applied Sciences 14(14):6300, 2024), published at https://github.com/laboratorioAI/polidriving_dataset.

The raw files are not redistributed in this repository. Download the exact files used (pinned to commit
`b8037b4`) with:

```bash
python scripts/download_data.py
```

They are saved to `data/raw/polidriving/` (git-ignored).

## Part 2: synthetic telematics insurance portfolio

So, B., Boucher, J.-P., & Valdez, E. A. (2021). *Synthetic Dataset Generation of Driver Telematics*. Risks, 9(4), 58.
100,000 policies with claim counts and amounts, 10 traditional rating factors and 39 telematics variables, generated
from a real Canadian usage-based insurance portfolio (SMOTE + feed-forward neural network).

- Source: `https://www2.math.uconn.edu/~valdez/telematics_syn-032021.csv` (authors' page)
- SHA-256: `558a9f7a5d1833a153dcc5f3c32218a4882ead6f3ecaca3338b3cbf4b13610c4` (checked on download)
- Saved to `data/raw/telematics/telematics_syn-032021.csv` (git-ignored)

`python scripts/download_data.py` downloads both datasets. `python -m src.claims.train` writes the out-of-fold
predictions to `data/processed/claims_oof_predictions.parquet` (git-ignored), which notebooks 13-18 read.
