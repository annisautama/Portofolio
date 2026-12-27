# Data

Three public datasets are used. Neither is redistributed in this repository; download both with:

```bash
python scripts/download_data.py
```

## 1. Policies and claims (the tariff)

So, B., Boucher, J.-P., & Valdez, E. A. (2021). *Synthetic Dataset Generation of Driver Telematics*. Risks, 9(4), 58.
100,000 policies with exposure, claim counts and amounts, 10 traditional rating factors and 39 telematics variables,
generated from a real Canadian usage-based insurance portfolio (SMOTE + feed-forward neural network).

- Source: `https://www2.math.uconn.edu/~valdez/telematics_syn-032021.csv` (authors' page)
- SHA-256: `558a9f7a5d1833a153dcc5f3c32218a4882ead6f3ecaca3338b3cbf4b13610c4` (checked on download)
- Saved to `data/raw/telematics/telematics_syn-032021.csv` (git-ignored)

## 2. Raw sensor trips (from signals to rating variables)

POLIDriving (Marcillo, Arciniegas-Ayala, Valdivieso Caraguay, Sánchez-Gordon & Hernández-Álvarez, *POLIDriving: A
Public-Access Driving Dataset for Road Traffic Safety Analysis*, Applied Sciences 14(14):6300, 2024), published at
https://github.com/laboratorioAI/polidriving_dataset. Second-by-second OBD-II and GPS data from real drivers in Quito.
Six trips from four real drivers are used, pinned to commit `b8037b4`; the dataset's synthetic driver is left out.

- Saved to `data/raw/polidriving/` (git-ignored)

## 3. Real-claims benchmark (external validation)

freMTPL2freq: French motor third-party liability portfolio, 678,013 policies with exposure and claim counts, from the
R package CASdatasets (Dutang & Charpentier). It is the standard public benchmark of actuarial machine learning
(Noll, Salzmann & Wüthrich, 2018; Wüthrich & Merz, 2023). It has no telematics; it tests the GLM tariff, the
challenger and the validation design on real claims.

- Source: OpenML data id 41214 (licence CC0), MD5 checked by scikit-learn on download
- Saved to `data/raw/fremtpl2/freMTPL2freq.parquet` (git-ignored); run with `python -m src.benchmark`

## Generated files

`python -m src.train` writes the out-of-fold predictions for every policy to `data/processed/oof_predictions.parquet`
(git-ignored), which notebooks 01-08 read, and the driver rating variables to
`reports/sensor_driver_rating_variables.csv`. `python -m src.benchmark` writes
`data/processed/benchmark_oof_predictions.parquet` (git-ignored) and `reports/benchmark_fremtpl2.json`, which
notebook 09 reads.
