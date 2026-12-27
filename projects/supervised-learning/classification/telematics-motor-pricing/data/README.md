# Data

Five public datasets are used. Neither is redistributed in this repository; download both with:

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

## 4. Regional benchmarks: motorcycles and Southeast Asia

Two real portfolios from CASdatasets (Dutang & Charpentier), pinned to commit `a609b07` and checked by SHA-256
(`src/settings.py`), downloaded by `python -m src.regional` to `data/raw/regional/` (git-ignored):

| File | Content | Size |
|---|---|---|
| `swmotorcycle.rda` | Swedish motorcycle insurance, Wasa 1994-1998, partial casco (Ohlsson & Johansson, 2010) | 64,548 records, 697 claims |
| `sgautonb.rda` | Singapore motor insurance 1993, with No Claims Discount (Frees & Valdez, 2008) | 7,483 policies, 523 claims |

Indonesian studies on motor claims (IJACSA 2021, 13,635 policies; Rustam & Ariantari, 2018; Gunawan, Faizal &
Susyanto, 2024; university theses) use confidential company data that is not published, so they are cited as related
work, not used as data. Kaggle motor datasets were not used: most have no exposure, which a frequency tariff needs.

## 5. Indonesian public data (phase 0 of the roadmap)

The next version replaces the example OJK band and the market context with official Indonesian tables. They are
not downloaded automatically: the BPS website blocks scripted downloads and its API needs a personal key. Export
each table as CSV and save it under `data/raw/indonesia/`:

| Table | Publisher | Use |
|---|---|---|
| Number of motor vehicles by province and type (*Jumlah Kendaraan Bermotor Menurut Provinsi dan Jenis Kendaraan*) | BPS | Exposure by *wilayah*; share of motorcycles |
| Road accidents, deaths, injuries and material loss (*Jumlah Kecelakaan, Korban Mati, Luka Berat, Luka Ringan, dan Kerugian Materi*) | BPS, from Korlantas Polri | Accident frequency per vehicle by province: does the OJK *wilayah* split follow risk? |
| Insurance statistics, motor line premium and claims (*Statistik Perasuransian*) | OJK | Claims ratio of the motor line over time |
| Tariff bands by vehicle category and *wilayah* (SEOJK 6/SEOJK.05/2017, Lampiran IV) | OJK | Real bands in place of the example band |

## Generated files

`python -m src.train` writes the out-of-fold predictions for every policy to `data/processed/oof_predictions.parquet`
(git-ignored), which notebooks 01-08 read, and the driver rating variables to
`reports/sensor_driver_rating_variables.csv`. `python -m src.benchmark` writes
`data/processed/benchmark_oof_predictions.parquet` (git-ignored) and `reports/benchmark_fremtpl2.json`, which
notebook 09 reads.
