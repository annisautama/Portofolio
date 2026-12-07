# Data

**Gas Sensor Array Drift Dataset at Different Concentrations**, Vergara A. (2012), UCI Machine Learning Repository,
DOI [10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M), licence CC BY 4.0.

The data is not committed. Download and parse it with:

```bash
python -m src.data_loader
```

This writes `raw/batch1.dat` ... `raw/batch10.dat` (from the UCI zip) and `processed/gas_sensor_drift.parquet`
(13,910 rows: `batch`, `first_month`, `order_in_batch`, `gas_id`, `gas`, `concentration` and the 128 features
`s01_dR` ... `s16_ema_decay_0.1`).

| Batch | Months | Measurements |
|---|---|---:|
| 1 | 1, 2 | 445 |
| 2 | 3, 4, 8, 9, 10 | 1,244 |
| 3 | 11, 12, 13 | 1,586 |
| 4 | 14, 15 | 161 |
| 5 | 16 | 197 |
| 6 | 17-20 | 2,300 |
| 7 | 21 | 3,613 |
| 8 | 22, 23 | 294 |
| 9 | 24, 30 | 470 |
| 10 | 36 | 3,600 |
