# Model Card: SensorLens Gas Classifier and Drift Monitor

## Model details

| Item | Value |
|---|---|
| Task | Identify one of 6 gases from a 16-sensor metal-oxide array; flag sensor drift without labels |
| Classifier | Multinomial logistic regression on all 128 features (`asinh` then z-scoring) |
| Drift monitor | PCA keeping 95 % of variance (7 components) on the same scaled features; score = mean reconstruction error of a batch / reference error; alarm at ≥ 3 |
| Training data | Batches 1-2 (months 1-10), 1,689 measurements, all six gases |
| Compared alternatives | 8-D PCA, 8-D UMAP, 8-D autoencoder (128-64-32-16-8), 5-D LDA; RBF SVM and k-NN read-outs |
| Artifact | `models/sensorlens_deployment.joblib` (classifier + monitor, scikit-learn 1.9.1) |
| Research artifacts | `models/pca8.joblib`, `models/umap8.joblib`, `models/autoencoder8.pt` |
| Author | Annisa Utama Berliana |

## Intended use

- **In scope:** gas identification on this sensor array type; deciding *when* to recalibrate; analysis of sensor
  redundancy and drift.
- **Out of scope:** gas mixtures, gases outside the six classes (the model always answers one of the six), safety-critical
  alarms without a recalibration process, other sensor arrays without revalidation.

## Data

UCI Gas Sensor Array Drift Dataset at Different Concentrations (Vergara et al., 2012), CC BY 4.0. 13,910
measurements, 6 gases at 1-1,000 ppmv, 10 batches over 36 months. No missing values or duplicates; extreme values
(12 % of measurements have at least one) are kept and handled by the `asinh` transform.

## Evaluation

| Check | Result |
|---|---|
| Calibration hold-out (20 % of batches 1-2) | macro F1 0.991 |
| Random 5-fold CV over all batches (for comparison only) | macro F1 0.991 |
| **Later batches 3-10, no recalibration** | **macro F1 0.58 (per batch 0.32-0.82)** |
| Later batches, + 10 labelled samples per gas per batch | macro F1 0.94 (worst batch 0.85; sd over 5 draws 0.004) |
| Same, 8-D PCA / UMAP / autoencoder instead of 128 features | 0.77 / 0.52 / 0.33 |
| Monitor vs real F1 over 45 train/test batch pairs | Spearman -0.56; ROC AUC 0.76 for F1 < 0.80 |
| Alarm at ratio ≥ 3 | recall 0.92, precision 0.875 (base rate 0.84) |
| Classifier confidence as a monitor | Spearman -0.19 (p = 0.21); AUC 0.48 |

## Limitations

- **Drift is the dominant failure mode.** Without recalibration, accuracy falls by 40 points within months, and
  confidence stays high (78-97 %) while it does.
- **Laboratory data.** One array, controlled delivery of pure gases; field conditions (humidity, temperature,
  mixtures) are untested.
- **Non-monotonic drift.** Month 36 is closer to calibration than months 22-30; elapsed time is not a reliable
  recalibration schedule on its own.
- **Uneven batches** (161-3,613 measurements) make per-batch scores noisy.
- **Closed set.** Unknown gases are forced into one of six classes; the monitor may flag them as drift.

## Monitoring and maintenance

- Every batch / day of operation: compute the reconstruction ratio on unlabelled measurements.
- On alarm (≥ 3): run the top-up protocol (about 10 measurements of each reference gas), refit the classifier on
  calibration data + top-up samples, refit the monitor reference.
- Track recall / precision of the alarm in the field; revisit the threshold after the pilot.
- `pytest` and CI on every change (`.github/workflows/sensorlens-tests.yml`).
