# Phase 5 Calibration Report

## Summary

Phase 5 fits probability calibrators on the validation split and evaluates final calibration quality on the held-out test split. It also applies Criteo subsampling correction scenarios to show how Kaggle-scale probabilities shift toward production-realistic CTRs.

## Why Calibration Matters

CTR models are often used as probability estimators, not just rankers. AUC measures ranking quality, but bidding, budgeting, and downstream decision systems need probabilities whose magnitudes are meaningful. Calibration metrics such as log loss, Brier score, and ECE measure whether predicted probabilities match observed click frequencies.

## Subsampling Bias Correction

The Kaggle Criteo dataset has an inflated click rate because clicked and non-clicked examples were retained at different rates before release. We use the correction:

```text
p_corrected = (p_pred * w) / (p_pred * w + (1 - p_pred))
w = (p_true * (1 - p_observed)) / (p_observed * (1 - p_true))
```

- Observed validation CTR used for correction: `0.2569`
- 5% target CTR weight: `0.152240`
- 3% target CTR weight: `0.089461`

These corrected probabilities should be interpreted as production-prior scenarios, while raw/calibrated probabilities are evaluated against the Kaggle test distribution.

## Calibration Methods

- Platt scaling fits a sigmoid calibration model using validation probabilities.
- Isotonic regression fits a monotonic non-parametric calibration function using validation probabilities.
- Calibrators are fitted only on day_bucket=6 and evaluated on day_bucket=7 to avoid test leakage.

## Test Set Results

| Model | Variant | AUC | Log Loss | Brier | ECE | Mean Pred | Actual Rate | Samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LR | raw | 0.725263 | 0.543062 | 0.180624 | 0.067772 | 0.259506 | 0.259690 | 6,548,659 |
| LR | platt | 0.725263 | 0.509743 | 0.167918 | 0.011617 | 0.256291 | 0.259690 | 6,548,659 |
| LR | isotonic | 0.725253 | 0.508604 | 0.167572 | 0.002836 | 0.256868 | 0.259690 | 6,548,659 |
| LR | raw_corrected_5pct | 0.725263 | 0.782268 | 0.232322 | 0.208504 | 0.051186 | 0.259690 | 6,548,659 |
| LR | raw_corrected_3pct | 0.725263 | 0.898989 | 0.242533 | 0.228929 | 0.030761 | 0.259690 | 6,548,659 |
| XGB | raw | 0.759012 | 0.488598 | 0.159798 | 0.013880 | 0.260455 | 0.262442 | 200,029 |
| XGB | platt | 0.759012 | 0.490721 | 0.160309 | 0.020965 | 0.258243 | 0.262442 | 200,029 |
| XGB | isotonic | 0.758927 | 0.487787 | 0.159537 | 0.004743 | 0.258866 | 0.262442 | 200,029 |
| XGB | raw_corrected_5pct | 0.759012 | 0.712463 | 0.215439 | 0.200378 | 0.062064 | 0.262442 | 200,029 |
| XGB | raw_corrected_3pct | 0.759012 | 0.825660 | 0.230722 | 0.223783 | 0.038659 | 0.262442 | 200,029 |

## Key Findings

- Best test ECE among raw/calibrated variants: `lr_isotonic` with ECE `0.002836`.
- `lr_isotonic` preserves ranking performance: test AUC `0.725253` versus raw `lr` AUC `0.725263`.
- XGBoost raw test AUC `0.759012` exceeds LR raw test AUC `0.725263`.
- 5% subsampling correction shifts LR mean test prediction to `0.051186` and XGB to `0.062064`.
- 3% subsampling correction shifts LR mean test prediction to `0.030761` and XGB to `0.038659`.

## Recommendation

Use `lr_isotonic` for Kaggle-distribution calibrated probabilities. For production-realistic probabilities, apply the subsampling correction scenario after choosing the deployment prior, then validate with real production labels if available.

## Figures

- `outputs/figures/11_reliability_diagrams.png`
- `outputs/figures/12_subsampling_correction.png`
- `outputs/figures/13_calibration_metrics.png`
