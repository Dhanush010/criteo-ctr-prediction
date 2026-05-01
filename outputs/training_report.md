# Phase 4 Training Report

## Dataset

- Feature input: `data/processed/train_features/`
- Feature vector dimension: 278,589
- Time split: train days 1-5, validation day 6, test day 7

## Metrics

| Model | Train Rows | Val AUC | Val Log Loss | Test AUC | Test Log Loss | Avg Pred Val | Actual CTR Val |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spark Logistic Regression | 32,743,299 | 0.728806 | 0.539231 | 0.725262 | 0.543062 | 0.259415 | 0.256946 |
| Spark XGBoost sampled | 999,771 | 0.764812 | 0.481355 | 0.759009 | 0.488598 | 0.259573 | 0.257786 |

## Training Times

- Spark Logistic Regression: 1921.97 seconds
- Spark XGBoost sampled: 90.85 seconds

## Observations

- Logistic Regression trains on the full chronological training split and is the distributed baseline.
- XGBoost trains on stratified samples because the 278,589-dimensional sparse feature vector is too large for single-node full-data boosting.
- Average predicted probabilities should be interpreted against the sampled Kaggle CTR, not real production CTR.
- Phase 5 should calibrate probabilities and explicitly address Criteo's positive/negative subsampling bias.
