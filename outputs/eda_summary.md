# EDA Summary: Criteo CTR Dataset

- The cleaned Parquet dataset contains 45,840,617 rows and 54 columns.
- Overall click-through rate is 25.6223%, with a non-click/click imbalance ratio of 2.90:1.
- CTR varies across day buckets from 24.8536% on day_bucket=1 to 26.3187% on day_bucket=5, supporting time-aware validation.
- Top 3 integer features by missing rate: I12 (76.5%), I1 (45.4%), I10 (45.4%).
- Top 3 categorical features by missing rate: C22 (76.3%), C26 (44.0%), C25 (44.0%).
- Highest-cardinality categorical feature is C3 with approximately 10,109,504 unique values.
- Strongest integer-feature Pearson correlation with label is I10 at 0.174570; raw linear effects are weak overall.
- Null indicators with greater than 2x click-rate lift: none.
- Integer features are heavily skewed, so Phase 3 should use log transforms, bucketization, or robust scaling rather than raw values only.
- Categorical features have wide cardinality ranges, so Phase 3 should combine missing buckets, rare-category handling, feature hashing, and possibly frequency encoding.

## Important Note on Click Rate

The observed 25.6% click rate is **not representative of real-world CTR** (typically 1-5%).
Criteo subsampled the dataset before release: positive (clicked) examples were retained
at a higher rate than negative (non-clicked) examples to control file size. This is
documented behavior of the Criteo Kaggle dataset.

Implications:
- Raw model predictions will be biased high relative to true production click rates
- Phase 5 calibration will explicitly correct for this subsampling using the formula:
  `p_true = (p_pred * w) / (p_pred * w + (1 - p_pred))`
  where `w` accounts for the negative-sample subsampling rate
- AUC-ROC is invariant to class proportions and remains a fair metric
- Log loss values are dataset-specific and should not be compared directly to production benchmarks

## Next Steps for Phase 3

- Build feature engineering pipelines for integer transformations, missing indicators, and hashed categorical features.
- Use a chronological train/validation split based on day_bucket.
- Evaluate models with log loss, AUC, and calibration rather than accuracy.
