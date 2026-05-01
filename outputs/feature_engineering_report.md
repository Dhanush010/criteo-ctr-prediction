# Feature Engineering Report

## Overview

- Input source: `data/processed/train_parquet`
- Output path: `data/processed/train_features`
- Output rows: 45,840,617
- Output size: 5.41 GB
- Total runtime: 1485.68 seconds
- Final feature vector dimension: 278,589

## Cardinality Categorization

| Column | Approx Cardinality | Strategy |
|---|---:|---|
| C3 | 10,109,504 | HIGH_CARD |
| C12 | 8,365,982 | HIGH_CARD |
| C21 | 6,449,535 | HIGH_CARD |
| C16 | 5,436,217 | HIGH_CARD |
| C4 | 2,239,607 | HIGH_CARD |
| C24 | 281,672 | HIGH_CARD |
| C26 | 148,093 | HIGH_CARD |
| C10 | 95,718 | MED_CARD |
| C15 | 15,286 | MED_CARD |
| C7 | 12,507 | MED_CARD |
| C11 | 5,855 | MED_CARD |
| C18 | 5,475 | MED_CARD |
| C13 | 3,392 | MED_CARD |
| C19 | 2,134 | MED_CARD |
| C1 | 1,513 | MED_CARD |
| C8 | 657 | LOW_CARD |
| C2 | 564 | LOW_CARD |
| C5 | 305 | LOW_CARD |
| C25 | 108 | LOW_CARD |
| C14 | 28 | LOW_CARD |
| C6 | 24 | LOW_CARD |
| C22 | 18 | LOW_CARD |
| C23 | 15 | LOW_CARD |
| C17 | 10 | LOW_CARD |
| C20 | 4 | LOW_CARD |
| C9 | 3 | LOW_CARD |

## Feature Vector Breakdown

- Integer log features: 13
- Integer quantile bucket features: 13
- Integer missing-indicator features: 13
- Low-cardinality categorical index features: 11
- Low-cardinality categorical frequency features: 11
- Medium-cardinality hash vector: 16,384 dimensions
- High-cardinality hash vector: 262,144 dimensions
- Total dimensions: 278,589

## Rare Bucket Summary

| Column | Rare Distinct Values Collapsed |
|---|---:|
| C1 | 760 |
| C10 | 76,713 |
| C11 | 1,188 |
| C13 | 92 |
| C14 | 1 |
| C15 | 8,026 |
| C17 | 0 |
| C18 | 2,377 |
| C19 | 561 |
| C2 | 44 |
| C20 | 0 |
| C22 | 5 |
| C23 | 1 |
| C25 | 45 |
| C5 | 124 |
| C6 | 10 |
| C7 | 2,415 |
| C8 | 283 |
| C9 | 0 |

## Design Decisions

- Integer features are heavily skewed, so the pipeline keeps the original imputed values but adds log-clipped versions and quantile buckets.
- Integer missing indicators are retained because Phase 2 showed missingness carries measurable signal even when no indicator exceeded 2x lift by itself.
- Low-cardinality categorical columns are rare-bucketed, frequency encoded, and string-indexed so models can use compact dense signals.
- Medium- and high-cardinality categorical columns are hashed to bounded sparse vectors to avoid driver-heavy one-hot encoding.
- The `day_bucket` column is preserved so Phase 4 can use chronological train, validation, and test splits.
- The 25.6% click rate reflects Criteo's released, subsampled dataset; probability calibration should correct this in a later phase.
