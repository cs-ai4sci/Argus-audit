# Data dictionary and interpretation

All CSV/TSV tables should be read with explicit string types for identifiers. Use UTF-8
(some original tables include a UTF-8 BOM). Preserve original numeric precision when checking
metrics; round only for presentation. Original workbooks retain their source formats.

| Field | Meaning |
|---|---|
| `experiment_id`, `run_id` | Stable grouping of the experiment and stored execution or aggregate. |
| `record_id` | Source/processed record identifier; scope is the named dataset, not a global ID. |
| `original_index`, `processed_index` | Historical source-row or preprocessing position. Do not silently convert to one-based indexing. |
| `raw_file` | Original upstream source relative to the archive root. A benchmark's published table is not necessarily primary measurement data. |
| `processed_file` | Transformed input/intermediate, distinct from original source material. |
| `direct_input` | Immediate input, which may be a table, split, earlier result or supporting artifact. |
| `selection_file` | Record membership/selection evidence, when recovered. Blank means no explicit selection attachment has been established. |
| `sha256`, `raw_sha256` | Hash of the file bytes at the stated relative path. |
| `input_role`, `provenance_status` | What the artifact contributes and what has actually been verified. |
| `source_id`, `artifact_kind` | Identifier resolved in `input_artifacts.csv`; kind distinguishes raw source, processed input, upstream result and supporting input. `sources.csv` lists raw sources only. |
| `training_seed` | Predictor initialization/fitting seed; distinct from split and bootstrap seeds. |
| `split_seed` | Train/validation/test allocation seed. |
| `bootstrap_seed` | Sampling seed used for uncertainty estimation. |
| `actual_log10_kcat`, `predicted_log10_kcat` | True and predicted log10 turnover values in the predictor scoring tables. |
| `sequence_40cluster` | Published 40% sequence-cluster assignment used as the cluster-bootstrap unit. |
| `ood_99`, `ood_80`, `ood_60`, `ood_40` | Published cluster-unseen evaluation subset membership, not a new split. |
| `mean_MAE`, `mean`, `training_seed_SD` | Mean metric and sample SD over training seeds; SD is not a bootstrap confidence interval. |
| `test_bootstrap_95_low`, `test_bootstrap_95_high` | Percentile interval obtained with the specified cluster-bootstrap procedure. |

Cluster-unseen evaluation uses 20,835 development records and 2,315 common test records after
excluding the source test entry ID 23536 (`[H]`). The four subset sizes are 343, 286, 213 and 133.
Training seeds are 0, 1 and 2; uncertainty uses 2,000 bootstrap draws and seed 20261110.

Construction and adaptation retain original field names, including `source_pmid`, `source_doi`,
`assay_id`, `campaign_id`, `ph`, `temperature` and `sequence`. Empty, `unknown` and
`assay_unknown` represent missing/unresolved evidence; they must not be interpreted as
measured assay equivalence. Read each run's schema mapping to distinguish source-native,
derived and absent fields. `label_value` may be raw positive kinetics or a transformed value
depending on the benchmark: consult the recorded task schema and analysis script before pooling.

The source files remain authoritative for table-specific columns. This document does not
assert that all historical custom columns have acquired a complete machine-readable schema.
