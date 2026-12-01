# Paper figures, datasets, and result files

This checklist covers main Figures 1-4 and Supplementary Figures S1-S4, using the
figure mapping recorded for the manuscript and Supplementary Information dated
2026-11-30. The GitHub source package contains this checklist and the synthetic
example, but does not contain the experimental data archive or figure PDFs.
The selected companion archive `Argus-paper-data.zip` shares one Zenodo record
with the fixed source snapshot:
[10.5281/zenodo.24685179](https://doi.org/10.5281/zenodo.24685179).
This DOI was reserved at package preparation. Consult the
[record page](https://zenodo.org/records/24685179) for current publication status
and access to its source ZIP, data ZIP, and unified README. The data ZIP's
[file URL](https://zenodo.org/records/24685179/files/Argus-paper-data.zip?download=1)
becomes public after publication; the identifier alone is not a verified download.
See [data access](data_access.md) before attempting retrieval.

All artifact paths below are relative to that companion archive, not this source
repository. An upstream dataset link identifies the source of measurements; it
does not download an Argus result file. `included` means present in the selected
companion archive, not publicly downloadable from GitHub.

## Figure checklist

| Figure | Dataset and official source | Main numerical input or result | Available verification |
|---|---|---|---|
| 1 | Conceptual method framework; no experimental dataset | Not applicable | Diagram only |
| 2 | DLKcat kcat: [DLKcat](https://github.com/SysBioChalmers/DLKcat) | Audit summaries and twelve per-run result summaries; details below | Aggregate inspection; full raw-data and prediction check requires excluded inputs |
| 3 | Common CatPred kcat test set: [CatPred data](https://doi.org/10.5281/zenodo.14775076) | `seed_repeat_results_01/summary.csv` and fixed per-record predictions | Five predictors, three fitted seeds; command below |
| 4 | DLKcat kcat: [DLKcat](https://github.com/SysBioChalmers/DLKcat); UniKP Km: [UniKP](https://github.com/Luo-SynBioLab/UniKP); CatPred kcat and Km: [CatPred data](https://doi.org/10.5281/zenodo.14775076); MPEK Km: [MPEK supplement](https://doi.org/10.1093/bib/bbae387) | Construction and matched-context summaries; group-specific inputs below | Aggregate inspection; complete construction reconstruction requires excluded non-CatPred inputs |
| S1 | Conceptual graphical abstract; no experimental dataset | Not applicable | Diagram only |
| S2 | DLKcat kcat: [DLKcat](https://github.com/SysBioChalmers/DLKcat) | Twelve archived `history.jsonl` files | Inspect validation trajectories; no full training verification |
| S3 | DLKcat kcat: [DLKcat](https://github.com/SysBioChalmers/DLKcat) | Three random-split `result.json` summaries | Per-record predictions are excluded; full plot recalculation unavailable from this selection |
| S4 | Same CatPred kcat test set as Figure 3: [CatPred data](https://doi.org/10.5281/zenodo.14775076) | `seed_supplement_results_01/summary.csv` and fixed per-record predictions | Same fixed-prediction command as Figure 3 |

The [complete figure inventory](figure_data_index.csv) contains 181 references:
111 `included`, 68 `external_not_bundled`, and 2 `not_applicable`. Included files
were checked against the selected archive and its SHA256 manifest. External
paths were checked against its exclusion register and are absent from this
selection. References may repeat the same artifact across figures. The two
not-applicable rows record the conceptual figures' lack of a dataset.

The eight final PDFs are included only in the companion archive:

| Figure | Archive-relative PDF path |
|---|---|
| 1 | `figures/main/Fig1.pdf` |
| 2 | `figures/main/Fig2.pdf` |
| 3 | `figures/main/Fig3.pdf` |
| 4 | `figures/condition_controlled_construction/paper_figure4/fig_constructionConsistency.pdf` |
| S1 | `figures/supplement/FigS1.pdf` |
| S2 | `figures/supplement/FigS2.pdf` |
| S3 | `figures/supplement/FigS3.pdf` |
| S4 | `figures/supplement/FigS4.pdf` |

## Figures 2, S2, and S3: DLKcat protocol experiments

These experiments use four protocols (`random`, `sequence_disjoint`,
`matched_random`, and `multi_constraint`) at split seeds 11, 22, and 33.
All twelve runs use training seed 101.

| Role | Archive-relative path or pattern | Selected archive |
|---|---|---|
| Raw DLKcat measurements | `data/raw/_shared/dlkcat/github/DLKcat/DeeplearningApproach/Data/database/Kcat_combination_0918_wildtype_mutant.json` | External |
| SABIO metadata enrichment | `data/raw/_shared/dlkcat/github/DLKcat/BayesianApproach/Data/database/analysis/sabiork/Kcat_sabio.txt` | External |
| Canonical experiment input | `data/processed/_shared/dlkcat/dlkcat_argus.csv` | External |
| Figure 2a audit metrics | `results/dlkcat_protocol_comparison/core_12_runs_20261101/audit/audit_metrics_by_protocol.csv` | Included |
| Audit and prediction metrics by run | `results/dlkcat_protocol_comparison/core_12_runs_20261101/audit/audit_performance_merged.csv` | Included |
| Figure 2b mean and sample standard deviation | `results/dlkcat_protocol_comparison/core_12_runs_20261101/analysis/analysis.json`, field `core_aggregate_mean_sample_sd` | Included |
| Split membership | `data/splits/dlkcat_protocol_comparison/{protocol}_{split_seed}.csv` | External, twelve files |
| Per-record predictions | `results/dlkcat_protocol_comparison/{protocol}_{split_seed}_101/test_predictions.csv` | External, twelve files |
| Run metrics | `results/dlkcat_protocol_comparison/{protocol}_{split_seed}_101/result.json` | Included, twelve files |
| Figure S2 validation trajectories | `results/dlkcat_protocol_comparison/{protocol}_{split_seed}_101/history.jsonl` | Included, twelve files |

Figure S3 uses only the three `random` runs. The CSV inventory expands every
pattern to its exact path. Figure 2's `dlkcat_argus.csv` is different from the
hashed-ridge baseline's `paper_baseline_normalized_input.csv`.
The available summaries and trajectories do not supply the excluded memberships
or per-record predictions. There is no complete numerical reproduction command
for these figures using only the selected archive.

## Figures 3 and S4: common-test prediction metrics

Panels a-e are CatPred, UniKP, CataPro, DLKcat, and adapted MPEK predictors, all
evaluated on the same CatPred kcat test set. Predictor names do not identify five
different test datasets. In particular, the CataPro panel does not use the
separate CataPro benchmark dataset as its test set.

The released test table has 2,316 records. Excluding `record_id=23536` with
`SMILES=[H]` leaves 2,315 common evaluation records. The cluster-unseen subsets at
99%, 80%, 60%, and 40% contain 343, 286, 213, and 133 records respectively.

All files in the following table are included in the selected archive:

| Role | Archive-relative path |
|---|---|
| Training and validation exposure data | `data/raw/_shared/catpred/CatPred-DB/data/kcat/kcat-random_trainval.csv` |
| Released test data | `data/raw/_shared/catpred/CatPred-DB/data/kcat/kcat-random_test.csv` |
| Validation reference | `data/raw/_shared/catpred/CatPred-DB/data/kcat/kcat-random_val.csv` |
| Auxiliary Km data for adapted MPEK | `data/raw/_shared/catpred/CatPred-DB/data/km/km-random_trainval.csv` |
| Input and preprocessing index | `data/raw/cluster_unseen_prediction/three_training_seeds_20261110/input_manifest.csv` |

The result prefix for all entries below is
`results/cluster_unseen_prediction/three_training_seeds_20261110/`:

| Role | Path beneath the result prefix |
|---|---|
| Seed-0 predictions and `ood_99`, `ood_80`, `ood_60`, `ood_40` membership flags | `seed_0/combined/per_test.csv` |
| Adapted MPEK auxiliary selection | `seed_0/mpek/km_train_matches.csv` |
| Figure 3 MAE summary | `analysis/seed_repeat_results_01/summary.csv` |
| Figure 3 per-seed MAE | `analysis/seed_repeat_results_01/per_seed_mae.csv` |
| Figure S4 RMSE, R-squared, and p1mag summary | `analysis/seed_supplement_results_01/summary.csv` |
| Figure S4 per-seed metrics | `analysis/seed_supplement_results_01/per_seed_metrics.csv` |

The figure inventory lists each predictor's seed-1 and seed-2 prediction files
separately. After obtaining the companion archive and placing it at `../archive/`,
run from the source repository root with the installed dependencies:

```text
python scripts/verify_cluster_prediction_release.py --archive ../archive --output ../validation/cluster
```

Use a new output directory outside the archive. Read `verification.json` in that
directory and confirm `passed` is `true`; successful process completion alone
does not establish that the comparisons passed. This recalculates metrics from
fixed predictions for five predictors and three fitted seeds. It does not train
models or establish recovery of every final PDF layout script. See
[reproduction workflows](reproduction.md) for the verification boundary.

## Figure 4: condition-controlled construction

| Dataset and source | Group identifier | Original / retained records / subsets | Canonical input, retained records, and subset cards |
|---|---|---|---|
| [DLKcat kcat](https://github.com/SysBioChalmers/DLKcat) | `paper_dlkcat_kcat` | 16,838 / 5,430 / 499 | External |
| [UniKP Km](https://github.com/Luo-SynBioLab/UniKP) | `paper_unikp_km` | 11,722 / 9,335 / 353 | External |
| [CatPred kcat](https://doi.org/10.5281/zenodo.14775076) | `paper_catpred_kcat` | 23,151 / 123 / 14 | Included |
| [CatPred Km](https://doi.org/10.5281/zenodo.14775076) | `paper_catpred_km` | 41,174 / 216 / 24 | Included |
| [MPEK Km](https://doi.org/10.1093/bib/bbae387) | `paper_mpek_km_adaptation` | 24,585 / 5,531 / 537 | External |

Use the group identifier in these archive-relative patterns; the inventory
contains the exact paths:

| Role | Path pattern |
|---|---|
| Source index, included for all five groups | `data/raw/condition_controlled_construction/{group}/input_manifest.csv` |
| Canonical input | `data/processed/condition_controlled_construction/{group}/canonical_construction_table.csv` |
| Recorded upstream input | `data/processed/condition_controlled_construction/{group}/recorded_upstream_input.csv` |
| Retained records | `results/condition_controlled_construction/{group}/condition_controlled_subsets.csv` |
| Subset cards | `results/condition_controlled_construction/{group}/condition_controlled_subset_cards.csv` |

The MPEK source is worksheet `SI_Fig.1b` of
`data/raw/_shared/MPEK/Supplementary Materials/Source data/Fig.S1-S8 Source data.xlsx`
(external). The row mapping
`provenance/mpek_adaptation/paper_four_agent/mpek_source_row_map.csv` is included;
the copied-record evidence table remains external.

| Panel or role | Included archive-relative result |
|---|---|
| Figure 4a historical summary | `results/condition_controlled_construction/paper_summary/condition_controlled_construction_summary.csv` |
| Corrected summary for future tables | `corrections/20261130/construction_summary_corrected.csv` |
| Figure 4b, field `median_matched_context_consistency` | `results/condition_controlled_construction/matched_context_seed_20260706/benchmark_quality_summary.csv` |
| Unit statistics | `results/condition_controlled_construction/matched_context_seed_20260706/benchmark_quality_unit_metrics.csv` |
| Random-replicate statistics | `results/condition_controlled_construction/matched_context_seed_20260706/benchmark_quality_random_replicates.csv` |

The correction changes two CatPred Km medians to 7.5 records per subset and 6.5
unique variants per subset. It does not change the retained-record or subset
counts above. Historical results remain identified as historical; the manuscript
source has not been updated by this documentation change.

The selected archive supports inspecting these aggregates and the retained
CatPred tables. Complete reconstruction of all five groups requires the external
inputs. The complete-archive construction commands in
[reproduction.md](reproduction.md) therefore are not a reproduction path for
Figure 4 from this selection alone.
