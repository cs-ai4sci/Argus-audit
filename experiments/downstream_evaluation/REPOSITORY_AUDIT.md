# Phase 1 — Downstream evaluation repository audit

Audit date: 2026-10-31. This report was completed before implementing the new experiments. It does not modify historical audit modules or results or launch full model training. Paths are relative to `2_project/`.

## Main findings

1. **The Hashed Ridge model can be reused directly, but historical results cannot be inserted into the new three-partition matrix.** Historical experiments merge train+val by default, and repaired splits have no validation set; record-level predictions, PCC, training seeds, and repeated experiments are missing. Historical results are retained separately.
2. **The four protocols are not yet all available.** Random can reconstruct the record assignments in the current CSV exactly; existing sequence/campaign/multi repairs allocate only two partitions. No Matched Random implementation satisfies this task's definition. Existing fixed-test size-matched removal is a different experiment and cannot be relabeled as such.
3. **DLKcat has actual training source code and archived inputs, but cannot meet this task's requirements without adaptation.** An adapter must standardize IDs, training-only vocabularies and OOV handling, validation-based model selection, and a final test evaluation. CPU execution is available, but time and memory for full training have not been verified.
4. **UniKP has actual encoding and ExtraTrees training code and SMILES Transformer weights, but currently lacks ProtT5 weights and transformers.** Other representations or models must not be substituted. A unified data adapter has not yet been implemented.
5. **The data support exact-sequence and substrate constraints, but not complete, genuine campaign/homology constraints.** The selected multi-constraint rules must be declared in configuration and results; historical proxy rules must not be presented as experimental evidence.

## Data and reconstruction checks performed

- `data/processed/dlkcat/dlkcat_argus.csv`: 16,838 × 34; train 13,470, val 1,684, test 1,684.
- SHA256: `51e82a63460f07b070edd3d3d304d77f8e5b61a8ae8a5b6e20345a6bd47c4b81`.
- All units are `s^(-1)`. The retained set has no zero, negative, or missing labels. The maximum error in `log10_label_value` relative to direct log10 is approximately 5e-9, because historical preprocessing retained eight decimal places.
- The original JSON has 17,010 records, including six zero values, no negative values, and 166 records with multicomponent SMILES. The disclosed filtering procedure leaves 16,838 records.
- The legacy NumPy shuffle with seed=1234 in `scripts/prepare_dlkcat_dataset.py` reconstructs current IDs, original_index, sequences, SMILES, and splits record by record. Label differences are limited to floating-point parsing/rounding, with a maximum of approximately 2.84e-14.
- `DeeplearningApproach/Data/input.zip` exists and contains 16,838 regression labels. Their log2 values match the order of the current raw values. This does not prove that every archived feature matches the current sequences.
- The core fields of `Kcat_combination_0918.json` and `...wildtype_mutant.json` differ in the sequences of **two records**. Original preprocessing uses the former, whereas Argus uses the latter. Archived features cannot be reused without checking IDs and sequences.
- Current normalization, which removes whitespace and converts to uppercase, changes no sequences. There are 7,822 exact sequences, 2,672 substrates, and 395 repeated sequence–SMILES inputs; these are not necessarily duplicate record IDs.
- PMID is nonempty for 573 records, approximately 3.4%; DOI is always empty, and UniProt is nonempty for 568 records. pH, temperature, and method fields are empty. Neither `assay_unknown` nor a single label pipeline constitutes a genuine constraint.
- The SABIO enrichment matching key includes the label value. Recovered metadata and the derived `database_source`/`campaign_id` are used as Ridge features. This is a potentially label-related construction pathway that must be distinguished from biochemical-input models; it cannot be described as prediction from sequence and structure alone. No direct Ridge fitting to test labels was found. Its existing structure is not changed here.

## Existing functionality, reuse, and differences

| Location | Existing functionality | Reuse assessment / required additions |
|---|---|---|
| `scripts/prepare_dlkcat_dataset.py` | IDs, filtering, log10, reconstructed split, SABIO enrichment | Retain; the new entry point must strictly validate finite positive values and units without silent filtering |
| `argus_experiments/downstream.py` | Mean, group mean, Hashed Ridge; four historical two-partition conditions | Reuse `HashedRidgeRegressor`, keeping alpha=3 and 2^15 features; save new results separately |
| `argus_experiments/repair.py` | Group/component repair, seed=42 | Reuse component construction; add three-partition allocation rather than randomly extracting validation records from training |
| `argus/core/policy_verification.py` | Explicit policies, independent verification against original CSVs, missing-evidence status | Verify train–val, train–test, and val–test for every enabled rule |
| `argus/core/repair_reaudit.py` | Reverification after repaired results are saved | Reuse independent policy verification; this experiment runs no LLM and does not claim all-rule audit cleanliness |
| `argus_experiments/fixed_test_control.py` | Fixed test set, removal of exposed training records, equal-size random removal | Retain as a historical supplement; this differs from Matched Random repartitioning of the full retained dataset |
| `data/raw/dlkcat/github/DLKcat/.../Code/model/run_model.py` | Original GNN + attention CNN + regression head, Adam | Actual model; requires imports without side effects, unified splits, training-only vocabularies, and validation-only checkpoint selection |
| `data/raw/unikp/github/UniKP/UniKP_Kcat.py` | Frozen ProtT5 + SMILES Transformer + ExtraTrees | Actual method; requires adaptation of paths, cuda:1, truncation logging, ID-based caches, unified splits, and random seeds |

### Actual definitions of historical protocols

- `official_random`: a reconstructed split, **not proven equivalent to the original paper's actual experiment**. The historical script name overstates its provenance; new reports use reconstructed random.
- `sequence_cluster_repaired`: grouped by `sequence_cluster`, which is a prefix of raw-sequence SHA1 and **not a homology cluster**.
- `campaign_repaired`: PMID+EC when PMID is available, otherwise source+EC+organism. The latter is a proxy; the former also does not guarantee a single experimental campaign, and a PMID string may aggregate multiple papers.
- `multi_constraint_repaired`: connected components of sequence_cluster + campaign_id only; it **does not include** substrate identity, structural similarity, or actual homology clusters.
- `_informative_fields` may silently skip unsupported or constant rules. The new entry point must reject unsupported rules rather than allowing zero residuals to conceal unexecuted constraints.
- Historical `leakage_summary` concerns only train–test and includes at most three matches of each type per test record; it is not the total number of cross-partition relations.
- Historical `_label_shift` accepts only `log_kcat`; the current field is `log10_label_value`, so direct reuse would incorrectly report zero. New diagnostics must bind the target field explicitly.

### Feasibility preflight for the new multi-constraint protocol

To avoid assuming campaign metadata, the proposed default constraints are **normalized exact sequence identity + exact RDKit canonical isomeric SMILES identity**, using Argus connected components. This is an **explicitly new protocol definition**, not an unchanged reproduction of historical sequence+campaign proxies. Exact substrate identity is not a structural-similarity threshold.

- Historical sequence+campaign proxies: 3,112 components, maximum size 161.
- Sequence+canonical substrate: 334 components, maximum size **15,448 records (91.75%)**.
- The largest component exceeds the target training size of 13,470, so **80/10/10 is infeasible**. Retain all records, report actual proportions and deviations, and use a size-matched Matched Random control. Do not delete the large component or silently revert to historical proxy rules.
- Actual sequence-similarity clusters, structural-similarity thresholds, and genuine campaign constraints are NA/disabled by default, with reasons recorded individually. Molecular-fingerprint similarity may be calculated descriptively; it is not automatically a leakage criterion.

## Historical results and reproducibility risks

Ridge values in `outputs/downstream/dlkcat/downstream_metrics.csv` are: historical random RMSE 0.937632 and R² 0.600119; sequence repaired 1.200974 / 0.052409; multi repaired 1.211686 / 0.135712. These are quoted file values, not results rerun in this audit.

The historical random test-target mean is 0.578118, whereas the 2026-10-22 fixed-test report and current data checks give approximately 0.569281. This indicates that historical test membership/data versions need reconciliation. Historical downstream reports have no data hashes and cannot reconstruct those inputs. Old metrics cannot be inserted into the new matrix or attributed to leakage.

`outputs/engineering/20261022_reliability_round1/dlkcat_fixed_test_control/report.json` records 30 actual fits with seeds=[11,29,47], training exposure including val, and no training of the original DLKcat neural model. These must remain separate from the new split seeds=[11,22,33,44,55] and training seeds=[101,202,303].

The historical runner overwrites default outputs and rewrites case-study artifacts. The new runner must accept only new directories and preserve logs even after failure.

## Models and environment

The inspected interpreter `/workspace/user/anaconda3/envs/all/bin/python` uses Python 3.12.2 and can import numpy/pandas/scipy/sklearn/RDKit/PyTorch/pydantic. Versions include PyTorch 2.2.2, sklearn 1.3.0, and scipy 1.12.0; CUDA=False and MPS=False. `transformers` and pytest are unavailable, so necessary initial tests can use standard-library unittest. System Python and desktop-bundled Python are not established training environments.

Original DLKcat code builds discrete vocabularies on all data, creating transductive vocabulary exposure, which is not equivalent to label leakage but violates this task's training-only preprocessing requirement. A training vocabulary plus unknown tokens is required. The original target uses log2, converted to log10 for evaluation; the new implementation must distinguish training and evaluation scales. The original procedure evaluates test data each epoch and saves the final epoch, so it cannot provide the required validation-only model selection. The actual model can be trained from random initialization without downloading predictor weights; published trained weights must not be directly evaluated under new protocols on overlapping data.

UniKP uses ProtT5-XL-U50 protein representations: sequences longer than 1,000 retain the first and last 500 residues, UZOB is mapped to X, and mean pooling is applied. Molecular representations use a SMILES Transformer with 220 tokens, retaining the first and last 109 when overlength. Concatenated features feed ExtraTreesRegressor. Upstream code does not fix all RNGs. Encoders remain frozen and regressors are retrained; published kcat regression weights are unnecessary and may have seen current test labels. `trfm_12_23000.pkl` and `vocab.pkl` are available, but the project lacks a ProtT5 model/tokenizer or verifiable record-ID-linked feature caches. `Km_test_11722.pkl` cannot serve as current kcat encodings. Weight provenance is described in the local UniKP README. No large model was downloaded.

## Implementation order and expected additions

1. This report plus rerunnable audit JSON, preserving original-file SHA256 values.
2. Separate configuration, three-partition splits, Matched Random, diagnostics, runner, and tests under `experiments/downstream_evaluation/`, without modifying Argus core auditing or historical entry points.
3. Save IDs, original_index, split seed, and provenance for every split. Reinvoke independent verification for all enabled constraints; missing metrics must include reasons for NA.
4. Construct Matched Random using the retained multi-constraint dataset and label-bin counts in each partition, and report matching errors. Labels used for matching are solely part of a prespecified benchmark design and are not passed into model training/selection. Do not select better-performing splits or claim OOD has been eliminated.
5. After automated tests and all split checks pass, first run Ridge with fixed hyperparameters, keeping validation separate and saving record-level predictions and models. Separate historical and new results by directory.
6. Before deciding the full DLKcat matrix, complete adaptation of the actual architecture, OOV/feature and ID consistency tests, and CPU timing. Adapt UniKP only after ProtT5 artifacts and usable dependencies are explicitly available. Mark all unexecuted experiments pending/blocked.
7. Aggregate training randomness within each split first, then estimate uncertainty across independent splits. Do not create spurious confidence intervals without independent repetitions. Different test records across protocols preclude causal interpretation; cross-architecture conclusions require actual results from both models.

## Access and scope

Both the macOS notes alias and the fallback documented in AGENTS were checked; neither exact target exists. Parent directories and other projects were not accessed. The supplied user task and existing code therefore define the requirements. Notes and `1_paper/` were unchanged. These are local-file checks, not claims of online verification of current upstream versions or all experiments in the paper.
