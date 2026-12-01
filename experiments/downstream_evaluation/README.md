# Argus downstream evaluation (staged implementation)

The user-confirmed generalization target is unseen complete protein sequences and unseen complete substrates, using the exact normalized-sequence and canonical isomeric-SMILES identities defined below. New protein families, homology-disjoint evaluation and new chemical scaffolds are outside the planned scientific scope. Do not add those protocols merely to expand this study. Reduced repetition plans must be documented separately from the original 60-job matrix, retain completed results, and distinguish split variation from initialization variation.

On 2026-11-01 the user selected a reduced core plan: four protocols × split seeds [11, 22, 33] × training seed [101] = 12 core runs. Completed extra runs and already-running extra children are retained as supplementary results. They must not be silently mixed into the balanced 12-run core summary. The original 60-job manifest remains historical provenance, not the current execution target. `parallel_control.json.selected_runs` limits new launches; `matrix_status.json.selected_plan` reports core versus supplementary counts, with terminal state `completed_selected_plan`. Excluded pending jobs are not failed or completed. Under Multi-constraint the 15,448-record giant training component is identical across the saved split seeds: seed variation is in validation/test allocation, not a full redraw of training records. These runs do not independently estimate initialization variability or population uncertainty.

Read [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md) first. This version implements and runs the four three-way protocols and the **unchanged existing Hashed Ridge diagnostic**. The real DLKcat adapter includes full-record feature checks and smoke training; see [DLKCAT.md](DLKCAT.md). On 2026-11-01 the formal 60-run DLKcat CUDA queue was launched on `anonymous@192.0.2.1`, using the isolated release `/workspace/user/Argus/downstream_release_20261031_v1` and environment `/workspace/user/Argus/.venvs/downstream-cu128`. This is a launch record, not a claim of completed formal results; consult the release's `outputs/downstream_evaluation/cuda_formal_20261031_v1/matrix_status.json` for live status. The local CPU run remains paused. UniKP remains blocked. Never treat Ridge or smoke results as formal DLKcat/UniKP results. No historical result, source dataset, core auditing code or manuscript is modified.

Run commands from `2_project/`. The tested interpreter is `/workspace/user/anaconda3/envs/all/bin/python` (CPU only; see saved environment JSON). `pytest` is unnecessary for the new tests. On another machine use Python 3.12 with the versions in the delivered environment JSON. In particular sklearn 1.3 with SciPy 1.14+ is incompatible with the unchanged Ridge solver's `tol`/`atol` interface; use the tested SciPy 1.12.0. The emitted deprecation warnings are retained in execution logs.

```bash
cd /workspace/argus/2_project
export ARGUS_EVAL_PYTHON=/workspace/user/anaconda3/envs/all/bin/python

# Phase 1: new JSON filename required; read-only inspection of raw and processed inputs
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/audit_repository.py \
  --output outputs/downstream_evaluation/repository_audit_new.json

# Tests: includes real Argus verification and a small real Ridge fit; synthetic fixtures are tests only
"$ARGUS_EVAL_PYTHON" -m unittest experiments.downstream_evaluation.test_pipeline -v

# Phase 2: NEW directory required, never an existing run
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/run_experiment.py prepare \
  --config experiments/downstream_evaluation/configs/experiment.json \
  --output-dir outputs/downstream_evaluation/reproduction_new

# Phase 3: consumes the already validated immutable CSVs; refuses a second ridge run
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/run_experiment.py ridge \
  --output-dir outputs/downstream_evaluation/reproduction_new

# Four figures (PDF/PNG), captions, tables, constraint counts and Markdown report
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/report_results.py \
  --run-dir outputs/downstream_evaluation/reproduction_new
```

The actual delivered run is `outputs/downstream_evaluation/validated_20261031_v1/`. The machine-readable Phase 1 audit and test log are in `outputs/downstream_evaluation/phase1_20261031/`. The staged report and figures are in the run's `paper_ready_partial/`. Each full saved split includes the original record IDs, raw indices, original inputs and metadata, assigned side, protocol and split seed. Approximately 465 MB is needed for the 21 full CSV splits plus diagnostics; these are actual 16,838-row data, not sampled experiments.

## Definitions and important differences from historical results

- Random uses the public legacy NumPy shuffle. Seed 1234 exactly reconstructs current CSV assignment; it is an additional reference, not included in five-split averages and never claimed as the original paper's actual official split. Seeds 11/22/33/44/55 are independent random split draws.
- Sequence-disjoint uses whitespace-removed, uppercase exact protein sequences; it is not homology disjoint. Components never cross any of the three boundaries.
- Multi-constraint explicitly enables exact normalized sequence and canonical isomeric SMILES identity. It reuses Argus's connected-component construction and adds label-independent three-way size assignment. It differs from the legacy sequence+campaign proxy condition. No assumed campaign metadata or structural similarity threshold is introduced. Adding unsupported rules raises an error. A 15,448-record component makes 80/10/10 impossible; actual sizes are 15,448/695/695 with no deletion or unassigned records. Constraints are independently verified by existing Argus `verify_policy` reading each saved CSV on all three boundaries.
- Matched Random randomizes the same retained records, matching reference per-side sample counts and label-bin counts exactly (width 0.5 log10 kcat); within-bin Wasserstein errors are recorded. It preserves random scientific dependencies; it does not equalize OOD difficulty. Reference labels are used only for predeclared split construction, not model fitting/selection. This is distinct from the older fixed-test random-deletion control.

All label metrics are log10(s⁻¹). Fixed Hashed Ridge fits train only; val is evaluated but not used to tune its unchanged alpha=3 and 32768 features. The class itself retains internal random_state=0 and metadata features, including campaign/database_source derived partly through label-matched provenance enrichment. Those features make this a diagnostic, not a sequence–structure prediction model. Requested training seeds 101/202/303 remain in config; one deterministic fit is executed per split, labeled training_seed=101, and no artificial repeat is counted.

The original DLKcat code uses log2 training labels and whole-dataset vocabularies, and evaluates test every epoch; the new adapter retains the architecture while using train-only vocabularies with OOV handling and validation-only checkpoint selection. Its bundled archive has two sequence differences relative to the current source JSON, requiring ID validation rather than blind feature reuse. UniKP requires frozen ProtT5 plus the bundled SMILES Transformer followed by a freshly trained ExtraTrees model. Missing ProtT5 weights/tokenizer and transformers are explicit preflight blockers. `require_unikp_assets` checks file availability only, never authenticates weights merely by filename. No giant model was downloaded and no alternate model was substituted.

## Output and statistics

`parallel_control.json` also accepts `priority_runs`, an ordered list of run names such as `matched_random_11_101`. Only pending jobs are reordered; completed and running jobs are retained. The first preview prioritizes all four protocols at split seed 11 and training seed 101. When replacing an existing **parallel** supervisor, stop and retire that supervisor before starting the replacement so its exclusive lock is released; keep training children alive for adoption. Archive failed launch logs rather than overwriting them.

On 2026-11-01, after ComfyUI was stopped at the user's request, the same formal matrix was handed from `run_cuda_matrix.py` to `run_cuda_parallel.py`. Completed jobs are independently reverified and retained; the existing training child is adopted without restarting. No adapter, data split, seed, optimizer or batch size is changed. The previous supervisor must be stopped before handoff and retired after successful adoption. The new supervisor takes an exclusive file lock and preserves the serial status snapshot. `parallel_control.json` in the matrix directory controls concurrency (1–8 workers); decreasing the limit lets existing jobs finish. A training or verification failure stops new launches while existing children finish. Read `active_runs` (plural) for current concurrent jobs. CPU-only scheduler integration tests cover adoption, completed-result preservation and stopping launches after failure; these fixtures are not scientific model results.

- `manifest.json`, `config.json`, `environment.json`: input hashes, exact seeds, definitions and environment.
- `splits/*_diagnostics.{json,csv}`: full numeric/categorical distributions, all exact dependency boundaries, sample retention, coverage, label shift and explicit NA reasons. JSON also contains raw Argus policy re-audits and before/after rule counts; `paper_ready_partial/constraint_reaudit.csv` exports those rules.
- `hashed_ridge/*_predictions.csv`, `*_model.pkl`, `*_result.json`: one-to-one test records, predictions, metrics and serialized models per fit. Only load pickle files from trusted runs.
- `hashed_ridge/per_run_metrics.csv`: full precision per-fit results, IDs via predictions and test-ID signatures.
- `hashed_ridge/table2_performance.csv`: mean, sample SD and conditional Student-t 95% CI over five split seeds. Training repeats are not independent split draws. Historical numbers and seed 1234 reference remain separate.
- `paper_ready_partial/`: real Ridge-only performance figures and diagnostics; table3 explicitly states ranking not evaluated. Captions describe differing test sets and error bars. No DLKcat or UniKP data points are invented.
- Failures retain `failure.log` in the new run directory; split tampering or existing output directories fail explicitly. Reports/figures also require a new subdirectory.

A zero residual is scoped to the two declared exact rules only. No causal leakage effect, full similarity audit, cross-model ranking or manuscript-ready cross-architecture scientific conclusion is claimed. There is no paired record-level statistical test across different protocol test sets. Protocol comparisons require interpreting the changed sample counts and label distributions.
