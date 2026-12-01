# Argus audit/performance analysis

This stage consumes the 12 completed DLKcat core runs (split seeds 11/22/33, training seed 101), reuses Argus `AuditPolicy`/`verify_policy`, and links deterministic audit observations to saved predictions. It never trains a predictor, selects another checkpoint, changes a split, or edits manuscript content.

Run from `2_project` with the tested scientific interpreter:

```bash
/workspace/user/anaconda3/envs/all/bin/python -m unittest discover -s experiments/audit_performance_analysis -p test_analysis.py -v
/workspace/user/anaconda3/envs/all/bin/python experiments/audit_performance_analysis/run_analysis.py \
  --config experiments/audit_performance_analysis/configs/core_v1.json \
  --output-dir outputs/audit_performance_analysis/NEW_DIRECTORY
```

A new exclusive output directory is required. Inputs, result IDs/labels/seed/metrics and split hashes must match. Failed instances retain logs and are excluded from integration; other valid instances continue, and the manifest reports failures explicitly. All published numerical claims must use actual completed instances, not expected counts.

The reusable tool implementation is `argus/tools/benchmark_reliability.py`. It measures affected evaluation records separately from cross-side relation-pair counts. Three exact relations are checked on train–test, train–validation and validation–test; each call records an independent Argus policy verification, source hash and witness rows. Record-level results link evidence IDs and matching training-record examples to predictions. Exposure is not automatically a scientific policy violation.

EC JSD uses base-2 Jensen–Shannon divergence (squared SciPy distance), conditional on resolved annotation at each level. Missing/unresolved coverage is reported, not counted as a new EC class. Full ECs come from the original dataset's `ECNumber`, not new LLM annotation. Canonical isomeric SMILES are rechecked, without salt/tautomer merging. Target shifts are measured in log10(kcat in s^-1); SD uses ddof=0 for empirical-distribution comparison.

Maximum sequence identity is optional and explicitly not computed in v1: existing global alignment is pairwise, no exhaustive maximum-identity cache was found, and local MMseqs2/CD-HIT executables were not available. No k-mer, embedding or cluster statistic is substituted. NA columns retain explicit reasons. This does not change the agreed complete-sequence/complete-substrate identity target.

Spearman correlations are exploratory, with valid n and missing/constant reasons, no p-values or regression. Twelve instances are dependent, protocol-confounded measurements, not independent datasets. Multi-constraint has the same training records and training trajectory across these split seeds. Extra initialization repeats are not mixed into the core. Three-seed comparisons do not establish causal effects or population confidence intervals.

The run records deterministic Argus tool execution; it is not a new LLM/multi-agent run and cannot by itself establish multi-agent superiority. The plan was accepted after initial outcomes were visible, not prospectively registered before seeing any model results.
