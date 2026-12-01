# DLKcat real-model adapter

This stage implements the original local DLKcat architecture and performs bounded smoke training. It does **not** complete the downstream neural-model performance matrix. Stage outputs live in `outputs/downstream_evaluation/dlkcat_phase4_20261031/`; older Ridge reports remain a historical snapshot.

`dlkcat_adapter.py` imports the local upstream `run_model.py` and `preprocess_all.py`, retaining its molecular WL fingerprints, hydrogen-added molecular graphs, protein ngrams, GNN, attention CNN, regression head, batch-size-one Adam and log2 training objective. Reported regression metrics convert predictions linearly to log10 with `log10(2)`; they do not exponentiate potentially extreme predictions.

The adapter changes data and training lifecycle as required:

- Learn atom, bond, WL edge/fingerprint and protein word dictionaries from training inputs only. Validation/test transform cannot add dictionary entries. Encoder fitting accepts only record ID, sequence and SMILES.
- Reserve index 0 for unknown words/fingerprints with a fixed zero embedding. This is an explicit OOV adaptation absent from the original whole-dataset vocabulary workflow. It can affect generalization and must be reported in comparisons. Full-record OOV rates are saved; unknown values are never silently discarded.
- Load inputs from the immutable Argus CSV, keeping raw IDs and original indices, rather than blindly reusing the upstream feature archive with two sequence mismatches.
- Call the original forward method directly, avoiding its target-requiring `__call__`. Select the minimum-validation-RMSE checkpoint; evaluate test labels only after selection. No early stopping or test-driven parameter tuning.
- Save source hashes, a copy of the adapter source for new runs, exact environment, both seed types, selected record IDs, per-record OOV counts, epoch history, encoder, selected checkpoint and test predictions. Existing output directories fail explicitly; failures preserve logs.

The main configuration uses radius=2, ngram=3, dim=20, three GNN/CNN/output layers, window=11, Adam lr=0.001, weight decay=1e-6, learning-rate decay ×0.5 at each 10th epoch, and 50 epochs. This is a configuration present in the local upstream hyperparameter outputs, not a claim that it was the unique original paper configuration. The smoke configuration changes only epochs=2; architecture is unchanged. Default device=auto chooses CUDA when available, otherwise CPU; current validation covers CPU only. Requesting unavailable CUDA raises an error. No GPU speed or cross-device numerical parity has been established.

From `2_project/`:

```bash
export ARGUS_EVAL_PYTHON=/workspace/user/anaconda3/envs/all/bin/python

# All old and new contract tests
"$ARGUS_EVAL_PYTHON" -m unittest \
  experiments.downstream_evaluation.test_pipeline \
  experiments.downstream_evaluation.test_dlkcat -v

# Full-record feature verification (four protocols at split seed 11; no neural training)
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/dlkcat_preflight.py \
  --prepared-dir outputs/downstream_evaluation/validated_20261031_v1 \
  --output-dir outputs/downstream_evaluation/dlkcat_preflight_NEW \
  --split-seed 11

# Real architecture, 32 train / 8 validation / 8 test, two epochs; smoke results only
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/dlkcat_adapter.py \
  --prepared-dir outputs/downstream_evaluation/validated_20261031_v1 \
  --output-dir outputs/downstream_evaluation/dlkcat_smoke_NEW \
  --protocol random --split-seed 11 --training-seed 101 \
  --config experiments/downstream_evaluation/configs/dlkcat_smoke.json --smoke

# Formal single-run command: full train/val/test records, 50 epochs.
# This is an execution recipe, NOT a claim that this run was executed.
"$ARGUS_EVAL_PYTHON" experiments/downstream_evaluation/dlkcat_adapter.py \
  --prepared-dir outputs/downstream_evaluation/validated_20261031_v1 \
  --output-dir outputs/downstream_evaluation/dlkcat_full_random_11_101_NEW \
  --protocol random --split-seed 11 --training-seed 101 \
  --config experiments/downstream_evaluation/configs/dlkcat.json
```

For the formal target matrix, repeat the last command with each of four protocols, split seeds [11,22,33,44,55] and training seeds [101,202,303], each in a distinct output directory (60 fits). The extra reconstructed Random seed 1234 is a reference and must be excluded from five-split means. All models must consume the same prepared CSVs. On another machine the current manifests contain local absolute paths: rerun the existing `prepare` phase against byte-identical source data on that machine, and verify record-ID assignments instead of trusting stale paths.

Checkpoint restoration (trusted local artifacts only):

```python
from experiments.downstream_evaluation.dlkcat_adapter import load_trained_run, predict
encoder, model = load_trained_run('outputs/downstream_evaluation/dlkcat_smoke_NEW')
# Inputs have no labels and must preserve requested ID order.
x, oov = encoder.transform(frame[['record_id', 'sequence', 'substrate_smiles']])
y_pred_log10 = predict(model, x)
```

Tests check exact forward parity with the original implementation given identical weights, exact upstream feature-function parity, frozen vocabulary/OOV behavior, ID-preserving predictions, source absence errors, same-seed reproducibility and minimum-validation-checkpoint selection. An end-to-end test replaces **only test labels** and proves model weights, selected epoch and predictions remain unchanged. It also verifies checkpoint restoration and refusal to overwrite results. Synthetic fixtures used in tests are never reported as scientific experimental results.
