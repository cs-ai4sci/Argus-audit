# Audit command parameters

Run from the repository root. Outputs must use fresh paths. For the paper-specific deterministic
workflows, use the archived experiment configuration instead of substituting generic CLI defaults.

| Option | Purpose and allowed values |
|---|---|
| `--dataset`, `-d` | Required path to an existing CSV input. |
| `--config`, `-c` | Existing YAML mapping; defaults to `config/default.yaml`. |
| `--output`, `-o` | Optional additional JSON report; must not exist or conflict with reserved run files. |
| `--run-dir` | New directory for report and manifest. If omitted, a timestamped directory is generated under `outputs/runs/`. |
| `--name`, `-n` | Optional benchmark display name, a string. |
| `--phase`, `-p` | Omit for the complete pipeline; `1` is schema analysis, `2` adds entity reconstruction. |
| `--no-llm` | Disable model construction and model calls. This does not claim all optional tools are available. |
| `--mode` | `pipeline` (default), `deterministic`, `single`, `structured_single`, or `full_argus`. `deterministic` disables model construction and calls even without `--no-llm`. The latter three are agent-loop modes. |
| `--question` | Audit question string; required for an agent-loop mode. Agent-loop modes cannot combine with `--no-llm` or `--phase`. |
| `--artifact` | Repeatable `ID=PATH`, with a unique nonempty ID and an existing file. |
| `--policy` | Existing JSON conforming to `argus.models.policy.AuditPolicy`, bound to original CSV columns. |
| `--repair` | Materialize alternatives and re-audit. Requires an explicit policy, a full audit and independently confirmed prohibited dependency. |
| `--repair-strategy` | Repeatable, unique strategy name: `policy-key`, `sequence-cluster`, `enzyme-family`, `paper-level`, `campaign-level`, or `assay-aware`. `policy-key` requires `exact_key_exclusivity`. When omitted for explicit repair/re-audit, the default is `policy-key` for exact-key exclusivity, `sequence-cluster` for sequence-identity exclusivity, and no candidate strategy for required-field readiness. |
| `--seed` | Integer seed written to `audit.random_seed` and used for requested repair allocation; not a predictor training seed. If omitted, the explicit repair/re-audit call uses 42. |
| `--verbose`, `-v` | Enable diagnostic logging. |

The defaults in `config/default.yaml` describe the generic pipeline; they do not replace the
policy-dependent defaults of the explicit `--repair` action. In particular, its legacy
`audit.repair_strategies` list is not the default list used by that action. Explicit repair uses
a requested test fraction of 0.2; `run_audit.py` does not expose a command-line option to change it.

The default provider is `mock`. The client factory also recognizes `anthropic`, `openai` and
`deepseek`; unrecognized provider strings currently fall back to the mock client, so check the
run manifest instead of assuming a misspelled provider invoked a real model. Authentic
model-backed use needs a private configuration and the provider's applicable credentials and
model settings. No live credentials are distributed, and live-provider execution has not been
verified as part of the paper's deterministic release checks.

## Explicit audit policy

`--policy` supplies JSON matching `argus.models.policy.AuditPolicy`; unknown JSON keys are rejected.
The required fields are `policy_id`, `generalization_target`, `policy_source`, `criterion`, and
`columns`. Identifiers, the target and source descriptions, and column names must be nonempty.
Columns must be unique and refer to the original supplied CSV.

| Field | Purpose, allowed values and default |
|---|---|
| `criterion` | `exact_key_exclusivity`, `sequence_identity_exclusivity`, or `required_fields`; required. |
| `columns` | Nonempty list of original column names defining the key, sequence or required fields; required. For sequence identity, exactly one sequence column is required. A split column cannot be an exclusivity key. |
| `version` | Policy format label as a string; default `"1"`. |
| `source_locations` | List of supporting source-location strings; default `[]`. |
| `split_column` | Original split-membership column; default `"split"`. |
| `train_values` | Nonempty list of exposure-set labels; default `["train"]`. |
| `test_values` | Nonempty list of evaluation-set labels; default `["test"]`. |
| `ignored_split_values` | Labels excluded from the policy's evaluation boundary; default `["val"]`. Labels must be nonblank and the three label sets must be disjoint. |
| `normalization` | `none` (default), `protein_sequence`, or `doi`. Sequence identity accepts `none` or `protein_sequence`; required-field readiness requires `none`. |
| `identity_threshold` | Sequence-identity fraction in `(0, 1]`; default 0.7. |
| `coverage_threshold` | Sequence-coverage fraction in `(0, 1]`; default 0.8. |
| `max_pair_comparisons` | Positive integer bounding sequence comparisons; default 100000. |
| `unknown_values` | Strings recognized as missing values; default `["", "nan", "none", "null", "unknown", "source_unknown", "assay_unknown"]`. |
| `allowed_overlap_description` | Optional explanation of permitted overlap; default empty string. |

The policy's exposure boundary must match the intended experiment. For example, the default
ignores validation records; it does not automatically reproduce a paper audit that counts
training and validation together as development exposure.

## Release verification scripts

These commands run from the repository root and do not train neural predictors.

| Script | Parameters |
|---|---|
| `scripts/verify_release_integrity.py` | Required `--archive PATH` points to the unpacked archive. Optional `--output PATH` saves its JSON report; otherwise the report is printed. |
| `scripts/reproduce_prediction_metrics.py` | Required `--archive PATH` and `--output PATH`. Output must be outside the archive. Optional `--scoring-code PATH` defaults to `experiments/cluster_unseen_prediction` relative to the repository. |
| `scripts/verify_construction_results.py` | Optional `--archive-root PATH` defaults to the sibling `archive/` directory; `--validation-dir PATH` defaults to the sibling `validation/` directory. Writes comparison reports and exits 1 on any failed comparison. |

See `reproduction.md` for the scope of the numerical checks and known discrepancies. The generic
YAML options in `config/default.yaml` include historical/backend settings whose complete
per-mode applicability is not yet documented. Do not treat the presence of a key as proof that
every execution mode uses it.

The full parameter documentation for all historical neural training adapters is still pending;
these scripts are preserved for provenance and must not be described as fully portable training
entry points before the missing assets, paths and environments are resolved.

