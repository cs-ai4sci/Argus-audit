# Reproduction status and workflows

Run commands from the source repository root. Keep archived observations read-only and write
new results to separate directories. The source package contains the synthetic example but
no companion result/data archive. The selected companion `Argus-paper-data.zip`
and fixed source ZIP share [Zenodo DOI 10.5281/zenodo.24685179](https://doi.org/10.5281/zenodo.24685179).
This DOI was reserved at package preparation. Consult the
[record page](https://zenodo.org/records/24685179) for current publication status
and file access. The data ZIP's
[file URL](https://zenodo.org/records/24685179/files/Argus-paper-data.zip?download=1)
becomes public after publication. Neither the reserved identifier nor the planned
file URL alone establishes a verified public download.

Use the [figure checklist](figures_and_data.md) and [data access guide](data_access.md)
to identify the relevant upstream sources, selected-archive files and deliberate omissions
before choosing a workflow. A listed relative path is not a public download URL.

## 1. Source-only execution

After installing the dependencies as described in [README.md](../README.md):

```text
python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv --no-llm --run-dir outputs/example
```

Use a new run directory. Expected structural properties are in
[examples/expected_smoke_summary.json](../examples/expected_smoke_summary.json): 403 records,
17 fields, completed execution and intentionally incomplete rule coverage. The command
creates `report.json` and `manifest.json`. It makes no LLM calls and requires no LLM API key.
Optional chemistry and sequence libraries can affect detector counts.

## 2. Selected companion archive: fixed-prediction checks

Place the selected data archive beside the source checkout as `../archive/`. The source
checkout itself may be named `Argus` or another name. The following command recomputes
metrics from archived per-record predictions and defined test memberships:

```text
python scripts/verify_cluster_prediction_release.py --archive ../archive --output ../validation/cluster
```

The output directory must be new and outside the archive. Inspect its `verification.json`;
`passed` reports the comparison outcome. This checks five predictors across three fitted seeds
on the CatPred common test set and its cluster-unseen subsets. It does not fit predictors,
verify all DLKcat inputs, or reconstruct every construction experiment.

The selected archive's `EXTERNAL_ASSETS.md` and `EXCLUDED_ASSETS.csv` identify deliberately
omitted assets. Its presence does not imply that all historical workflows can run from it.
The generic `verify_release.py`, `reproduce_prediction_metrics.py` and construction checks
below require more than this selected archive supplies.

### Original selected-bundle scope check

`scripts/verify_publication_candidate.py` checks the original publication-candidate bundle,
whose parent directory must contain children named literally `github/` and `archive/`, each
with its own manifest and checksums. It also checks registered omissions, input/result
references and version consistency. It does not verify metrics or approve redistribution.

For that original bundle, run from its `github/` directory:

```text
python scripts/verify_publication_candidate.py --root .. --output ../validation/scope.json
```

This command is not a source-only checkout test. A checkout named `Argus/` next to `archive/`
does not satisfy its hard-coded `github/` directory requirement. Do not apply the command to
that layout or present the original bundle's verification as verification of modified files.

## 3. Legacy workflows requiring the complete archive

The commands in this section are retained for provenance. They require the complete private
archive and its frozen inputs, some of which were intentionally excluded from the selected
archive. They are not the quick start for this GitHub source package. The complete archive is
not cleared for unrestricted redistribution.

With the complete archive available, the combined verification entry point is:

```text
python scripts/verify_release.py --archive ../archive --output ../validation/full_archive_check
```

The output directory must be new and outside both source and archive directories. The
workflow checks integrity, fixed predictions, corrected construction statistics, exactly two
known historical discrepancies and the no-LLM example. It does not train neural models or
edit the manuscript. An unexpected discrepancy remains a failure.

Individual checks are:

```text
python scripts/verify_release_integrity.py --archive ../archive
python scripts/reproduce_prediction_metrics.py --archive ../archive --output ../validation/prediction_recomputed
python scripts/verify_construction_results.py --archive-root ../archive --validation-dir ../validation/construction_recomputed
```

The full prediction check reconstructs the three-seed cluster-bootstrap statistics and the
twelve neural DLKcat protocol runs from fixed predictions. Construction verification counts
records and subsets, computes true medians and checks diagnostic statistics. Neither workflow
refits shortcut predictors or reconstructs random-cohort memberships.

### Construction corrections

The historical construction summary has two documented failures among 116 checks: CatPred Km
records/subset median is **7.5**, rather than 7, and unique variants/subset median is **6.5**,
rather than 6. The corrected summary is derived from retained subset cards. The builder
retains fractional medians in CSV and LaTeX; historical summary values remain unchanged.

With the required complete inputs, check the corrected summary explicitly:

```text
python scripts/verify_construction_results.py --archive-root ../archive --summary-file ../archive/corrections/20261130/construction_summary_corrected.csv --validation-dir ../validation/construction_corrected
```

Use the corrected summary for future tables and read
[release_corrections.md](release_corrections.md) for terminology corrections. The manuscript
source outside this package has not been edited.

### Legacy hashed-ridge baseline and UniKP replays

The hashed-ridge baseline reconstruction requires its frozen standardized input:

```text
python scripts/reconstruct_dlkcat_baseline.py --project . --input ../archive/data/processed/_shared/dlkcat/paper_baseline_normalized_input.csv --expected ../archive/results/dlkcat_split_repair/paper_baseline_seed42/downstream_paper_table.csv --output ../validation/dlkcat_reconstructed
```

That reconstruction was verified with Python 3.11.5, NumPy 1.24.3, pandas 2.0.3 and
scikit-learn 1.3.0, recorded in
[environments/reconstruction_verified_versions.json](../environments/reconstruction_verified_versions.json).
New memberships, predictions and findings are reconstructions, not recovered historical output
files. The historical `official_random` identifier does not establish official split membership:
the preserved reconstruction uses a different random-number generator from the upstream split.
The hashed-ridge baseline and neural four-protocol experiment use different frozen inputs.

The separate UniKP replay reconstruction requires its canonical input tables:

```text
python scripts/reconstruct_unikp_replays.py --project . --canonical-dir ../archive/data/processed/_shared/unikp --expected-replays ../archive/results/benchmark_audits/unikp_replays_seed2026/unikp_dependency_replays.csv --expected-summary ../archive/results/benchmark_audits/unikp_replays_seed2026/unikp_dependency_summary.csv --output ../validation/unikp_reconstructed
```

The original reconstruction verified numeric fields for 25 replays and five task summaries;
153,390 record-to-replay memberships were marked as regenerated. These are recorded results
from the complete local assembly, not claims that the selected source/data package reran them.

## Historical training scripts and limitations

Original workflows are preserved under `argus_experiments/`, `scripts/` and `experiments/`.
Their legacy default input trees do not necessarily match the archive layout. Consult each
run's input hashes, source index and parameters before adapting paths.
`scripts/reproduce_all.sh` is a historical entry point, not the supported selected-archive
verification path; its paper-editing option is not part of verification.

Complete neural retraining requires upstream environments, encoders, caches, weights and
exact code revisions that have not all been recovered or executed in this local assembly.
Final figure PDFs belong to the separate archive, not this source package. Verification of
numeric sources does not establish recovery of every final publication layout script.

## Provenance and environments

Archive indexes use archive-relative paths. The anonymized English edition includes documented
text, metadata and serialized-path transformations. Scientific values are preserved, but the
transformed historical files are not uniformly byte-identical to their originals. Current
checksums verify the distributed copies and are not upstream byte-identity evidence.
Redacted historical paths are inactive provenance text, not execution instructions. Private
source-location records are excluded; see [ANONYMIZATION.md](../ANONYMIZATION.md).

An input marked `pending` or `source_path_confirmed_by_preparation_code` does not establish
an independently verified reconstruction. A published benchmark table may be the source for
this study without representing primary experimental measurements.

Use Python >=3.11 for verification scripts using `hashlib.file_digest`. Run from the repository
root to avoid shadowing by the parent workspace. A clean Python 3.14 dependency installation
attempt was blocked by network/DNS access to the package index. Clean-environment installation,
live-provider execution and full neural retraining remain unverified. Existing-environment
checks and fixed-prediction comparisons establish only their stated scopes.
