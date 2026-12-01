# Argus

**Evidence-grounded auditing of enzyme kinetic parameter prediction benchmarks.**

Argus reconstructs benchmark evidence, examines train-test dependencies, verifies findings
against explicit evaluation policies, and supports split repair and re-auditing. It helps
identify which generalization claims the available benchmark evidence can support.

This source package is an anonymized preparation of version **1.0.0.dev0**. Original
software is licensed under **GPL-3.0-only**; original prose, figures, and aggregate results
use **CC-BY-4.0** with explicit scope and third-party exceptions. See
[licensing and scope](LICENSE_STATUS.md).

Maintained source repository: [cs-ai4sci/Argus-audit](https://github.com/cs-ai4sci/Argus-audit).
This repository starts from the reviewed source snapshot; earlier development history is not included.

## Graphical abstract

[![Argus graphical abstract: benchmark evaluation in enzyme kinetics, covering protocol auditability, scientific dependencies, evaluation reliability, and condition-controlled construction.](docs/figures/graphical_abstract.png)](docs/figures/graphical_abstract.pdf)

[Download the graphical abstract (PDF)](docs/figures/graphical_abstract.pdf).

## Quick start

Use Python 3.11 or newer. Run the following commands from this directory after extracting
the source package or obtaining a checkout. The activation command below is for macOS/Linux.

```text
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv --no-llm --run-dir outputs/example
```

The example uses **403 synthetic records with 17 fields**. It requires no LLM API key and
writes `outputs/example/report.json` and `outputs/example/manifest.json`. Choose a new output
directory for each run. The expected structural summary is recorded in
[examples/expected_smoke_summary.json](examples/expected_smoke_summary.json).

The example intentionally has incomplete rule coverage. A completed run does not establish
that a dataset has no prohibited dependencies. Optional chemistry and sequence libraries can
change detector counts. Fresh-environment dependency installation has not yet been verified;
[recorded environments](environments/) distinguish local checks from historical server runs.

## Audit modes

| Mode | Behavior |
|---|---|
| `pipeline` | Fixed sequence of audit stages; model assistance depends on configuration. |
| `deterministic` or `--no-llm` | Disables LLM construction and calls for the fixed audit workflow. |
| `single`, `structured_single`, `full_argus` | Agent-loop comparison modes requiring an audit question and enabled model configuration. |

The default provider is `mock`; it is not a live model. Live-provider execution requires private
credentials and appropriate provider/model settings and was not verified by the deterministic
release checks. Keep credentials out of the repository.

Use `--policy` to supply an explicit evaluation policy. Requested split repair and re-auditing
also require an independently supported prohibited dependency. See
[command parameters](docs/parameters.md) for the interface, policy schema and runtime boundaries.

```text
python run_audit.py --help
```

## Repository contents

| Path | Contents |
|---|---|
| `argus/` | Audit pipeline, agent-loop components, evidence models and tools. |
| `argus_experiments/` | Deterministic experimental workflows and analysis modules. |
| `run_audit.py`, `config/` | Audit command and default configuration. |
| `scripts/`, `experiments/` | Reconstruction, verification, analysis and predictor adapters. |
| `tests/`, `examples/` | Tests, synthetic input and expected example structure. |
| `docs/`, `environments/` | Usage, provenance, reproduction notes and recorded environments. |
| `paper_map.csv` | Mapping from paper items to code and companion-archive artifacts. |
| `third_party/`, `LICENSES/` | Preserved third-party notices and license texts. |

## Paper results and data

The source package includes the synthetic example; **complete experimental datasets, archived
predictions, figure PDFs, pretrained encoders and model checkpoints are not bundled here**.
The fixed source snapshot and selected companion `Argus-paper-data.zip` share one
Zenodo record: [10.5281/zenodo.24685179](https://doi.org/10.5281/zenodo.24685179).
The record contains `Argus-source-code.zip`, `Argus-paper-data.zip`, and a unified
`README.md`; the source and data remain separate files within that one record.
This DOI was reserved at package preparation. Consult the
[record page](https://zenodo.org/records/24685179) for current publication status
and access. After publication, the data ZIP is available from its
[file URL](https://zenodo.org/records/24685179/files/Argus-paper-data.zip?download=1).
A reserved DOI or planned file URL alone does not establish a verified public download.

Start with the [figure-to-data checklist](docs/figures_and_data.md) for each main and
supplementary figure, and the [data access guide](docs/data_access.md) for recorded upstream
sources, availability and acquisition conditions. The machine-readable
[figure index](docs/figure_data_index.csv) and [source catalog](docs/data_sources.csv) distinguish
source-package contents, files retained in the separate selected archive, and omitted assets.

[paper_map.csv](paper_map.csv) links paper items to scripts and archive-relative result and input
paths. Its availability columns describe inclusion in the selected companion archive, not
public download availability or inclusion in this source package. The archive's source indexes
record upstream dataset references and deliberate exclusions.

When the selected companion archive is available, the supported numerical workflow verifies
fixed predictions for five predictors across three fitted seeds on the CatPred common test set
and its cluster-unseen subsets. It does not retrain models. See
[reproduction workflows](docs/reproduction.md) for the required layout, commands and distinction
between selected-archive checks and legacy checks requiring the complete private archive.

Full neural retraining remains unverified because some weights, encoders, feature caches and
historical revisions are unavailable. See [documented corrections](docs/release_corrections.md)
before reusing historical tables; the manuscript source has not been updated by this package.

## Tests

Run tests from this repository root to avoid importing modules from the parent research workspace.
Run the full source suite with:

```text
python -m pytest -q -rs
```

The source-suite check passed **206 tests**, with **3 historical integration modules skipped**
because their separate experiment helpers are unavailable in this source distribution and
the current local workspace. These skips do not establish that those historical workflows
pass. See [test scope](tests/README.md) for the exact requirements and skip behavior.
The earlier synthetic example completed in an existing local environment; see
[validation scope](docs/validation.md) for the installation and reproduction limits.

## Citation, privacy and licensing

[CITATION.cff](CITATION.cff) retains anonymous attribution and records the maintained
repository URL and shared archive DOI **10.5281/zenodo.24685179**. Cite the exact
version used and check the Zenodo record for its current publication status.
[ANONYMIZATION.md](ANONYMIZATION.md) documents privacy transformations and the
meaning of checksums for the transformed copies.

The approved original-software license is [GPL-3.0-only](LICENSE). Original prose,
figures, and aggregate results use [CC-BY-4.0](LICENSE-DOCUMENTATION.md). Existing
third-party licenses remain in force; see [LICENSE_STATUS.md](LICENSE_STATUS.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). These grants do not authorize blanket
redistribution of external datasets or model weights.
