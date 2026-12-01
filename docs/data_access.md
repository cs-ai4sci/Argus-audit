# Data access and availability

The [Argus source repository](https://github.com/cs-ai4sci/Argus-audit)
includes code, documentation, and a synthetic test fixture.
It does not include the experimental archive, final figure PDFs, raw benchmark
tables, model weights, or full training resources. The fixed source snapshot and
selected companion archive `Argus-paper-data.zip` share the Zenodo record
[10.5281/zenodo.24685179](https://doi.org/10.5281/zenodo.24685179).
It contains separate `Argus-source-code.zip`, `Argus-paper-data.zip`, and unified
`README.md` files. The DOI was reserved at package preparation. Consult the
[record page](https://zenodo.org/records/24685179) for current publication status
and file access. The data package's
[file URL](https://zenodo.org/records/24685179/files/Argus-paper-data.zip?download=1)
becomes public after publication. A reserved DOI or planned download URL is not
proof of public availability; draft access requires authorization.

The source package's data catalogs identify what the selected archive contains
and what it deliberately excludes. They do not make those artifacts available
to download. Official upstream sources below provide independent acquisition
routes for benchmark inputs, subject to their own terms and historical file
availability. They do not provide the derived Argus results.

## Start with the available source example

Install the dependencies described in [README.md](../README.md), then run from
the source repository root using a new output directory:

```text
python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv --no-llm --run-dir outputs/example
```

The synthetic fixture contains 403 records and 17 fields. The example creates
`report.json` and `manifest.json`, with intentionally incomplete rule coverage.
It uses no LLM calls and requires no LLM API key. These are demonstration records,
not the experimental measurements underlying the paper's figures.

## Official upstream dataset entry points

These links and review statuses come from the selected archive's provenance and
rights records dated 2026-11-30. They are source references, not a new claim that
every historical artifact is currently downloadable or byte-identical to an
upstream release. The full record-level details are in
[data_sources.csv](data_sources.csv).

| Source | Official entry point | Recorded version or identity | Recorded data conditions and selection |
|---|---|---|---|
| DLKcat | [Official repository](https://github.com/SysBioChalmers/DLKcat) | Dataset snapshot `7c15d0d4a7ac029f9d75564d9f2a93874aeaaec7`; exact software revision is pending in some source records | Historical compilation redistribution grant unresolved; SABIO-derived material has database-specific conditions. Raw compilation and copied-record derivatives are external. GPL software terms do not establish a data redistribution grant. |
| UniKP | [Official repository](https://github.com/Luo-SynBioLab/UniKP) | Acquisition record names snapshot `3ad5576aaa2c8c0dd0e0b6c283c1d365ab23c6ea`; some individual source records retain an unresolved snapshot description | Historical compilation redistribution grant unresolved. Raw inputs and copied-record derivatives are external. GPL software terms apply to software. |
| CatPred | [Dataset DOI 10.5281/zenodo.14775076](https://doi.org/10.5281/zenodo.14775076) | Version-specific DOI and per-file derivative hashes in the source catalog | MIT dataset declaration and original container identity were verified in the recorded review. Selected input tables and derived fixed-prediction results are retained in the companion archive. |
| CataPro | [Dataset DOI 10.5281/zenodo.14894710](https://doi.org/10.5281/zenodo.14894710) | Original `catapro_data.zip` MD5 `2f8411d35fba9f5a9b3069dac59d3010` | Dataset license scope unresolved; article/source-data route conditional on exact scope and identity. Relevant payloads remain external. |
| MPEK | [Article and supplement DOI 10.1093/bib/bbae387](https://doi.org/10.1093/bib/bbae387) | Local source snapshot; exact upstream supplement revision/date pending | Article-supplement route is conditional on identity and third-party scope. The selected archive excludes the supplement payload and copied-record derivatives. |

CataPro has source records for benchmark audits. The CataPro predictor in Figures
3 and S4 is evaluated on the **CatPred** common test set. Figure 1 and Figure S1
are conceptual and require no experimental dataset. See the
[figure checklist](figures_and_data.md) for the complete figure-to-source mapping.

## Obtain the inputs required for a specific figure

1. Find the figure in [figure_data_index.csv](figure_data_index.csv). Read its
   exact `archive_relative_path`, role, source URL, and `selected_archive_status`.
   Check the [figure checklist](figures_and_data.md) for result paths and the
   supported verification scope.
2. For an upstream measurement table, follow its official source entry point
   above. Locate the recorded version and filename using `data_sources.csv`.
   Preserve upstream attribution and check that source's terms. Do not replace
   a historical snapshot with current repository HEAD and assume equivalence.
3. For an Argus result or transformed input, the upstream dataset URL is context
   only. Use the [unified Argus record](https://zenodo.org/records/24685179) to check
   publication status and obtain `Argus-paper-data.zip` when published. This
   reserved record link becomes publicly accessible on publication; it does not
   assert that an artifact download has already been verified. A separately
   supplied copy must be maintainer-authorized.
4. Check a supplied companion archive against its `manifest.csv` and
   `checksums.sha256`. Its `EXTERNAL_ASSETS.md` and `EXCLUDED_ASSETS.csv` list 93
   deliberately omitted payloads, including assets outside this figure index.
   Keep those omissions explicit. Catalog hashes describe the current anonymized
   and English-transformed copies; they are not proof that a fresh upstream
   download has identical bytes. Record and validate transformations separately.
5. Keep archived inputs unchanged. Place new results in a separate directory and
   run only the verification workflow supported by the available inputs.

The omitted raw data, memberships, predictions, encoders, caches, and model
assets cannot be recovered by merely following a result-file path. Some
historical inputs and checkpoints remain unavailable or unverified. Original
training environments and every upstream revision have not been fully recovered;
full neural retraining and every final figure-layout script remain unverified.

## Verify the retained CatPred fixed predictions

After obtaining the selected companion archive, place it beside the source
checkout as `../archive/`. From the source repository root:

```text
python scripts/verify_cluster_prediction_release.py --archive ../archive --output ../validation/cluster
```

Use a new output directory outside the archive. Inspect the generated
`verification.json` and confirm `passed` is `true`. This verifies fixed-prediction
metrics for the five predictors and three fitted seeds used in Figures 3 and S4.
It does not train models, verify all DLKcat inputs, or reconstruct the full
construction experiment. The source-only checkout cannot run this check without
the companion archive. For all supported and historical workflows, read
[reproduction.md](reproduction.md).

## Catalog fields and interpretation

The [figure inventory](figure_data_index.csv) preserves 181 references across
eight figures: 111 included artifact references, 68 external artifact references,
and 2 conceptual dataset entries marked not applicable. Paths can recur across
figures; these counts are references, not unique files. Every included artifact
was checked for presence and its manifest hash. Every external path was checked
for absence and registration in `EXCLUDED_ASSETS.csv`.

| Figure inventory field | Meaning |
|---|---|
| `archive_relative_path` | Location beneath a separately obtained companion archive; not a GitHub file path or URL |
| `selected_archive_status` | `included`, `external_not_bundled`, or `not_applicable`; describes the selected archive only |
| `path_validation` | Presence and hash check, registered exclusion check, or conceptual not-applicable entry |
| `artifact_sha256` | Hash of the current transformed artifact, including recorded excluded-copy hashes where available |
| `github_artifact_status` | `not_bundled` for experimental artifacts; catalog presence does not mean payload presence |
| `argus_archive_release_status` | `reserved_at_preparation` records the DOI reservation at catalog preparation; consult the record page for current publication status |
| `dataset_record_doi` | Shared Argus code-and-data DOI `10.5281/zenodo.24685179`, reserved at preparation; distinct from upstream dataset DOIs |
| `dataset_record_url` | Zenodo record page that becomes publicly accessible on publication; not a direct artifact download |
| `artifact_download_url` | Intentionally empty until an actual artifact download has been verified |
| `source_record_ids` | Semicolon-separated exact-path matches to `data_sources.csv`; blank if no direct source-record match exists |
| `upstream_source_urls` and `upstream_url_scope` | Recorded upstream references or dataset context; derived-result rows are not download links |
| `verification_command` and `verification_scope` | Supported command when available and its limits; blank command means no supported complete check for that figure from this selection |
| `exclusion_reason` | Recorded reason for an external artifact's omission |

The [source catalog](data_sources.csv) preserves 60 provenance records: 32 refer
to included archive files (24 dataset records and 8 software records), and 28
refer to external files. Several records identify the same file in different
experiment contexts. `source_record_id` is a unique row key;
`source_id` is a preserved source label and is not unique.
`referenced_figures` lists only exact-path matches, so an empty value does not
imply that a source has no indirect relationship to a figure.

Each source row retains the original `source_version`, `url_or_doi`,
`source_url_scope`, `license_or_terms`, `provenance_status`, rights-review date,
rights-review status, evidence URLs, and proposed public-release handling.
These recorded review statements do not resolve a pending source condition.
Included software-source entries describe the companion archive and do not
claim those third-party source files are distributed in this GitHub checkout.
Original Argus software is licensed under GPL-3.0-only, and original prose, figures,
and aggregate results under scoped CC-BY-4.0. Outstanding third-party data terms
remain separate requirements; the original-contribution decision does not resolve them.
