# Source repository and release maintenance

Repository: https://github.com/cs-ai4sci/Argus-audit.

This repository starts with the reviewed final source snapshot. Earlier development
history is not included. Maintain this source tree and its release archives together.

## Repository contents

The repository root contains `README.md`, `pyproject.toml`, `run_audit.py`, `argus/`,
and `tests/`. It contains the extracted source files, not a ZIP as the sole file.
Preserve `.gitignore` and `.gitattributes` when copying the source directory.

Do not upload the parent research workspace, private validation logs, credentials,
or the separate complete local data archive. Do not import earlier research Git
history into this repository.

## Licensing and attribution

The original-contribution licensing plan was approved on 2026-12-01. Original
software is licensed under `GPL-3.0-only`; original prose, figures, and aggregate
results use scoped `CC-BY-4.0`. See [LICENSE_STATUS.md](../../LICENSE_STATUS.md)
and [LICENSE_DECISION.json](LICENSE_DECISION.json).

Keep all bundled third-party notices and license texts. Retain anonymous software
attribution unless public author details are explicitly approved.

## Checks before a release

- Run the synthetic no-LLM example and source test suite in the main README, reporting any skips.
- Keep the source-only scope and reproduction limits visible in the README.
- Preserve the approved scoped licenses and keep metadata consistent.
- Use the same repository URL in source documentation, citation metadata, and archive records.
- Rebuild the manifest and checksums after changing distributed files.

## Link GitHub and Zenodo

The repository URL is recorded in the README and the `repository-code` field in
`CITATION.cff`. Use the same URL in the unified Zenodo record and archive README.

Archive the exact submitted source/test-data revision, recording its commit in the
archive's release metadata. Subsequent development can continue on GitHub; archive
important later releases as new Zenodo versions.

The shared archive DOI `10.5281/zenodo.24685179` was reserved at preparation and is
recorded in `CITATION.cff`. Use the single Zenodo record for `Argus-source-code.zip`,
`Argus-paper-data.zip`, and a unified `README.md`. The record's resource type is
Software, reflecting the framework; its description and file-level notices state
the selected-data scope and applicable licenses. Do not create a self-referential
software/data relation within the combined record.

A DOI reservation does not establish public archive availability. Check the
record for current status, and verify record and file access after publication.

Complete experimental datasets, stored predictions, figure PDFs, and model assets
are separate from this source package. Their publication and redistribution
conditions must be handled according to their individual source records.
