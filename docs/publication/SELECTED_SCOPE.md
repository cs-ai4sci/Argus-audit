# Selected publication-candidate scope

The separately prepared `archive/` is a reduced selection, not the complete private archive.
It is prepared as `Argus-paper-data.zip` and is not included in this source-only GitHub
package. The fixed source ZIP, selected data ZIP, and unified README share one
[Zenodo record](https://zenodo.org/records/24685179) with DOI
[10.5281/zenodo.24685179](https://doi.org/10.5281/zenodo.24685179), reserved at
package preparation. Consult that record for current publication status and
file access. The data ZIP's
[file URL](https://zenodo.org/records/24685179/files/Argus-paper-data.zip?download=1)
becomes public after publication; a reserved DOI is not a verified public download.
Its manifests cover only present payloads; `EXCLUDED_ASSETS.csv` identifies every deliberate omission.
The generic `verify_release.py` expects the complete archive and will not pass against this selection.

From the repository root, after obtaining that archive as `../archive/`, use:

```text
python scripts/verify_cluster_prediction_release.py --archive ../archive --output ../validation/cluster
python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv --no-llm --run-dir ../validation/smoke
```

Use new output directories and inspect `../validation/cluster/verification.json` for `passed: true`.
The source-only synthetic command does not require the separate archive.

The original selected-bundle scope checker expects a parent containing directories named exactly
`github/` and `archive/`. Only in that original layout, from `github/`, run:

```text
python scripts/verify_publication_candidate.py --root .. --output ../validation/scope.json
```

These checks cover package scope, the five-predictor CatPred common-test
results and the synthetic no-LLM execution example. They do not cover full DLKcat reconstruction,
all Figure 4 subset data, original training or clean-environment installation.
