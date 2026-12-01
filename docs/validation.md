# Source-package validation

Checked on 2026-11-30 for the GitHub preparation of version `1.0.0.dev0`.

| Check | Result |
|---|---|
| Full source-suite discovery and execution | 206 passed; 3 historical integration modules skipped; no errors or failures. |
| Earlier focused preparation checks | 53 passed; this was a subset, not a full-suite result. |
| Synthetic no-LLM example | Completed for 403 records and 17 fields; LLM disabled. |
| Example rule coverage | Incomplete, as expected; completion is not a clean-data verdict. |
| Environment | Existing local Python 3.14.2 environment with pytest-asyncio available; RDKit absent. |

The tests cover core components, agent-loop behavior, deterministic experiment utilities,
benchmark construction, rule coverage, and run-manifest credential redaction. The full run
used `python -m pytest -q -p no:cacheprovider` from the source repository root.

Three historical integration modules require the unavailable `experiments/agent_comparison/`
helper tree. Their absence is now reported as explicit module-level skips before import,
instead of preventing collection of all source tests. If that helper directory is restored
but incomplete or broken, import errors remain visible. See [tests/README.md](../tests/README.md).
These historical experiments have not been recovered or validated by this change.

`config/architecture_comparison.json` now records the implemented arm list and current
`ComparisonLimits` defaults, and the existing consistency test checks them. This is a
current-source control manifest, not evidence of a recovered historical or preregistered
experimental protocol. Runtime implementations were not changed.

The earlier synthetic URL fixture correction keeps its input and expected hostname
consistent; its credentials remain deliberately fake.

These checks do not establish a fresh-environment dependency installation, live LLM-provider
execution, complete neural retraining, or full paper-result reproduction. The package does not
contain the companion experimental archive or model assets. Optional chemistry dependencies
can change the numerical detector counts in the synthetic example.

Privacy checks examined filenames and UTF-8 file contents for Chinese text, known personal
identifiers, private machine addresses/paths and common credential patterns. No such personal
content was detected. Synthetic secret strings in tests and required third-party copyright
credits are intentionally retained. This is a scoped check, not a guarantee of anonymity from
the research topic or public source references.

`manifest.csv` and `checksums.sha256` describe this prepared source package. They do not identify
the historical code revision used for every reported experiment. Licensing and publication
approval are separate from technical validation; see [LICENSE_STATUS.md](../LICENSE_STATUS.md).
