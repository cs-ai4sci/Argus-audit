# Test scope

Run all tests from the source repository root:

```text
python -m pytest -q -rs
```

The source package includes tests for the core audit pipeline, agent-loop components,
policies, provenance, deterministic experiment utilities and reproduction helpers.
These checks use synthetic inputs and offline clients; they do not establish live LLM
performance, a fresh dependency installation, or complete neural retraining.

The comparison-control consistency test checks
`config/architecture_comparison.json` against the implemented defaults. This manifest
documents the current source snapshot; it does not recover an original historical
or preregistered experiment protocol.

## Historical experiment integration

The following modules are retained for the separately maintained historical
`experiments/agent_comparison/` implementation:

- `test_operational_release.py`
- `test_real_development_runner.py`
- `test_real_task_packages.py`

That implementation is not bundled in this source package and is not available in the
current local release materials. These modules report an explicit module-level skip
when its directory is absent, instead of preventing collection of the usable source
tests. They are marked `historical_integration`. Skips are not passing integration
checks and do not demonstrate reproduction of the historical task experiments.

If those reviewed helpers are restored, these modules import and run normally;
an incomplete or broken helper implementation still raises errors. Some of their
tests additionally require the corresponding historical cohort and its manifests.
Do not substitute synthetic artifacts for historical observations.

The `-rs` flag displays skip reasons. Report passed and skipped counts separately.
