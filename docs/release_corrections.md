# Corrections, 2026-11-30

`construction_summary_corrected.csv` supersedes only the median display fields in the historical construction summary. Both record and variant medians are independently recomputed from retained subset cards. See `changes.json` for all changed values. Historical files remain byte-identical.

Use the corrected summary for future tables. The manuscript source outside this release has not been edited.

Terminology for future manuscript revisions:
- DLKcat hashed-ridge baseline: **Reconstructed random**, not Official random. Its preserved membership uses NumPy default_rng(1234), unlike the upstream RandomState implementation. Historical `official_random` keys are identifiers, not proof of official membership.
- MPEK four-agent adaptation: **17 scientific source files**. The old count 19 included two filesystem metadata files from a different six-agent run.
- UniKP pH/temperature tables: **kcat prediction with pH/temperature conditions**, not optimal-pH/optimal-temperature prediction; the target field is Kcat_value.

These corrections do not establish complete neural retraining or recover missing historical code revisions.
