# GitHub and Zenodo publication handoff

Preparation date: 2026-12-01.

## Completed preparation

- Anonymized English source tree with package/runtime/CFF version 1.0.0.dev0.
- Synthetic test fixture, install/run documentation, and fixed-result verification tools.
- Original Argus software licensed under GPL-3.0-only, following the approved plan.
- Original prose, figures, and aggregate results licensed under scoped CC-BY-4.0.
- Third-party notices and license texts retained without blanket data relicensing.
- Final source snapshot for https://github.com/cs-ai4sci/Argus-audit, without earlier
  development history.
- Software draft at https://zenodo.org/uploads/24685179 with reserved DOI
  10.5281/zenodo.24685179; reservation is not publication.

See ../../LICENSE_STATUS.md and LICENSE_DECISION.json for the effective grants.

## Before public publication and manuscript submission

1. Preserve anonymous attribution and third-party credits in the source repository
   and both Zenodo records.
2. Use only the reviewed source/test-data scope and selected companion archive.
   Keep all 93 registered exclusions explicit. The full research archive is not
   cleared for blanket public redistribution.
3. Retain official source, version, and acquisition conditions for external data.
   A source URL does not establish access to every historical input or complete
   numerical reproduction of the paper.
4. Fix the exact GitHub revision, export its bytes, and verify the uploaded
   replacement ZIP against its checksum. Archive the submitted software version
   and test data; preserve the mixed-license notices in both records.
5. Verify actual record identifiers, reserved DOIs, version, scope, and file links
   in the saved Zenodo drafts. Publication is a distinct step.
6. After publication, verify the public software/data download URLs without
   relying on authenticated access. Update the manuscript's Availability and
   implementation statement to the real identifiers and documented limitations.
   Do not describe draft-only or authenticated links as publicly available.

Full neural retraining, some historical source revisions, and all final figure
layout workflows remain unverified. The selected archive's supported numerical
check recalculates fixed-prediction metrics for five predictors and three seeds.
Licensing and byte-integrity checks do not establish full scientific reproduction.

Official requirements and platform guidance:

- https://academic.oup.com/bioinformatics/pages/author-guidelines
- https://help.zenodo.org/docs/deposit/describe-records/licenses/
- https://help.zenodo.org/docs/deposit/manage-versions/
