# Historical licensing proposal (approved 2026-12-01)

> Historical record dated 2026-11-30. The original-contribution licensing plan
> was approved and applied on 2026-12-01. Pending-approval wording below describes
> the earlier review stage; current grants and scope are in ../../LICENSE_STATUS.md
> and LICENSE_DECISION.json. Third-party source conditions remain unchanged.

Prepared on 2026-11-30. This document is a proposal, not an effective grant of rights.

## Proposed software license

Use **GNU General Public License, version 3 only (GPL-3.0-only)** for Argus contributions
that the approving copyright holders have authority to license. The full unmodified license
text is already supplied at `../../LICENSES/GPL-3.0-only.txt`.

Reason: the release includes and integrates GPL version 3 DLKcat material, with GPL version 3
UniKP protocol evidence in the companion archive. A blanket MIT declaration would not resolve
those obligations. Preserve all original third-party notices and applicable license terms.

Under this proposal, recipients may use, modify and redistribute the covered software,
including commercially, subject to GPL requirements, including source availability and
applicable copyleft obligations when conveying covered derivatives. The grant is not limited
to academic/non-commercial use. Existing third-party permissions are not altered.

## Proposed license for original outputs

Use **Creative Commons Attribution 4.0 International (CC-BY-4.0)** for original
Argus-authored figures, aggregate analysis results and prose/documentation that the approving
rights holders own. This would permit sharing and adaptation, including commercial use,
with appropriate credit, a license link and indication of changes. It does not sublicense
third-party measurement records or model assets. The attribution line for this anonymous edition
would be the Argus project title and `Anonymous Authors`, with a real version DOI added when issued.
Official terms: https://creativecommons.org/licenses/by/4.0/legalcode.en

## Data and figures

Do not assign a blanket license to the complete data archive. Retain the explicit upstream
MIT license for the identified CatPred-DB files and GPL for identified upstream source files.
The other third-party records are acquisition-only for a prospective public release until
artifact-specific redistribution scope is resolved. Private preservation is unchanged.

No new license is assigned to model weights or uncertain derived data merely because they
are experimentally generated. First-party figures, aggregated results and prose/documentation are subject to the separate
CC-BY-4.0 proposal above, which requires the same rights-holder authorization.

## Privacy and attribution

Keep `Anonymous Authors` for this edition in accordance with the requested anonymization.
Do not restore a manuscript-author list, personal email, local login, server address or affiliation.
Required third-party legal credits remain intact. Public DOI/repository metadata must use the
actual publication identities and identifiers authorized by the owner; none is invented here.

## Approval to activate the software proposal

The rights holder must confirm authority over the Argus-owned contributions and approve
GPL-3.0-only for software and CC-BY-4.0 for the original outputs/prose described above. After approval, copy the supplied full license text to repository `LICENSE`,
add the scoped licensing notice and update CFF/package metadata. This has not yet been done.

Authoritative GPL text: https://www.gnu.org/licenses/gpl-3.0.html
