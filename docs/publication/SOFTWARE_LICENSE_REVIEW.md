# Software license and attribution review

> Historical record dated 2026-11-30. The original-contribution licensing plan
> was approved and applied on 2026-12-01. Pending-approval wording below describes
> the earlier review stage; current grants and scope are in ../../LICENSE_STATUS.md
> and LICENSE_DECISION.json. Third-party source conditions remain unchanged.

Review date: 2026-11-30. Scope: the local English anonymized release. This review records evidence and prepares publication decisions; it does not grant rights or select a license for the Argus copyright holders. No main-release files were changed by this review.

## Proposed author-code license

**GPL-3.0-only is the straightforward candidate for the combined author-code release, subject to approval by the relevant copyright holders.** The release contains original GPLv3 DLKcat source, uses it in process through imports / extracted architecture execution, and contains a CatPred DLKcat preprocessor with six functions identical to original DLKcat. A blanket MIT claim for the whole code package would be unsupported. A separately licensed independent Argus core could be considered only after a more granular dependency/derivation separation; this review does not establish that separation.

Existing third-party MIT permissions remain intact; they must retain their copyright and permission text. The candidate GPL license must explicitly exclude unrelated datasets, journal supplements, model assets and third-party files carrying their own terms. Software licensing alone does not authorize raw-data republication.

The complete GPLv3 text already exists at `github/third_party/DLKcat/LICENSE.md` and `github/data/raw/dlkcat/github/DLKcat/LICENSE.md`. It can be copied unchanged into a proposed license directory and into archived source-evidence directories. A copy of the license text alone is not an author-code license grant: the approved scope/holder statement must also be provided.

## Component findings

| Component | Evidence | Included material and action |
| --- | --- | --- |
| DLKcat | Preserved upstream GPLv3 text. Official repository exposes the same LICENSE.md location; direct online retrieval failed in this review. | Two original source files in code package; one run_model.py copy in archive. Preserve LE YUAN headers and GPL text. Add clear source attribution and archive-local license. |
| CatPred | Official MIT LICENSE, copyright 2024 Veda Sheersh Boorla; local second MIT LICENSE.txt additionally names Costas D Maranas. | Keep both supplied notices. The root MIT license does not remove original-license obligations from incorporated third-party code. |
| CatPred DLKcat adapter | Preprocessing functions match original DLKcat exactly in AST; LE YUAN header retained. | Add GPL text and explicit DLKcat provenance beside the existing MIT license. Identify genuine Argus modifications and dates without rewriting historical author headers. |
| UniKP | Official README states GNU General Public License version 3. | Seven archived Python source files require GPL text and source attribution. No standalone upstream license file was listed. README statement supports code coverage, not a blanket data license. |
| CataPro | Current official source license MIT, copyright 2024 zchwang. | Argus runner imports external author assets; those modules are absent from this code release. Add MIT notice if later distributing them. |
| MPEK | Current official source license MIT, copyright 2023 Kotori Yang. | Full source is not bundled. Current license must not be represented as verified at the pinned historical commit; that fetch failed. Supplements and weights need their own rights evidence. |

## Concrete source/provenance observations

- Six functions in the CatPred-derived preprocessor are identical to original DLKcat after parsing Python ASTs: `split_sequence`, `create_atoms`, `create_ijbonddict`, `extract_fingerprints`, `create_adjacency`, and `dump_dictionary`.
- `experiments/cluster_unseen_prediction/fit_dlkcat.py` extracts and executes `KcatPrediction` from an author file in the same process and imports the preprocessor.
- `experiments/downstream_evaluation/dlkcat_adapter.py` imports original GPLv3 DLKcat modules; its own header states that upstream forward/preprocessing functions are unchanged. This integration is not established as simple independent aggregation.
- `fit_unikp.py` imports external `build_vocab`, `pretrain_trfm`, and `utils`. `fit_catapro.py` imports external `author_model` and `cache`. `fit_mpek.py` imports external `MTLKcatKM.layers` and `Mole_BERT` modules. Missing source/weights remain a reproducibility limitation independently of licensing.
- Eight rows in `archive/sources.csv` identify Python source, not measurement data: one DLKcat and seven UniKP files. These can be distinguished from unresolved data rows. Their source-version provenance remains historical/local even after license classification.

## Notices to supply

1. Preserve the full existing DLKcat GPL license and both CatPred MIT notices.
2. Copy GPLv3 text to the CatPred-DLKcat adapter folder and accompany it with a provenance notice explaining that identifiable DLKcat portions remain GPL-covered; do not erase the MIT attribution.
3. Copy GPLv3 text into each archive source root for DLKcat and UniKP, with source URLs, retained authorship and a note stating whether the source bytes changed. Avoid changing evidence source bytes merely to attach notices.
4. Provide a single `THIRD_PARTY_NOTICES.md` mapping these directories to their upstream licenses. Any source adaptation should receive a dated change notice; a packaging note must not falsely say the upstream source was modified if only adjacent notices changed.
5. Present the GPL-3.0-only candidate to the copyright holders for author-code approval. Keep candidate files clearly marked as proposed until approval. The actual copyright owner must not be guessed from the paper author list.

## Primary references

- DLKcat repository: https://github.com/SysBioChalmers/DLKcat (web reference `turn699408660view0`); preserved license: `github/third_party/DLKcat/LICENSE.md`.
- CatPred license: https://github.com/maranasgroup/CatPred/blob/main/LICENSE (web reference `turn601295235view1`).
- UniKP README license and citation: https://github.com/Luo-SynBioLab/UniKP#license (web reference `turn699408660view4`).
- CataPro license: https://github.com/zchwang/CataPro/blob/master/LICENSE (web reference `turn946911596view1`).
- MPEK license: https://github.com/kotori-y/mpek/blob/master/LICENSE.txt (web reference `turn918866711view3`).
- GPLv3 terms, including source redistribution, changed-file notices, and independent aggregation: https://opensource.org/license/GPL-3.0 (web reference `turn918866711view1`).

## Limits

This is a component evidence review, not a certification that all data are cleared. Dataset, database, publication and pretrained-asset rights are handled separately. No current upstream license was used to claim that a historically acquired unknown-version dataset was automatically covered. No license has been assigned to Argus by this report.
