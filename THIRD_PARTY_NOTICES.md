# Third-party software notices

Reviewed on 2026-11-30. Existing upstream copyright and license notices remain in force.
The approved licenses for Argus-owned contributions do not replace these upstream terms.
Original Argus software uses GPL-3.0-only; original prose and aggregate outputs use scoped
CC-BY-4.0. See LICENSE_STATUS.md for the decision effective 2026-12-01.

| Component | Included location or integration | Applicable evidence |
|---|---|---|
| DLKcat, LE YUAN and upstream contributors | `data/raw/dlkcat/github/DLKcat/DeeplearningApproach/Code/model/`; in-process experiment adapters | GNU GPL version 3; full text at `third_party/DLKcat/LICENSE.md`. Source: https://github.com/SysBioChalmers/DLKcat |
| CatPred, Veda Sheersh Boorla and Costas D Maranas | `experiments/cluster_unseen_prediction/upstream_catpred_dlkcat/`; external CatPred integration | Both supplied MIT notices are retained at `third_party/CatPred/`. Source: https://github.com/maranasgroup/CatPred |
| DLKcat-derived portions in the CatPred adapter | `experiments/cluster_unseen_prediction/upstream_catpred_dlkcat/preprocess_all.py` and related model integration | Original DLKcat provenance and GPL obligations remain applicable; the adjacent MIT file is not a blanket override. See adjacent `COPYING.GPL-3.0` and `NOTICE.md`. |
| UniKP, Han Yu and upstream contributors | External model modules; seven protocol-evidence source files in the companion archive | Official README declares GPL version 3: https://github.com/Luo-SynBioLab/UniKP#license. Full GPL text is provided in the archive. |
| CataPro | External author model/cache modules, not bundled | Current upstream source is MIT, copyright 2024 zchwang: https://github.com/zchwang/CataPro/blob/master/LICENSE |
| MPEK | External MTLKcatKM/Mole_BERT modules, not bundled | Current MPEK source is MIT, copyright 2023 Kotori Yang: https://github.com/kotori-y/mpek/blob/master/LICENSE.txt. Historical pinned-version license and external encoder terms are not inferred from that current file. |

On 2026-11-30 the distributed copies received privacy/documentation/English metadata updates.
Original third-party legal notices and identifiable upstream author headers were retained.
The experiment adapters and combined distribution must comply with the applicable GPL terms.
Independent source and MIT notices are not relicensed merely by being included in this package.

Dependencies installed separately retain their respective licenses. Software declarations alone
do not determine the permissions for database records, journal supplements or pretrained weights.
See the companion archive's `DATA_RIGHTS_REVIEW.csv` for artifact-specific data findings.
