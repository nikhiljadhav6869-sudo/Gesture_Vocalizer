# ASL development-data expansion

The fixed acquisition plan added **386 original PopSign recordings** for the existing three-sign learning gate. There are now **527 training clips and 36 validation clips**, from 26 and eight publisher participants respectively. This phase did not train a model or enable signs. The latest measured accuracy remains 57.78% from the closed ASL-only study.

| Training label | Added recordings | Total training recordings |
| --- | ---: | ---: |
| Book | 104 | 128 |
| Drink | 104 | 128 |
| Shhh | 104 | 118 |
| Unknown controls | 74 | 153 |
| Total | 386 | 527 |

The added unknown controls comprise 28 Airplane and 46 Hat recordings. They are not supported output signs. Acquisition used approximately 2.34 GB of original video bytes. Selection was fixed before download: up to four unused filenames per known word and existing training participant, and up to two per unknown-control word. No model scores determined inclusion. All previous development rows and the 36 validation rows were retained unchanged.

## Fresh-test source review

**No qualifying fresh independent final cohort was verified for all three signs.** Training remains blocked by this data requirement; the 85% target and both completed studies remain unchanged.

| Source | Finding | Current use |
| --- | --- | --- |
| [PopSign v1](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html) | All 47 participants in the inspected five-word metadata already appear in project history. CC BY 4.0. | Additional clips from existing training people only. |
| [PopSign v2.1](https://signdata.cc.gatech.edu/view/datasets/popsign_v2_1/index.html) | Each current known label has 47 participant IDs. Matching word/timestamp suffixes link all 47 renamed IDs to v1, with no conflicting links in this audit. CC BY 4.0. | Excluded from fresh-person claims. |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | Official metadata contains BOOK, DRINK1, DRINK2 and QUIET, but no exact SHHH. Corresponding sign variants and cross-source participant overlap are unverified. | Metadata-only lead; no videos acquired. Its [license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) limits use to non-commercial, non-revenue-generating research and prohibits data redistribution. |
| [MS-ASL](https://www.microsoft.com/en-us/research/project/ms-asl/) | Official annotations contain book, drink and quiet, but no exact SHHH or supplied quiet/SHHH synonym mapping. Video availability and cross-source participant overlap are unverified. | Metadata-only lead. C-UDA 0.1 is supplied; full rights review remains pending. |

The v2.1 correspondence is inferred from recording metadata, not from face identification or a publisher-certified identity map. It is sufficient to reject a freshness claim, not to certify new identities. The larger overall participant count in the v2.0 paper does not establish fresh people for these specific signs. QUIET must not be substituted for SHHH without sign-variant evidence.

## Verification and saved artifacts

* [Acquisition report](asl-development-v3-acquisition.json): counts, source hashes and bytes acquired.
* [Verification report](asl-development-v3-verification.json): all 563 file hashes checked; completed acquisition reproduced with network access prohibited; closed-study evidence unchanged; incomplete three-split inventory rejected by the training audit.
* [Source review](../datasets/multilingual/asl-fresh-evidence-2026-12-11.json): primary-source links, metadata hashes, relevant label counts and unresolved requirements.
* `.local/asl-development-v3/acquisition-plan.json`: immutable selection and protected-artifact hashes.
* `.local/asl-development-v3/development-inventory.json`: retained and added development rows. This is intentionally not a complete experiment manifest.

Six acquisition safeguards and 23 app/data checks passed. These are software checks, not recognition-accuracy results. The app and training Python environments were repaired after their base runtime path disappeared; their original configuration files are preserved under `.local/runtime-repair-2026-12-12`.

From the original workspace, verify or resume the same acquisition:

```powershell
.\.local\ml-venv\Scripts\python.exe -m scripts.expand_asl_development acquire
```

Completed files are verified and reused. No new experiment, final-test prediction, vocabulary expansion or model activation occurs. Local raw recordings and restricted source metadata remain excluded from Git.

Before a new study, verify genuinely fresh final participants against prior exposure, review correspondence for all three sign variants, review applicable rights, and freeze the new signer-disjoint split and study budget. No paid compute, deployment, file deletion or external message was performed in this phase.
