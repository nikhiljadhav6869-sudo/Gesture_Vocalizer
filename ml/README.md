# Multilingual isolated-word sequence pipeline

This pipeline is separate from the working app and its `model.gv` templates. The live camera, personal shortcuts, captions and speech continue to use those existing models. No new language or sign is enabled by this work. Step 2 provides models and disabled ONNX candidate packs. Step 3 provides signer splitting, a bounded validation loop and a final scorer. Software checks passed, but the first real public-data pilot **failed for both languages**. App integration and live measurements remain Step 4 work.

## Completed pilot result

The saved [final report](public-pilot-report.json) contains all 90 final predictions' hashes, confusion matrices, per-sign and per-person results, and source restrictions. Both languages stopped after GRU and TCN rounds because validation top-1 did not improve by one percentage point. The Transformer was not trained because the stopping rule took precedence. Selected models returned unknown for every final clip at their validation-selected 0.95 confidence thresholds. No thresholds were changed after final scoring.

| Language | Candidate signs | Known test clips | Top-1 | Top-5 | Result |
| --- | --- | ---: | ---: | ---: | --- |
| ISL | Hello, Thankyou | 6 | 0% | 100% (effective k=2) | FAILED |
| ASL | Book, Drink, Shhh | 48 | 0% | 97.92% (effective k=3) | FAILED |

Top-5 is uninformative with only two or three known labels; one ASL known clip failed the hand-track usability check. All six ISL and 30 ASL unknown controls were rejected, but this does not make an always-unknown model useful. The 85% pass mark remains unchanged. No candidate sign is newly supported or enabled.

To verify and display the completed result without retraining or decoding the final videos again:

```powershell
.\.local\ml-venv\Scripts\python.exe -m scripts.run_public_pilot
```

The diagnosis below led to the separately approved ASL-first study. This original experiment is closed: do not reset its budget, tune using its final results or reuse these final clips as a fresh test. Step 4 still awaits review.

## Run the available checks

### Validation diagnosis (2026-12-08)

The [read-only diagnosis](public-pilot-diagnosis.json) inspected all 225 development clips and four saved language checkpoints. No final-test features, raw videos or optimizer were accessed. A guarded second run reproduced the report exactly, and protected experiment artifacts were unchanged.

* Both selected GRU heads predicted unknown for every train and validation clip even before confidence rejection. All four candidate checkpoints had 0% raw known-sign validation top-1. Lowering the confidence threshold alone therefore does not fix this pilot.
* Unknown examples account for 18/36 ISL and 79/141 ASL training clips. The initial loss balances languages but does not balance classes within each language. This can encourage majority-class predictions; it is a plausible contributor, not an experimentally isolated cause.
* All ten epochs of both shared models tied at zero on the thresholded validation selection score. The strict greater-than checkpoint rule consequently retained epoch 1, despite falling training loss. Fine-tuning froze that selected encoder. Later weights were not saved, so their raw validation quality cannot be reconstructed or claimed better.
* Every known validation clip passed the minimum hand-track gate. That gate does not explain the universal validation failure. Hands were detected in only about 29–49% of known-sign training frames, which can reflect resting time, occlusion or tracking failure; this measurement alone cannot distinguish them.

Reproduce the diagnosis:

```powershell
.\.local\ml-venv\Scripts\python.exe -m scripts.diagnose_public_pilot
```

Class balancing and a checkpoint tie-break are now implemented for future experiments under `balanced-validation-v2`. Each class receives inverse-frequency weights computed only from training counts. Validation-derived difficulty multipliers remain limited to 1–2, and combined weights have mean one over training examples. Loss is the mean of weighted per-example cross-entropy, preserving all examples and equal language contributions.

Epoch selection first uses the existing accepted-top-1-minus-unknown-false-acceptance score. Only ties use raw macro recall across all classes, then lower class-balanced validation cross-entropy; exact ties keep the earlier epoch. Raw metrics do not bypass the confidence or hand-track gates and cannot certify PASSED. Counts, weights, selected epoch and the policy are saved with each new checkpoint. New experiments freeze the policy before training; an existing experiment cannot resume under a changed policy. Historical checkpoints and final reports remain readable.

Software fixtures verify equal aggregate class weights, minority-class emphasis, primary-score precedence, selecting a later epoch when the primary score ties, and refusal to change policy during an experiment. These checks are **not evidence of improved sign accuracy**. No new real-data training was run during the diagnosis; the subsequent ASL-only study is recorded separately below. The original two-round failure, test data, models and predictions are retained unchanged.

The [next-study plan](next-study-plan.json) records the approved ASL-first scope. Further hand/pose/face weighting and temporal changes remain hypotheses. Do not restart the completed pilot to test these changes.

The [fresh-evidence review](../datasets/multilingual/fresh-evidence-review.json) identified five PopSign participant IDs absent from the inspected ASL manifests and local video filenames. Publisher metadata lists 315 candidate recordings: 236 known-sign examples and 79 unknown controls. All five people cover Book, Drink and Shhh plus at least one unknown-control word. A fixed subset of 62 recordings was subsequently downloaded and locked for the ASL-only study. No qualifying replacement ISL group has been verified: Amrita's metadata-file request returned 403 and FDMSE's access page returned 503 during the review. Agricultural ISL and ISLW remain unverified leads; ISL expansion is deferred.

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m ml.pipeline inventory
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.local\ml-venv\Scripts\python.exe -m unittest discover -s ml/tests -v
```

The last command requires the optional training environment. To recreate it without changing the app's packages:

```powershell
.\.venv\Scripts\python.exe -m venv .local/ml-venv
.\.local\ml-venv\Scripts\python.exe -m pip install -r ml/requirements.txt
```

Dependencies are free CPU packages; this does not use paid compute. The environment installs its own copy of the app's pinned MediaPipe, NumPy and OpenCV packages. The tests use numerical fixtures only and must never be reported as sign recognition accuracy. Tests create new files under `.local/ml-checks` and retain them for inspection.

## Public research pilot

### Approved ASL-first study

The user approved ASL-only development. The new [study record](asl-only-study.json) uses PopSign alone, a newly initialized encoder, balanced loss and validation tie-breaks. It does not inherit ISL500-trained weights. The first gate checks Book, Drink and Shhh before expanding the vocabulary. Existing development clips and their compatible features are retained; the old pilot's test clips are excluded. Five previously unused publisher participant IDs supply a new fixed selection of 62 final clips (45 known, 17 unknown). The selection is made before download or decoding, without model scores.

The budget is 40 epochs per fit, at most five candidate rounds, and the existing under-one-percentage-point stopping rule. The pass mark remains 85%. Candidates remain disabled until app tests and release review. The [planned additions](../datasets/multilingual/asl-expansion-plan.json) are Water, Food, Please, Hello and Thankyou; publisher metadata is verified, but they are not trained or supported.

**Completed 2026-12-10: FAILED.** The selected GRU recognized 26/45 known final clips (57.78%) and rejected 17/17 unknown controls. Per-sign recall was Book 20%, Drink 73.33% and Shhh 80%; no sign passed 85%. GRU validation was 84.62%, TCN 76.92%; the loop stopped after two rounds, so the Transformer was not trained. Top-5 was 97.78% with effective k=3 and has limited meaning. All 62 clips were retained. See the [full results and confusion matrix](asl-only-v2-results.md), [machine report](asl-only-v2-report.json) and [integrity verification](asl-only-v2-verification.json). The study is closed; expansion and activation remain on hold pending review of a new data/training phase.

Resume the same study from this workspace:

```powershell
.\.local\ml-venv\Scripts\python.exe -m scripts.study_asl_only acquire
.\.local\ml-venv\Scripts\python.exe -m scripts.study_asl_only run
```

Stop if acquisition fails. The run reuses the prepared development cache in `.local/public-pilot-v1/features`; it does not require ISL training. Completed final predictions are reused and verified on resume. Do not start a second experiment to reset this budget.

The user has no dataset; public subsets have now been acquired. ISL500 provides 60 selected videos across 15 publisher signer IDs: Hello and Thankyou as candidate labels, Book and Water as unknown controls. Whole-person splits were fixed before decoding (9 train, 3 validation, 3 test). Its [publisher terms](https://huggingface.co/datasets/ISL500/ISL-DATA/blob/bf1fc5a65ce5ccccdd25eba01f55558db2ccbf32/README.md) allow research and academic use only. This restriction also applies to the multilingual shared base and ASL adapter trained with that base.

The PopSign pilot contains 255 videos: 141 train, 36 validation, 78 final test, with 26/8/8 distinct publisher signers respectively and no person shared between these splits. Book, Drink and Shhh are candidate labels; other signs and existing resting intervals are unknown controls. The 78 final recordings were selected from metadata before download and have not informed development. However, **other recordings of these test people informed earlier app development**. This is not a wholly new participant cohort. Both pilots are small research studies, not whole-language or release certification. ISL has only six known-sign final examples; top-5 is trivial with two or three candidate labels.

The legacy INCLUDE recording groups remain unverified as person IDs and are excluded from this pilot. No old test recordings were relabeled as fresh. The empty `datasets/multilingual/manifest.example.json` still intentionally fails audit. See [source review](../datasets/multilingual/data-review-step3.json) and local acquisition reports under `.local/public-isl-v1` and `.local/public-asl-v1`.

Resume acquisition and preparation (free public downloads, research only):

```powershell
$gvML = '.\.local\ml-venv\Scripts\python.exe'
& $gvML -m scripts.acquire_isl_public
& $gvML -m scripts.acquire_asl_public
& $gvML -m scripts.prepare_public_pilot
```

Acquisition plans are saved before downloads. Existing files must match hashes; no missing or difficult examples are substituted. Preparation preserves the fixed splits, saves an immutable lock in `.local/public-pilot-v1`, and extracts **only train and validation** clips. It resumes completed feature files. See `upgrade-progress.json` for the latest checkpoint before starting an experiment; never start another experiment to reset its budget.

## Manifest contract

Use JSON version 1. Set `purpose` to `research` or `commercial`. Set `identity_audit_complete` to true only after checking people across all sources, with a source link or document identifier in `identity_evidence`. This is a human provenance assertion; code cannot establish identities from names or appearances.

`sources` maps your source ID to `url`, `license`, `license_evidence`, `license_reviewed`, `training_allowed` and `commercial_allowed`. These last three fields are booleans backed by the source terms. Research-only sources cannot enter a commercial run. Shared-model rights depend on **all** source data, not only a language adapter. Do not mix WLASL into a commercial model under its current terms.

Each entry in `samples` requires:

| Field | Meaning |
| --- | --- |
| `id` | Unique letters/digits/underscore/hyphen filename-safe ID |
| `language` | `isl` or `asl`; other languages remain blocked |
| `label` | Language-local class ID, or `__unknown__` for real unknown/idle recordings |
| `signer` | Verified globally consistent person ID across all sources and languages |
| `signer_verified` | True only with independent identity evidence |
| `recording_group` | Global source recording/session ID; all excerpts, views and derivatives of a recording share it |
| `split` | `train`, `validation` or `test` |
| `video` | File path relative to the manifest |
| `sha256` | SHA-256 of the original video bytes |
| `source` | Key in `sources` |
| `never_used_for_development` | Must be true for test recordings, with a truthful acquisition history |

Assign entire people to splits **before** model development. Every label, including unknown, needs observations in all three splits. The audit rejects missing videos, changed hashes, duplicate bytes, cross-split signer/session overlap and unequal label coverage. It never drops samples to make a split pass. Byte hashes cannot detect re-encoded duplicates; the human recording-group and identity audit must cover these and overlap between PopSign and Google ASL data. Signing variants must be reviewed by appropriate language experts before labels are merged.

## Individual training commands

These require a real, audited manifest. Do not run against the empty example. Nothing below downloads a corpus or changes the installed app models.

```powershell
$gvML = '.\.local\ml-venv\Scripts\python.exe'
& $gvML -m ml.pipeline audit --manifest .local/experiment/manifest.json
& $gvML -m ml.pipeline lock --manifest .local/experiment/manifest.json --output .local/experiment/lock.json
& $gvML -m ml.pipeline prepare --lock .local/experiment/lock.json --cache .local/experiment/features
& $gvML -m ml.pipeline train-shared --lock .local/experiment/lock.json --cache .local/experiment/features --architecture gru --epochs 10 --output .local/experiment/gru-base
& $gvML -m ml.pipeline finetune --lock .local/experiment/lock.json --cache .local/experiment/features --base .local/experiment/gru-base/candidate.pt --language isl --output .local/experiment/isl-adapter
& $gvML -m ml.pipeline finetune --lock .local/experiment/lock.json --cache .local/experiment/features --base .local/experiment/gru-base/candidate.pt --language asl --output .local/experiment/asl-adapter
& $gvML -m ml.pipeline export --checkpoint .local/experiment/isl-adapter/candidate.pt --language isl --output .local/experiment/isl.gvseq
& $gvML -m ml.pipeline inspect-pack .local/experiment/isl.gvseq
```

Stop if any command fails. Output files and run directories must be new; the pipeline refuses to overwrite them. `lock` fixes the manifest hash, source hashes, feature version, 85% pass mark, five-round maximum and one **percentage point** stopping threshold. This interprets the requested “under 1%” as an absolute top-1 improvement below 0.01, to be used in Step 3. A lock does not prove that human provenance assertions are correct. Changing a source file, a split or the manifest invalidates the experiment. Test files are content-hashed to verify integrity, but Step 2 never extracts their landmarks or predicts their labels.

These individual commands are building blocks. For the approved five-round protocol, use the experiment commands below, which account for architecture trials within the budget. Once a lock belongs to an experiment, standalone training commands reject it. Do not use test data to choose the architecture, thresholds or epoch count.

## Features and models

Feature version `holistic543-xy-visibility-shoulder-pts-v2` uses PyAV 16.0.1 and presentation timestamps for sampling. It respects publisher MP4 edit lists: encoded frame counts can include frames outside the playable edit, so comparing them to decoded frame counts falsely rejects valid clips. Corrupt frames, decoder errors, non-increasing timestamps, missing timing and incomplete playback endpoints stop extraction. Original videos are never rewritten. Version 1 feature caches and locks are incompatible and are retained as historical artifacts. Preparation can use up to four CPU workers; only train/validation rows are submitted.

[MediaPipe Holistic](https://chuoling.github.io/mediapipe/solutions/holistic.html) supplies 33 pose, 21 landmarks per hand and 468 face landmarks. The new contract retains all 543 points as XY plus visibility (1,629 values). It corrects image aspect ratio, centers at the shoulders and scales by shoulder width. Pose visibility is preserved; absent hand/face points have visibility zero. XY is deliberate: depths from the separate MediaPipe models have different origins. This does not claim full 3D normalization or view invariance.

Videos are sampled at 16 Hz. The complete isolated clip is resampled to at most 64 steps, with zero padding and a length tensor for shorter clips. Missing detections remain in the sample, including entirely failed tracks. Training alone applies speed variation (0.8–1.25), roll (±8°) and small coordinate noise. No automatic mirroring or random cropping is applied because either can change a sign's meaning. Native landmark-only datasets need a verified adapter matching this exact feature contract before use.

All three encoders project inputs to 96 channels. Options are a one-layer GRU, four dilated causal temporal convolution blocks, or a two-block/four-head Transformer. The encoder trains on the study's frozen language scope: ISL plus ASL, or approved ASL-only. Multilingual studies have separate label heads and equal language loss weight. Language fine-tuning freezes the encoder and updates a 16-channel residual adapter plus classifier. Each language has an explicit unknown class and a validation-selected confidence threshold. Missing hand tracks also produce unknown. This rejects some out-of-distribution input; it does not guarantee rejection of every unfamiliar sign.

Validation reports contain accepted top-1 on known signs, raw top-5 ranking among known labels, effective k, a confusion matrix including unknown, per-sign recall and unknown false acceptance. If fewer than five known classes exist, top-5 has limited meaning. Validation scores cannot earn PASSED status. Epoch selection uses mean accepted top-1 minus unknown false acceptance, on validation only.

## Pack and mobile boundary

Each `.gvseq` ZIP contains `model.onnx`, `labels.json` and `registry.json` with feature contract, checksum map, language, provenance hashes, confidence threshold and validation metadata. The first format bundles the encoder with one adapter for simple standalone loading. Checkpoints retain the shared base identity. A future download service could deduplicate shared encoders; there is no download service or deployment in Step 2.

[PyTorch ONNX export](https://docs.pytorch.org/docs/2.7/onnx.html) is checked against desktop ONNX Runtime numerically at three sequence lengths. `CandidateRuntime` is a developer-only offline reader, not a live-app endpoint. Registry status is always NOT TESTED, supported signs is empty, and an edited PASSED/enabled flag is rejected. SHA-256 detects accidental corruption; packs are not cryptographically signed for third-party distribution yet.

[ONNX Runtime supports Android and iOS](https://onnxruntime.ai/docs/tutorials/mobile/), but this project remains a laptop app. Phone camera extraction, packaging, speech, performance and accuracy need a real mobile implementation and device tests. An ONNX export alone does not establish phone compatibility or speed. No phone performance claims are made here.

## Step 3: bounded experiments

For a reviewed unsplit inventory, use `split` to assign complete people to train, validation and test (approximately 60/20/20 per language). It selects test signers only when every supplied recording for that person is declared unused in development. All samples and labels must remain. It refuses to resplit an already assigned manifest and fails if class coverage cannot be satisfied. People shared across languages receive one global assignment. Human identity and exposure-history assertions still require evidence.

After supplying real data, use this sequence from the project root. Stop on any error:

```powershell
$gvML = '.\.local\ml-venv\Scripts\python.exe'
& $gvML -m ml.pipeline split --inventory .local/experiment/inventory.json --output .local/experiment/manifest.json
& $gvML -m ml.pipeline audit --manifest .local/experiment/manifest.json
& $gvML -m ml.pipeline lock --manifest .local/experiment/manifest.json --output .local/experiment/lock.json
& $gvML -m ml.pipeline prepare --lock .local/experiment/lock.json --cache .local/experiment/features
& $gvML -m ml.pipeline experiment-start --lock .local/experiment/lock.json --cache .local/experiment/features --output .local/experiment/rounds --epochs 10
& $gvML -m ml.pipeline experiment-run .local/experiment/rounds
& $gvML -m ml.pipeline experiment-status .local/experiment/rounds
& $gvML -m ml.pipeline experiment-final .local/experiment/rounds
```

`experiment-start` freezes the budget, feature hashes and plan before training. Each language receives at most five attempted candidate rounds, including interrupted or failed attempts. A complete candidate round fits/reuses a shared encoder and fine-tunes one language adapter, then evaluates validation only. A language stops when accepted top-1 improves by less than one percentage point over its prior best. Exactly one percentage point continues. Reaching 85% on validation does not certify a pass. The saved state derives from append-only round records; a second process cannot operate on the same experiment simultaneously.

The candidate schedule is GRU, TCN, Transformer, then two attempts with that language's best architecture. Early stopping takes precedence, so some architectures may remain untested. Later rounds use validation confusion/recall to raise loss weights up to 2 for difficult classes; no samples are dropped. Rounds four and five reduce the learning rate. Each newly needed base trains on the fixed corpus and language scope; validation selection uses only languages that are still active. Stopped language adapters are never refitted or reselected.

Rerunning `experiment-run` resumes at the next unused attempt after an interruption, retaining any completed language results. An incomplete shared-base directory is retained and cannot be overwritten; if that architecture is needed again, the run stops for inspection rather than erasing it. Failed runs consume budget and remain in the history. No successful candidate means final scoring is unavailable. Do not edit the journals or restart on the same test recordings to obtain extra rounds. The workspace ledger `.local/ml-protocol.sqlite3` reserves exact test-video hashes, blocks reuse under another lock, and prevents reserved test data entering training. It cannot detect renamed/re-encoded derivatives without the manifest's verified recording groups, or prevent deliberate deletion/editing of the program and ledger by a filesystem owner.

`experiment-final` requires every language in the frozen study scope to have stopped with a selected candidate. It exports and hashes all selected ONNX packs and freezes their thresholds **before** decoding any test video. All subsequent training entry points for that experiment close. Every test clip contributes to the denominator, including tracking failures; undecodable files stop scoring without a partial accuracy claim. Predictions are recorded with model/source hashes. An interrupted final evaluation resumes only with the identical models and data, reusing verified completed predictions. A completed final score is returned without running the test again. No thresholds or weights are changed using test results.

The final report contains accepted top-1, raw known-label top-5 with effective k, confusion matrix, per-sign recall, per-signer counts and unknown false acceptance. A real-data language passes only at top-1 >= 0.85. The report retains all evaluated classes even if individual signs perform poorly. It separately lists signs reaching 85% recall; no sign is advertised as supported or enabled here. A software-fixture manifest always remains NOT TESTED, even with perfect fixture scores. Packs remain disabled pending Step 4 app tests and release review. Do not use final results for another training round on that test set.

## Next checkpoint

The [development-data expansion](asl-development-v3-results.md) acquired 386 additional clips, bringing the available development inventory to 527 training and 36 validation clips. All earlier development rows were retained. No fresh independent final group was verified: PopSign v2.1 renamed IDs match v1 recording timestamps for these labels, and alternate corpora require sign-variant and participant-overlap review. The inventory intentionally lacks a final split and cannot pass the training audit. No new training or activation occurred; see the [source review](../datasets/multilingual/asl-fresh-evidence-2026-12-11.json) and [verification](asl-development-v3-verification.json).

Step 3 now uses the approved ASL-only learning gate; no user dataset path is pending. Step 4 still requires real app video input, false detections, crashes and latency checks. A pilot score alone does not establish release readiness, commercial rights or whole-language support. Only passed packs with adequate evidence and rights may enter the new release, marked beta pending Deaf-signer review. Existing legacy features remain available during this staged development; they have not passed the new protocol.
