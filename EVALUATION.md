# Gesture Vocalizer verification

## ASL Shhh and sustained Drink

The [development comparison](focus-validation.json) against commit `e50b91f` counts the first confirmed caption per recording. Misses count as incorrect. The small ASL validation sample reached **23/26 (88.5%)**. The wider sample of known signs reached **234/312 (75.0%)**. Both samples informed development. The 85% target on previously unseen signers remains unverified. The [data review](ml/asl-development-v3-results.md) explains why a new independent test is still needed.

| Development recordings | Before | After |
| --- | ---: | ---: |
| ASL validation, Book | 7/10 | 7/10 |
| ASL validation, Drink | 9/10 | 10/10 |
| ASL validation, Shhh | 4/6 | 6/6 |
| ASL validation, all known signs | 20/26 (76.9%) | 23/26 (88.5%) |
| ASL validation, false captions | 0/24 | 0/24 |
| Added ASL training recordings, correct | 226/312 (72.4%) | 234/312 (75.0%) |
| ASL training controls, false captions | 2/153 | 2/153 |
| ISL validation, correct | 6/6 | 6/6 |
| ISL validation, false captions | 0/39 | 0/39 |

The three validation misses were all Book. Across the 312 added training recordings, the app recognized 70/104 Book, 74/104 Drink and 90/104 Shhh. Two Drink recordings still triggered Book, and one Shhh triggered Drink. The 153 controls combine 74 added controls with all 79 earlier training controls in the development inventory. Two Airplane recordings triggered captions, one Drink and one Shhh. The comparison checks that training samples do not repeat the same file by content hash.

When Shhh leads, the app can also check vertical fingertip separation. This requires the same hand near the center of the face twice, with a straight upward index finger above all three other fingertips. For an ambiguous Drink, the same wrist must be centered near the mouth in at least three of the last four active frames. Both the standard and finger-aware comparisons of those frames must agree on Drink and pass the margin threshold. The original distance limits and two consecutive confirmations still apply. The installed weights and vocabulary are unchanged. No locked test clips were scored.

The running app reproduced all 560 offline first-caption decisions using cached landmarks rounded to four decimals. This included 50 ASL validation replays, 45 ISL validation replays, 312 added known-sign clips and 153 training controls. The two languages reuse some clips as controls. This verifies consistency with the prediction API. It does not test physical webcam capture or mean all 560 captions were correct.

### Reproduce the current comparison

Run in the original workspace with the local development recordings. The preparation commands verify source files and reuse cached features. For the original development checks only, skip preparation and omit `--probe`.

```powershell
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare --followup
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare --remaining
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare --controls
.\.venv\Scripts\python.exe -m scripts.validate_live --focused --probe
```

## Previous comparison of ASL Book and Drink

The [development report](separation-validation.json) compares the first confirmed caption per recording against commit `0880a68`. A missing caption on a known sign counts as a miss. No model weights, labels or confidence thresholds changed.

| Development recordings | Before | After |
| --- | ---: | ---: |
| Book validation, correct | 6/10 | 7/10 |
| Drink validation, correct | 8/10 | 9/10 |
| Shhh validation, correct | 4/6 | 4/6 |
| All ASL validation, correct | 18/26 (69.2%) | 20/26 (76.9%) |
| ASL validation, false captions | 0/24 | 0/24 |
| Additional ASL training clips, correct | 221/312 | 226/312 |
| Drink mistaken for Book in those clips | 3/104 | 2/104 |
| Additional ASL training controls, false captions | 1/74 | 1/74 |
| ISL validation, correct | 6/6 | 6/6 |
| ISL validation, false captions | 0/39 | 0/39 |

The new comparison runs only after at least four active frames, when the existing checks leave Book or Drink below its required lead over the runner-up. A Book retry requires the same open hand in the last three observations, with at least one wrist position close to the center. A Drink retry requires a Drink lead and curled middle, ring and little fingers near the mouth. The second ranking includes finger reach and spacing. It must agree with the handshape evidence, pass the existing distance and margin checks and go through the usual two confirmations.

The additional sample covers all 386 added training videos, grouped by recording order per participant and source word. The first two groups contain all 74 unrelated gestures. The remaining 156 recordings only contain known signs. The three groups share signers. Across them, four missed Drink captions were recovered and one Drink previously called Book was corrected. Two Drink clips still triggered Book, one Shhh triggered Drink and one Airplane triggered Shhh. Delaying early Book captions lost correct matches, so that rule was excluded.

The running app matched the offline decisions on 481 replays using cached landmarks rounded to four decimal places. This covered 50 ASL validation replays, 45 ISL validation replays and the 386 added ASL training clips. Some controls reuse the other language's recordings. This check did not exercise the physical camera. Development data informed the changes. The locked test set was untouched, and the 85% target on new signers remains unverified.

### Reproduce the separation comparison

Use the original local development data. The preparation commands check the recording hashes and reuse cached features. Skip them and omit `--probe` for just the original validation and training checks.

```powershell
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare --followup
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare --remaining
.\.venv\Scripts\python.exe -m scripts.validate_live --separate --probe
```

## Previous ASL Book and false captions

The [Book report](book-validation.json) compares first confirmed captions against commit `3b1e1ec`. Missing a known sign counts as a miss. The app still requires two confirmations. No installed labels, model weights or acceptance thresholds changed.

| Development recordings | Before | After |
| --- | ---: | ---: |
| Book validation, correct | 5/10 | 6/10 |
| All ASL validation, correct | 17/26 | 18/26 |
| ASL validation, false captions | 0/24 | 0/24 |
| First training sample, Book correct | 16/26 | 17/26 |
| First training sample, false captions | 3/38 | 0/38 |
| Second training sample, Book correct | 14/26 | 18/26 |
| Second training sample, false captions | 3/36 | 1/36 |
| ISL validation, correct | 6/6 | 6/6 |
| ISL validation, false captions | 0/39 | 0/39 |

The tracker saw at most one hand at a time in all five missed Book validation clips. When the original result is inconclusive, two observations of the same open hand can trigger a second comparison using the last three active frames. This comparison limits the effect of unusually large fingertip distances in both the input and the reference examples. It must rank Book first, pass the existing margin and background checks, and meet the short-window distance limit of 0.10.

Drink now requires recent evidence of a wrist near the face. The app also rejects specific repeated finger positions that caused Airplane to trigger Drink or Shhh. In the second sample, one Airplane still triggered Shhh. The same two known signs were misclassified before and after the update. One Drink triggered Book and one Shhh triggered Drink.

The two training samples use the first and second available recording IDs per participant and word in the added ASL v3 training data. They contain different recordings and share signers. Development results informed these rules. The locked test set was untouched and the 85% unseen-signer target remains unverified.

The running prediction API matched the offline first-caption decisions on all 50 ASL and 45 ISL validation replays and all 10 changed training replays. This check used stored landmarks rounded to four decimals and did not exercise a physical webcam.

### Reproduce the Book comparison

Run in the original workspace with the local training videos and cached development data. For just the original validation and training checks, skip preparation and omit `--probe`.

```powershell
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare --followup
.\.venv\Scripts\python.exe -m scripts.validate_live --book --probe
```

## Previous ASL Shhh and Drink update

The [development report](refined-validation.json) compares the first confirmed caption per recording with commit `962feaa`. A missing caption on a known sign counts as a miss. The matrices use actual labels as rows and predictions as columns. Unknown includes both unrelated gestures and silence on the corresponding axes.

| Recordings | Before | After |
| --- | ---: | ---: |
| ASL validation, correct | 16/26 (61.5%) | 17/26 (65.4%) |
| ASL validation, false captions | 0/24 | 0/24 |
| ISL validation, correct | 6/6 | 6/6 |
| ISL validation, false captions | 0/39 | 0/39 |
| Additional ASL training clips, correct | 56/78 | 57/78 |
| Additional ASL training clips, false captions | 5/38 | 3/38 |

Shhh improved from 3/6 to 4/6 in validation. Book stayed at 5/10 and Drink at 8/10. If Shhh leads but misses the margin, a second comparison adds finger reach and fingertip spacing to the distance. Both comparisons must pick Shhh and pass the background and handshape checks. The second must pass the existing distance and margin limits. Drink now requires at least one of its two near-face observations to put the same wrist within half a shoulder width horizontally of the nose. Both signs still require consecutive confirmations.

The additional sample uses the first added training ID per participant and word from the [development inventory](ml/asl-development-v3-acquisition.json), covering 26 participants. The remaining errors on unrelated gestures were Hat called Drink once and Airplane called Drink once and Shhh once. Both development sets informed rule selection. The locked test was untouched. These counts cannot establish the 85% unseen-signer target.

The local prediction API reproduced the offline first-caption decisions on all 166 ASL and 45 ISL replays using cached landmarks rounded to four decimals. This checks consistency with the evaluation code. It does not test webcam capture or establish that every caption was correct.

### Reproduce in the original workspace

Use the original development clips, cached landmarks and local ASL v3 inventory. The preparation step verifies the inventory and clip hashes and reuses cached features.

```powershell
.\.venv\Scripts\python.exe -m scripts.live_probe --prepare
.\.venv\Scripts\python.exe -m scripts.validate_live --refined --probe
```

Omit `--probe` and skip preparation to use only the original development data. Running without either flag reproduces the historical comparison below.

## Previous startup and live recognition update

The revised Windows launcher passed `Start-GestureVocalizer.cmd --check` after the old Python installation disappeared. It validated both bundles and ran a blank frame through MediaPipe without accessing the webcam. The normal launcher also served the new browser build.

The five installed sign labels and weights are unchanged. The live recognizer now allows the first of two confirmations to come from a three-frame prefix when the distance is at most 0.10. The existing margin, handshape and rejection checks still apply. Drink also requires two recent observations of the same wrist near the face and below the nose. A half-second interruption clears incomplete live matches.

### Development comparison

| Measure | Previous | Revised |
| --- | ---: | ---: |
| ASL Book | 4/10 | 5/10 |
| ASL Drink | 7/10 | 8/10 |
| ASL Shhh | 3/6 | 3/6 |
| ASL known clips | 14/26 (53.8%) | 16/26 (61.5%) |
| ASL false captions on controls | 1/24 | 0/24 |
| ISL known clips | 6/6 | 6/6 |
| ISL false captions on controls | 0/39 | 0/39 |

Run `python -m scripts.validate_live` with the original cached development data to reproduce the [counts and bundle IDs](live-validation.json). This compares first confirmations at the target eight samples per second. Controls include native idle and unknown clips, other-language signs and additional handshape controls. The data informed these changes. In particular, one Hat recording was mistaken for Drink. ISL session labels do not prove separate signer identities.

An additional diagnostic excluded each training signer's own templates while checking that person's recordings. Correct ASL matches rose from 38/62 to 42/62 and ISL matches rose from 22/24 to 23/24. The calibration parameters were shared across folds. No new incorrect captions appeared in this comparison. The diagnostic and validation counts cannot certify accuracy on unseen people. The closed neural-model study and its 85% release requirement are unchanged.

### Browser replays

Each run used the same five previously selected sign videos and five Apple controls with the installed models and a simulated serial board. Timing and system load varied. An unscored control with no prediction does not count as a successful rejection. The two-second option processes a short sample in memory, while normal live replay can loop each video for up to 18 seconds.

| Local replay file suffix | Known captions | Controls with predictions and no caption | Observations |
| --- | ---: | ---: | --- |
| 1797617922699 | 0/5 | 0/5 | Slow processing. No predictions on any clip. |
| 1797618290541 | 1/5 | 5/5 | Shhh appeared twice during looping playback while waiting for speech. The delivery check failed. |
| 1797706112398 | 1/5 | 4/5 | Only Shhh matched. Four known clips and one control had no predictions. |
| capture-1797706289413 | 4/5 | 5/5 | The initial capture missed Hello. |
| capture-1797706395301 | 4/5 | 5/5 | With asynchronous JPEG encoding the missed sign was Shhh. All four captions reached the simulated board and started speech. |
| 1797706523716 | 4/5 | 5/5 | Final live replay missed Book despite 12 predictions. Hello took 12.89 s including loops, Thank you 1.30 s, Drink 1.78 s and Shhh 1.69 s. |

Reports are saved in `.local/replays/browser-isl-asl-glove-*.json`. These runs are integration checks. They do not measure physical glove latency or independent live signing accuracy.

## Earlier installed bundle measurements

The installed ISL model has **2 target signs**. The ASL model has **3 target signs**. Both ran from the same local React/FastAPI application on Windows x64 with an Intel Core i5-13420H CPU, Python 3.12.16, MediaPipe 0.10.21 and Microsoft Edge 158. The measurements below use the bundled models.

## Held-out prerecorded recognition

One trial is one clip. At 8 samples per second, the evaluator applies the signing-space filter, rolling window, class-specific distance and separation thresholds, then the required consecutive matches. The first confirmed prediction is scored. A missed confirmation counts against recall. Precision includes false utterances on negative clips. Small sample sizes and the use of intermediate evaluation results during development limit generalization.

| Language | Sign | Correct / positive clips | Precision | Recall |
| --- | --- | ---: | ---: | ---: |
| ISL | Hello | 5 / 6 | 100% | 83.3% |
| ISL | Thank you, two-handed | 3 / 6 | 100% | 50.0% |
| ASL | Book, one-handed PopSign variant | 6 / 10 | 100% | 60.0% |
| ASL | Drink, moving | 5 / 10 | 71.4% | 50.0% |
| ASL | Shhh, held index finger at the lips | 4 / 6 | 100% | 66.7% |

| Language | Train / validation / test clips | Idle clips activated | Other-sign clips activated | Confusions |
| --- | ---: | ---: | ---: | --- |
| ISL | 36 / 11 / 21 | 0 / 3 | 0 / 6 | No incorrect first utterances in this split. Four target clips were missed. |
| ASL | 62 / 36 / 35 | 0 / 3 | 1 / 6 | One Book became Drink. One unfamiliar-sign control also became Drink. |

ASL splits contain 26 training, 8 validation and 8 test signers with disjoint publisher-assigned IDs. ISL uses six manually matched recording groups across the three source glosses. Three groups are for training, one for validation and two for testing. Repeated takes of a group stay together. The ISL release lacks independently verifiable participant IDs. [ISL grouping notes](datasets/isl/ATTRIBUTION.md)

ISL other-sign controls show Alright, which also has background rejection exemplars from training groups. ASL uses Airplane and Hat as unfamiliar-sign controls. The idle samples are short resting intervals extracted from videos in their original splits. False activations over a full day or a conversation have not been measured.

## False-caption comparison

**Current ASL handshape check.** The ASL model now requires clear index-finger extension before it confirms Shhh. Thresholds were derived from the original Shhh training clips and selected using native validation signs plus eight separate Apple/Tree validation recordings. The earlier Apple/Tree test set was known during development and serves as a regression check.

| ASL test | Before the handshape check | With the handshape check |
| --- | ---: | ---: |
| Apple clips triggering any false caption | 4 / 5 | 0 / 5 |
| Tree clips triggering any false caption | 3 / 5 | 3 / 5 |
| New Nose or Duck clips triggering a false caption | 4 / 8 | 4 / 8 |
| Original target recordings correctly captioned | 15 / 26 | 15 / 26 |
| Additional target recordings correctly captioned | 3 / 9 | 3 / 9 |
| Additional target recordings given the wrong caption | 2 / 9 | 1 / 9 |

The nine additional clips contained three examples of each supported ASL sign. Each sign was correctly recognized once. One Book was captioned Drink and five recordings received no caption. The stricter check eliminated one Drink-to-Shhh confusion by abstaining. Among the eight new negative clips, three Nose and one Duck still triggered captions. The follow-up test clips are distinct from calibration clips and use publisher-assigned test signers. [Data selection and reproduction](datasets/handshape/ATTRIBUTION.md)

**Earlier background-rejection release.** The following comparison documents the preceding update before adding the ASL handshape check.

The updated models use examples of unsupported movements to suppress a caption when the sequence more closely resembles a background example. ISL uses 60 usable ASL training templates and ASL uses 24 ISL training templates. Each model still emits only its own vocabulary. We selected the rejection ratio using validation clips from both corpora. The native class thresholds and confirmation timing came from the original calibration.

| Model and held-out input | Clips | Previous false captions | Updated false captions |
| --- | ---: | ---: | ---: |
| ISL receiving ASL Book, Drink or Shhh | 26 | 4 | 0 |
| ASL receiving ISL Hello or Thank you | 12 | 5 | 1 |
| ISL receiving new Apple or Tree recordings | 10 | 3 | 2 |
| ASL receiving the same Apple or Tree recordings | 10 | 7 | 7 |

All five supported signs retained their previous correct counts on the native test split. One ISL Hello still triggered ASL Drink. Among the new words, two Tree recordings triggered ISL Hello. Four Apple recordings triggered ASL Shhh. Three Tree recordings triggered ASL Drink or Book. Recognition remains unreliable for movements outside the small vocabulary.

Apple and Tree were excluded from calibration for that earlier release. Its ten test clips were fixed before comparing candidate predictions. The earlier cross-language test recordings had already been examined during development. The current ASL release uses separate Apple and Tree validation clips. Run `python -m scripts.audit_rejection asl --prepare --handshape-audit` to reproduce the current results. [Original control data](datasets/audit/ATTRIBUTION.md)

## Timing and speech

The offline evaluator measured median classifier computation of **0.70 ms for ISL** and **0.36 ms for ASL** on windows reaching classification. Clip-start-to-first-confirmation medians on the recorded 8 Hz timeline were **1.06 seconds for ISL** and **1.25 seconds for ASL**. These measurements exclude live tracking, browser scheduling and speech.

A separate Edge test supplied actual held-out video pixels as the webcam stream. It exercised JPEG capture, local hand/body/face tracking, model prediction, confirmation, caption rendering and the device speech engine. The updated models were tested on the same five selected held-out clips as the earlier release. These selected clips demonstrate integration and do not estimate accuracy.

| Language | Expected and observed caption | Replay start to observed caption | Local English speech |
| --- | --- | ---: | --- |
| ISL | Hello | 12.65 s | Playback start event |
| ISL | Thank you | 1.14 s | Playback start event |
| ASL | Book | 1.02 s | Playback start event |
| ASL | Drink | 1.41 s | Playback start event |
| ASL | Shhh | 4.08 s | Playback start event |

The replay source loops and the app samples at the rate the CPU can process. Long waits can include additional passes. The first trial includes tracker initialization. Each duration ends when the browser test observes the caption. All five native speech requests produced a playback-start event. Three local English voices were available. Speaker audibility and Hindi audio were not independently verified.

The same browser session replayed all five Apple test recordings for two clip durations plus a half-second each. The backend returned 48 successful prediction responses. All five replays produced zero captions and zero speech requests.

## Physical webcam and regression checks

- A separate Edge session opened the laptop webcam at **640 × 480**, observed a live video track, stopped the camera and verified the preview released its stream. This check saved no images.
- Live signing by an independently identified human participant and physical capture-to-caption latency remain unmeasured. Prerecorded browser replays supplied the real recognition and speech checks.
- **Fourteen Python tests passed.** Coverage includes sustained index extension, exclusion of a resting second hand, rejection-only background matching, training-split enforcement, distinct language catalogs, missing and corrupt bundles, rejection of a model under the wrong language, invalid input, tracker overload, low light, no signer, reflection, confirmation, local request origins the complete personal shortcut API lifecycle and simultaneous attempts to activate similar shortcuts.
- **Browser workflow tests passed** with controlled model, camera and voice fixtures. Checks covered keyboard-accessible launch choices, no early camera request, permission denial, uncertain movements, a held sign speaking once, deliberate repetition, an in-flight prediction during a language switch, canceled speech, switched voice preferences, camera release, mute, captions, transcript clearing, search, mobile width and a fresh language choice on reload.
- The TypeScript type check, production frontend build and locked dependency install passed. The local root page returned HTTP 200.

The camera recovery browser check simulated a stalled frame request and a stalled prediction request. Each released the stream after the 15-second limit and showed a retry message. Starting again restored captions and speech dispatch, while results released from the earlier session remained silent. A manual stop also prevented a later timeout message. Camera and inference responses were controlled fixtures for this check. The regular browser workflow and guided trials passed after this change.

Model recovery was tested in both ISL and ASL with controlled browser responses. A missing model at launch kept prediction inactive. A model disappearing during recognition stopped the camera and updated readiness. Restoring availability and selecting Check again allowed recognition to resume. A replacement model's first response was discarded, and recognition resumed after refreshing the profile and restarting the camera.

After adding the model-version guard, the real ASL Book replay check failed to observe its expected caption outcome in one five-second rest trial. A repeat passed both the rest and Book prompts using the installed recognizer. The initial failure's cause was not established. The guided replay remains sensitive to recognition variability.

## Personal shortcut verification

An Edge session used synthetic hand landmarks, a simulated speech voice and a temporary profile with the real shortcut API, database and recognition logic. It recovered from a two-second recording with no usable frames, taught a phrase, rejected a second movement that was too similar, then recognized the renamed original and dispatched it to speech. The test also verified language isolation and deletion. A separate concurrency test submitted two similar shortcuts simultaneously. Exactly one was saved, and both it and a subsequently added distinct shortcut were recognized.

## Guided webcam check

The browser workflow test covered a complete guided check with controlled camera and model responses, including an interrupted trial, an empty view, a confirmed sign, an unfamiliar movement, a false activation and a JSON download. The empty view required a retry. Switching signing languages started a fresh check.

A separate browser run sent a looping held-out ASL **Book** video through the installed tracker and recognizer. Deliberately playing it during the rest prompt produced a **False activation** result. During the Book prompt the report recorded **Matched**, with the first confirmation 4.13 seconds from trial start and 117 ms from sampling the final frame. Both exported trials identified the same installed model. This checks prompt scoring on a replay. Recognition accuracy with a person following the prompts on a physical webcam still needs direct measurement.

Per-split measurements and validation results are also inside each installed model archive in `evaluation.json`. Setup and test commands are in the [README](README.md).
