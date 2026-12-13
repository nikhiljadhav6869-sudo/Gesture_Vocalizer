# ASL-only learning gate — 2026-12-10

**FAILED: 26 of 45 known-sign test clips were recognized correctly (57.78%), below the fixed 85% target.** No new sign is enabled. The existing app, its five legacy signs and personal gestures are unchanged; they have not been certified by this study.

## Final results

The final set contains 62 original PopSign recordings from five publisher participant IDs absent from the inspected prior development history. All recordings were retained: 45 known signs and 17 unknown controls. Participant identity evidence comes from publisher IDs, not independent identity verification.

| Candidate sign | Correct / test clips | Recall | Meets 85% |
| --- | ---: | ---: | --- |
| Book | 3 / 15 | 20.00% | No |
| Drink | 11 / 15 | 73.33% | No |
| Shhh | 12 / 15 | 80.00% | No |
| All known signs | 26 / 45 | 57.78% | No |

Top-5 is 97.78% (44/45), with effective k=3 because only three known labels exist. This is not a useful measure of classification quality for this vocabulary; one known clip failed the hand-track usability gate. Unknown false acceptance is 0/17 on these controls. This small sample does not demonstrate rejection of all unfamiliar signs or movements.

Confusion matrix: rows are actual labels, columns are final decisions after the frozen confidence and hand-track gates.

| Actual / predicted | Unknown | Book | Drink | Shhh |
| --- | ---: | ---: | ---: | ---: |
| Unknown | 17 | 0 | 0 | 0 |
| Book | 3 | 3 | 2 | 7 |
| Drink | 4 | 0 | 11 | 0 |
| Shhh | 0 | 3 | 0 | 12 |

Book was most often confused with Shhh. The full report also contains per-person counts: correct known clips were 6/9, 3/9, 5/9, 6/9 and 6/9 across the five participants. These test results describe the closed study; they must not be used to refit or choose another model on this test set.

## Frozen procedure and model selection

Training used 141 clips from 26 people; validation used 36 clips from eight other people. Test people were separate from both. The final clips were selected by a fixed filename rule before downloading or scoring, without model scores. The new encoder used PopSign alone and inherited no ISL500-trained weights. Source attribution and the reviewed CC BY 4.0 license evidence are retained in the report; the publisher is [PopSign](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html).

Each fit had 40 epochs. Class balancing used training counts; augmentation and checkpoint/threshold selection used only development data. The maximum was five candidate rounds, with stopping when improvement fell below one percentage point.

| Round | Architecture | Accepted validation top-1 | Unknown false acceptance |
| --- | --- | ---: | ---: |
| 1 | GRU | 84.62% (22/26) | 0/10 |
| 2 | TCN | 76.92% (20/26) | 0/10 |

The loop stopped after round 2 under the saved rule. The Transformer was not trained. The GRU and its 0.50 confidence threshold were frozen and exported to ONNX before any final test decoding. There were four training fits in total: two encoders and two language adapters.

Unlike the original pilot, this model recognizes some known signs. The studies use different final cohorts, so their scores are not a controlled estimate of the effect of any individual training fix. The validation-to-test gap and five-person test cohort limit generalization claims. No app-camera, mobile, continuous-signing or Deaf-signer validation was performed in this phase.

## Evidence and resume command

* [Machine-readable final report](asl-only-v2-report.json): scores, confusion matrix, per-person counts, source terms and all 62 prediction hashes.
* [Verification](asl-only-v2-verification.json): the completed report replayed identically with test video decoding prohibited; the historical pilot's protected artifacts were unchanged.
* [Study record](asl-only-study.json): fixed scope, completed rounds and checkpoint.
* Local model, immutable split and prediction journals: `.local/asl-only-v2`. These working files are excluded from Git; their hashes are preserved in the report.

From the original workspace, this command verifies and displays the completed report without retraining or rescoring test videos:

```powershell
.\.local\ml-venv\Scripts\python.exe -m scripts.study_asl_only run
```

## Next checkpoint

The planned additions Water, Food, Please, Hello and Thankyou remain metadata-only candidates, not trained or supported. Vocabulary expansion and app activation are on hold because this learning gate failed. The proposed next phase is to enlarge the development corpus for the existing three signs and verify a fresh independent final cohort before another approved study. Preserve both closed studies and their test sets. ISL expansion remains deferred. No physical gesture teaching is needed to review this result.
