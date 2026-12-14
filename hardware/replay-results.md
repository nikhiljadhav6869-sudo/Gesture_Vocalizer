# Camera replay and simulated glove check

14 December 2026 · Windows · Edge · Installed laptop models

**Recognition varied across runs.** In three runs, the simulated board acknowledged all 13 captions that appeared. Each caption matched the expected language and text and triggered a speech start event. The second run missed Hello and Book within the 18-second deadline. Both had empty board logs and no camera error. The cause of the recognition variation is unresolved.

## Time to the first visible caption

Each cell gives milliseconds from starting video playback. The video can loop, so each value includes time spent signing and any repeats.

| Clip | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| ISL Hello | 1549 | Miss | 4369 |
| ISL Thank you | 1144 | 10210 | 1193 |
| ASL Book | 1025 | Miss | 997 |
| ASL Drink | 1392 | 13451 | 1422 |
| ASL Shhh | 1632 | 1717 | 8905 |

The same five ASL Apple control videos ran three times. All 15 trials produced predictions and zero captions, speech events or board messages. No browser crash was observed. Physical camera, USB, Bluetooth, display and vibration behavior remain unverified.

## Evidence and scope

Run `node tests/replay.cjs isl asl --glove --apple-controls` with the [local replay setup](../README.md#apis-and-tests). The app processed prerecorded webcam input through its normal frame, prediction and speech paths. The browser simulated Web Serial and board acknowledgements. Model IDs were unchanged between the second and third reports.

- ISL model ID `e734887e71af95a8a027f60441dcc91bf55a6963b05fe93d9cef30306a0afbb8`
- ASL model ID `a156aa73ce88a7e7310f6fca53020e392a1d094e954812ce01a46f19962889e3`

Run 1 timings came from console output. The initial test checked board delivery but saved results before attaching board messages. The second report is stored locally in `.local/replays/second-glove-replay-20261214.json`. Run 3 separated recognition and board status and saved `.local/replays/browser-isl-asl-glove-1797272231713.json`. The recorder changed between runs. The model, thresholds, video inputs and deadline stayed the same.

The known clips were selected for earlier successful recognition, and all three runs reused the same recordings. These checks cannot measure unseen-signer accuracy or qualify a new sign for release. No training or scoring of the locked research study was performed.
