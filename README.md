# Gesture Vocalizer

Repository: [nikhiljadhav6869-sudo/Gesture_Vocalizer](https://github.com/nikhiljadhav6869-sudo/Gesture_Vocalizer). The upload destination is also saved in [repository.json](repository.json) and Git remote `origin`. The initial project branch is `codex/initial-upload`.

For future requested uploads, review `git status`, stage the intended changes, commit with a descriptive message, and run `git push origin codex/initial-upload`. Dependencies, raw corpora, personal databases and local research working files are excluded by `.gitignore`; source, setup instructions, installed legacy app models, reference assets, data manifests and research reports are included. `.local` paths in research reports refer to the original workspace and are provenance references, not files available in a fresh clone.

Gesture Vocalizer is a local webcam app for a small vocabulary of isolated ISL and ASL signs. React and TypeScript provide the interface. FastAPI, MediaPipe Holistic and separate temporal classifiers run on the laptop CPU. The installed models, reference videos, fonts and interface assets are included in the project.

## Launch in this workspace

From PowerShell in the project folder, run:

```powershell
.\Start-GestureVocalizer.cmd
```

This opens the default browser, reusing the local service if it is already running. The default address is [127.0.0.1:8765](http://127.0.0.1:8765/). To run in a terminal without opening a browser, use `.\.venv\Scripts\python.exe run.py`. Use Ctrl+C in the server terminal to stop it.

Run `.\Start-GestureVocalizer.cmd --check` to verify startup without opening a browser or the webcam. This checks the frontend entry point, both language bundles and MediaPipe processing of a blank frame. Normal startup prepares the tracker in the background during language selection.

## Set up a fresh checkout on Windows

Use 64-bit CPython **3.12**, Node.js **24 LTS** and a browser with webcam support such as Edge or Chrome. An internet connection is needed for dependency installation. The model bundles are under `models/isl/model.gv` and `models/asl/model.gv`. Normal recognition works offline.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm install --global pnpm@11.25.0
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend run build
.\Start-GestureVocalizer.cmd
```

For other systems with a compatible MediaPipe wheel, use `python3.12 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, the same frontend commands, and `.venv/bin/python run.py --open`. Windows x64 is the verified platform.

## Use the app

1. Choose ISL or ASL on the launch screen. The workspace shows the loaded language and model readiness.
2. Open **Sign library**, choose a sign, watch its reference and select **Practice this sign**. The library and practice targets follow the active language.
3. Select **Start camera**. Face a light source and keep your head, shoulders and hands visible. Sign one word at a time in the upper-body signing space. The mirror control flips the preview only.
4. A confirmed sign adds an English caption and transcript entry. Hold the sign and it speaks once. Rest your hands briefly before repeating it. Speech output can use English or a provided Hindi translation independently of the signing language. The voice list shows matching device-local voices. A missing local voice leaves captions available.
5. **Switch signing language** releases the webcam, cancels speech and clears the session. Select the new language and start the webcam again. Voice and mute preferences carry across that switch.

If the preview says tracking is slow, choose **Capture one sign** under the live camera in standard mode. Start signing when “Sign now” appears. The browser samples up to 16 frames over two seconds and checks them in order. Rest your hands while the frames are processed. **Stop camera** cancels a pending result. Automatic recognition resumes after the check. This option temporarily holds JPEGs in memory and never saves them to disk.

The application supports isolated words. Fingerspelling and continuous sentence translation are outside its implemented vocabulary. See [evaluation results](EVALUATION.md) before relying on the recognizer.

## Connect an optional ESP32 glove

Use the [wiring and firmware guide](hardware/README.md) to set up USB or Bluetooth Classic serial. In desktop Edge or Chrome, select **Live recognition → Glove & display → Connect hardware**. You can calibrate five finger sensors, check wrist motion, test the speaker and send confirmed English captions to an OLED with optional LED and vibration feedback. Personal shortcuts require a separate opt-in. The laptop webcam remains the only camera. Glove readings are for monitoring and calibration and do not change which signs the app recognizes.

## Check recognition with your webcam

For standard signs, a close match from three active frames can start the confirmation count. Both installed languages require two consecutive matches. When ASL Shhh has a narrow lead, the app checks finger reach and fingertip spacing before accepting it. ASL Drink requires two recent observations of the same wrist below the nose and within 0.85 shoulder widths of it. At least one must also be within half a shoulder width horizontally. Personal shortcuts and installed bundles are unchanged.

For ASL Book, if the hands overlap and only one is tracked, the app can retry a short sequence when it sees the same open hand twice. It also checks recent wrist position for Drink and rejects some handshapes previously mistaken for Drink or Shhh.

When Book or Drink has a narrow lead, the app can recheck finger reach and spacing after at least four active frames. It looks for a sustained open hand near the center for Book, or curled fingers near the mouth for Drink.

For Shhh, the app also checks how high a straight index fingertip sits above the other fingertips near the face. For an ambiguous Drink, it can check the last four observations if the same wrist stays near the mouth.

Run `.\.venv\Scripts\python.exe -m scripts.validate_live --focused` in the original workspace to compare the latest rules with the previous version on cached development recordings. See [evaluation instructions](EVALUATION.md) for the additional training recordings and [the results](focus-validation.json) for the five existing labels. These checks do not establish accuracy on new signers.

Choose **Webcam check** in the language workspace. Start the camera, read the prompt and select **Begin trial**. Each five-second trial asks you to rest, perform one of the supported signs, or make an unfamiliar movement. The first confirmed caption determines the outcome. Stopping the camera, canceling a trial or hiding the tab interrupts the current attempt. You can retry it.

A trial with no caption needs at least four well-framed, adequately lit frames spanning 2.5 seconds to receive a score. It also needs a completed prediction unless hands stayed lowered throughout a rest trial. Insufficient tracking prompts a retry. **Download results** saves completed attempts as JSON, including prompts, outcomes, all confirmed captions, tracking counts and model identifiers. Time from trial start includes your reaction and signing time. The export also measures time from sampling the final camera frame to confirming its caption. Download before leaving the check to keep your results. The report contains no video, audio or landmarks.

## Personal shortcuts

Open **Personal gestures**, enter a phrase and optionally its Hindi translation. Start the camera and record three distinct two-second examples. Record a separate test. After a successful match, select **Activate shortcut**. Edit or delete saved phrases on the same page. Select **Personal shortcuts** in the live workspace to recognize them.

The app checks the examples and fresh test against shortcuts already in that language profile. If two movements are too similar, it names the existing phrase. Select **Start over** and teach a more distinct movement. If the camera produces too few usable frames during the two-second recording, the app lets you retry that example.

Only explicitly taught numerical landmark templates and phrases are stored. The default Windows database is `%LOCALAPPDATA%\GestureVocalizer\shortcuts.sqlite3`. Set `GESTURE_DATA_DIR` to choose another folder. ISL and ASL profiles are separate. Personal shortcuts have their own explicit recognition mode and transcript label.

## Model registry and data

The new multilingual neural-model pipeline and bounded training loop are documented in the [upgrade instructions](ml/README.md). They are separate from the installed models below and export disabled candidates only. The first small public-data pilot failed for both languages. The subsequent approved ASL-only study recognized **26/45 known test clips (57.78%)** from five previously unused publisher participants and rejected all 17 unknown controls. It **failed the 85% target**, so no new signs are enabled. See the [ASL results](ml/asl-only-v2-results.md), [upgrade progress](upgrade-progress.json) and historical [pilot report](ml/public-pilot-report.json) for evidence and limitations. App and mobile checks remain pending.

Each `model.gv` is a ZIP bundle containing the registry, compressed exemplar weights, label map and signer-separated evaluation. Its registry records the source and terms, version, preprocessing, class-specific thresholds, confirmation count and SHA-256 hashes. The loader checks the hashes, feature schema, language, catalog membership and array dimensions. A missing or incompatible model disables its standard predictions. Camera tracking and shortcuts are separate.

The device-specific speech synthesizer provides audio. All camera processing goes to the FastAPI service bound to loopback. Each client keeps one frame request in flight. The tracker has one processing slot and drops overlapping requests. A short time-bounded landmark window is used for prediction. Camera JPEGs, inferred landmarks and session transcripts are never written during normal recognition. The camera is released when stopped, when switching workspace sections and when leaving the page.

Hand landmarks encode palm-normalized shape and shoulder-relative position. The tracker includes both hands, upper-body position and face measurements. Standard templates compare resampled trajectories with their reflected versions. Class acceptance requires both a distance threshold and separation from the next label, followed by repeated consistent predictions. Inactive hands rearm confirmation. Thresholds and timing are fitted on validation and leave-one-training-signer/group-out clips.

### Reproduce the datasets and models

Raw corpora are optional for running the app. These commands retrieve the selected source clips, prepare features, fit thresholds, evaluate the held-out split and atomically install a validated bundle. Run from the root with the configured environment:

```powershell
$gvPython = ".\.venv\Scripts\python.exe"
& $gvPython -m scripts.fetch_include
& $gvPython -m scripts.fetch_asl
& $gvPython -m scripts.audit_rejection asl --handshape-audit --prepare-only
if ($LASTEXITCODE) { throw "Handshape validation data preparation failed" }
foreach ($language in @("isl", "asl")) {
  & $gvPython -m scripts.pipeline prepare $language
  if ($LASTEXITCODE) { throw "Preparation failed for $language" }
}
foreach ($language in @("isl", "asl")) {
  $background = if ($language -eq "isl") { "asl" } else { "isl" }
  $shapeOptions = @()
  if ($language -eq "asl") { $shapeOptions = @("--check-index-handshape") }
  & $gvPython -m scripts.pipeline train $language --rejection-corpus $background @shapeOptions
  if ($LASTEXITCODE) { throw "Training failed for $language" }
  & $gvPython -m scripts.pipeline evaluate $language
  if ($LASTEXITCODE) { throw "Evaluation failed for $language" }
  & $gvPython -m scripts.pipeline install $language
  if ($LASTEXITCODE) { throw "Installation failed for $language" }
}
pnpm --dir frontend run build
```

Existing compatible bundles can be installed with `python -m scripts.pipeline install isl --bundle path/to/bundle.gv`. Use the corresponding language code for ASL. The server checks the installed file modification time on each model request. If a model disappears or a prediction comes from a different installed version during recognition, the camera stops and the workspace reloads model readiness. Restore a missing bundle and select **Check again**. After a replacement model has loaded, select **Start camera** to begin a new session.

Custom data uses the CSV header `path,label,signer,split`. Paths are relative to that manifest, labels must match the language catalog, and split values are `train`, `validation` and `test`. Assign each signer to one split. Include `__unknown__` or `__idle__` controls in validation and test. Pass `--manifest path/to/manifest.csv` to prepare, train and evaluate. Use `--bundle` to choose a training output or evaluation input.

* [ISL source, license and recording-group assignments](datasets/isl/ATTRIBUTION.md)
* [ASL source, license, signer splits and one-handed variants](datasets/asl/ATTRIBUTION.md)
* [Additional false-caption test recordings](datasets/audit/ATTRIBUTION.md)
* [ASL handshape validation and follow-up recordings](datasets/handshape/ATTRIBUTION.md)

The ASL version 2 bundle checks the hand nearest the face when Shhh is the leading candidate. In at least two of the last four active frames, the index finger must be sufficiently straight and extended relative to the other fingers. The bounds come from Shhh training recordings and were selected against separate validation clips. ISL and personal shortcuts use their own recognition rules.

Each release model also carries training examples of unsupported movements from the other corpus. A closer background match can suppress an utterance. Only the active language supplies captions. Calibration uses separate validation recordings. Run `python -m scripts.audit_rejection isl --prepare` and `python -m scripts.audit_rejection asl` after preparing both training sets to reproduce the false-caption checks. To reproduce the original baseline, omit both `--rejection-corpus` and `--check-index-handshape` during training and write to a separate `--bundle` path.

## APIs and tests

FastAPI's interactive API reference is at [localhost /docs](http://127.0.0.1:8765/docs). Language-scoped endpoints are available under `/api/{isl|asl}` for `model`, `vocabulary`, `frame`, `predict` and `gestures`. `GET /api/languages` lists both profiles. The frame endpoint takes a JPEG, and prediction takes the bounded landmark window. Personal gesture creation verifies a fresh test before saving. PUT and DELETE are scoped by language and shortcut ID.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
pnpm --dir tests install
# With the app running and Edge installed
node tests/browser.cjs
node tests/browser.cjs --timing
node tests/browser.cjs --single
node tests/hardware.cjs
node tests/browser.cjs --recovery
node tests/browser.cjs --models
# Test teaching and recognizing a personal shortcut in a temporary local profile
.\.venv\Scripts\python.exe -m tests.personal_browser
# Additional prerecorded integration checks after preparing the data
.\.venv\Scripts\python.exe -m tests.make_replay isl
.\.venv\Scripts\python.exe -m tests.make_replay asl --apple-controls
node tests/replay.cjs isl asl --apple-controls
node tests/replay.cjs isl asl --apple-controls --glove
node tests/replay.cjs isl asl --apple-controls --glove --capture
node tests/replay.cjs --webcam-check
# Optional physical webcam start/stop check
node tests/device.cjs
```

The deterministic browser suite supplies simulated camera, model and voice responses. The replay suite uses actual local tracking, inference, captions and device voices with a prerecorded video stream. The device check opens and releases the physical camera without saving its video.

Use `--glove` to connect a simulated serial board during replay. This checks that each expected caption reaches the board once in the correct language, unknown controls send nothing and changing language disconnects the board. The report in `.local/replays/browser-isl-asl-glove.json` records recognition, board status and milliseconds from playback start to each serial write. Each completed run also gets a timestamped copy. The known clips were selected for previous correct matches and can loop. These timings include signing time and any repeats. This is a software integration check only. It cannot establish physical device latency or accuracy on new signers. See the [recorded checks](hardware/replay-results.md).

## Recovery

On Windows, the app and glove shortcuts check Python before launching. If an update removed the configured Codex runtime, the shortcut locates 64-bit Python 3.12 from the same publisher. It copies the interpreter and standard library to `%LOCALAPPDATA%\GestureVocalizer\Python`, backs up `pyvenv.cfg` beside the original and updates the environment path. If caching fails, it tries the installed package directly. No packages are downloaded. This private copy stays on its current patch version until you update it. Ordinary Python installations are left alone.

For a training environment with the same issue, run `powershell.exe -NoProfile -File scripts/Repair-ProjectPython.ps1 -Target ml`. If a new runtime is required, recreate the environments with a maintained 64-bit Python 3.12 installation using the setup instructions.

| Symptom | Action |
| --- | --- |
| Browser denies the camera | Allow camera access for the local site and in Windows Privacy & security → Camera. Click Start camera again. |
| Camera already in use | Close the application holding the device, then retry. |
| Camera processing timed out | A processing step exceeded 15 seconds and the camera was released. Close other camera apps and select Start camera to retry. If this repeats, restart Gesture Vocalizer. |
| Tracking is slow | The app lost at least half a second of standard sign tracking. Close extra camera tabs and busy applications, rest your hands, then repeat the sign. |
| No signer, poor framing or low light | Move back until your head and shoulders are visible, face a light source, and bring the active hand into the upper-body signing space. |
| Uncertain prediction | Check the language and reference example. Start from rest and complete one supported sign. |
| Speech unavailable | Switch to an installed local voice or install the matching Windows voice. Use captions in the meantime. |
| Missing or invalid weights | Install the matching validated bundle or run the model training commands above, then check readiness again. |
| Port 8765 in use | Run `.\.venv\Scripts\python.exe run.py --port 8766 --open`. |
