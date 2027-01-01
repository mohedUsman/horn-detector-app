# Unnecessary Horn Detector (Indian traffic videos)

Analyses recorded traffic clips, detects vehicle horns, (in later stages) works out which vehicle
honked and judges whether the horn was necessary.

**Current status: Stage 3 of 5.**

| Stage | What | Status |
|---|---|---|
| 1 | Horn events from audio (start, end, confidence) + plot | built; checked on a synthetic clip and one real car-horn recording, **not yet on real traffic audio** |
| 2 | Vehicle tracking, moving/stopped, traffic signal colour, annotated video | built; checked on a public junction clip (Sofia) and a synthetic signal cycle, **not yet on Indian traffic** |
| 3 | Which vehicle honked (ranked candidates + an explicit "not visible" entry) | built; unit-tested and run end to end on one handheld motorbike clip, **rankings not verified against known honkers** |
| 4 | Necessary / unnecessary verdict (configurable rules) | not started |
| 5 | Annotated video with horn banner + final CSV/JSON report | not started |

Everything installs **inside this folder**. Deleting the folder removes it all (see "Uninstall").

---

## 1. Prerequisites

Only one system-level program is needed: **Python 3.10 or newer** (3.12 recommended).
ffmpeg is **not** needed: a copy is bundled in the virtual environment (`imageio-ffmpeg`).
If you already have a system ffmpeg on PATH, it is used instead.

Check Python (PowerShell):

```powershell
py --version      # or:  python --version
```

If Python is missing, install it from https://www.python.org/downloads/windows/
(choose "Install for current user"; you do not need to tick "Add to PATH").
Below, replace `python` with the full path to `python.exe` if it is not on your PATH, for example
`$env:LOCALAPPDATA\Programs\Python\Python312\python.exe`.

## 2. Download sizes

| What | Size | When |
|---|---|---|
| Python libraries (PyTorch CPU, OpenCV, ultralytics, ...) | roughly 0.7 GB | `pip install` |
| Audio model `MIT/ast-finetuned-audioset-10-10-0.4593` (Stage 1) | **about 330 MB** | first run of the audio stage (cached in `models\`) |
| YOLO vehicle model `yolo11n.pt` (Stage 2) | **about 5 MB** | first run of the vision stage (cached in `models\yolo\`) |

After the first download both models load from `models\` without touching the network.

## 3. Install (PowerShell, from the project folder)

```powershell
# 1. Go to the project folder
cd "C:\path\to\horn-detector-app"

# 2. Create the virtual environment inside the project (folder: .venv)
python -m venv .venv

# 3. Activate it (your prompt will show "(.venv)")
.\.venv\Scripts\Activate.ps1

# 4. Install the libraries into .venv only
python -m pip install --no-cache-dir -r requirements.txt
```

If step 3 fails with "running scripts is disabled", you do not have to change any system setting.
Either skip activation and call the venv's Python directly, e.g.
`.\.venv\Scripts\python.exe main.py --video samples\synthetic_horn_test.mp4`,
or allow scripts for this one window only, then activate:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### Optional: NVIDIA GPU
The code uses a CUDA GPU automatically when PyTorch can see one, otherwise the CPU. The default
install is CPU-only and works fine. For GPU, follow the selector on https://pytorch.org/get-started/locally/
and run its `pip install ... --index-url ...` command **with the venv activated**.

## 4. Run

`--stages` chooses what to run: `audio` (Stage 1, horns), `vision` (Stage 2, vehicles + signal),
`attribution` (Stage 3, which vehicle probably honked) or a combination. The default is `audio`.

```powershell
# Stage 1: horns from the audio track
python main.py --video "C:\path\to\your_clip.mp4"

# Stage 2: vehicles + traffic signal (mark the signal with the mouse on the first frame)
python main.py --video "C:\path\to\your_clip.mp4" --stages vision --select-signal

# both
python main.py --video "C:\path\to\your_clip.mp4" --stages audio vision --select-signal

# Stage 3: who honked? Reuses the saved Stage 1 + 2 results in output\ (takes seconds, so you can re-run it
# after changing the attribution section of config.yaml)
python main.py --video "C:\path\to\your_clip.mp4" --stages attribution
```

A small synthetic clip for a quick Stage 1 smoke test: `python samples\make_synthetic_sample.py`, then
`python main.py --video samples\synthetic_horn_test.mp4`.

Outputs go to `output\` (or `--out <folder>`).

### Stage 1 outputs (horns)
* `<clip>_horns.csv` and `<clip>_horns.json` - one row per horn event (start, end, duration, confidence, detector)
* `<clip>_horns.png` - **visual check**: waveform, spectrogram, score curves; detected events shaded red
* `<clip>_audio.wav` - the extracted audio (play it to compare with the plot)

Options: `--mode model|signal|combined`, `--config my_config.yaml`, `--out <folder>`, `--no-plot`.

### Stage 2 outputs (vehicles and signal)
* `<clip>_annotated.mp4` - boxes, stable IDs, vehicle type, MOVING / STOPPED / UNKNOWN, and the signal state
  (a banner in the top-left corner plus an outline around the marked region)
* `<clip>_tracks.csv` - one row per vehicle per frame: time, id, type, box, status, speed, signal state
* `<clip>_scene.json` - summary: signal timeline, one entry per vehicle (type, first/last seen, share of time moving)

Options: `--select-signal` (drag a box around the signal on the first frame, press ENTER; ESC skips),
`--signal-roi X Y W H` (same thing by coordinates; or set `signal_light.roi` in `config.yaml`),
`--max-seconds N` (only the first N seconds), `--no-video` (skip writing the annotated video).
Without a signal region everything else still works and the report says the signal state was not detected.

**Marking the signal.** The region should be a tight box around the lamps. The classifier looks for bright,
saturated red / yellow / green pixels inside it; the rest of the scene is ignored.

### Stage 3 outputs (who honked?)
* Printed: for every horn, a ranked list of candidate vehicles with a confidence, plus an explicit
  "off-screen / camera vehicle" entry.
* `<clip>_attribution.json` - per horn: ranked candidates with the clue values behind each score, notes
* `<clip>_attribution.csv` - one row per horn x candidate (event_id, rank, track_id, vehicle_type, confidence, score, ...)
* `<clip>_horn<N>_candidates.jpg` - **visual check**: the video frame at the horn with the ranked boxes drawn on it
  (first 3 horns; `--previews N` changes that, `--previews 0` switches it off)

Options: `--horns-json`, `--tracks-csv` (use other saved results), `--previews N`.
If Stage 3 runs in the same command as Stage 1/2 it uses their results directly; otherwise it loads
`<clip>_horns.json`, `<clip>_tracks.csv` and `<clip>_scene.json` from the output folder.

### Speed (CPU only)
* Stage 1: about 20 s start-up plus about 2 s per 2 s model window; a 12 s clip took about 85 s.
  `model.hop_s: 1.0` roughly halves the model time.
* Stage 2: about 6-7 frames per second at 1280x720 on a CPU-only laptop, so a 30 s clip at 25 fps takes about
  2 minutes. Lower `vehicles.imgsz` (for example 480) to go faster; use `--max-seconds` for quick tests.
* A GPU makes both much faster.

### How Stage 1 detects horns
* **model**: a pretrained audio classifier (AST, trained on Google AudioSet, which has a "Vehicle horn" class)
  is run on sliding 2-second windows.
* **signal**: a simple check for steady narrow-band tones (what a horn looks like on a spectrogram).
* **combined** (default):
  * the network proposes events;
  * inside each, the tone check keeps only the stretches where a tone is really present, so two honks with
    a pause between them stay **two events** (needed later for the "repeated honking" rule);
  * tone-only detections that the network did not confirm (for example a very short beep in loud noise)
    are kept as lower-confidence events with detector `signal`
    (switch off with `events.include_signal_only_events: false`);
  * if the network cannot be loaded, the program logs a warning and falls back to **signal**.

Reading the `detector` column: `model+signal` = network and tone agree (most trustworthy);
`model` = network only; `signal` = tone only (confidence is capped at 0.6).

### How Stage 2 works
* **Detection and tracking**: YOLO (nano model) finds vehicles; the ByteTrack tracker, built into `ultralytics`,
  gives each vehicle an ID that stays the same across frames. The type shown for a vehicle is a confidence-weighted
  vote over its whole track, so a car does not flip between "car" and "truck" from frame to frame.
  IDs are not consecutive (ByteTrack also numbers tentative tracks that are later dropped).
* **Moving or stopped**: speed is the movement of the box (centre shift plus size change) over the last second,
  measured in "vehicle diagonals per second", so near and far vehicles use the same thresholds. Two thresholds
  with a dead band in between stop creeping traffic from flickering. A vehicle is `unknown` for its first
  0.5 s. Thresholds: `motion.*` in `config.yaml`.
* **Signal colour**: HSV colour classification of the marked region, a majority vote over a few frames, and the
  last known colour is held through short dark gaps (LED lamps flicker on camera; `signal_light.hold_s`).

### How Stage 3 works (and why it is only a guess)
**A single microphone cannot tell you where a sound came from** - it records what was heard, not the direction
or the distance. So Stage 3 does not "listen"; it looks at the picture around each horn and scores every vehicle
that was visible with simple clues (weights and thresholds: `attribution.*` in `config.yaml`):
* **close to the camera** (low in the picture, large box): nearer vehicles are louder on the microphone;
* **blocked**: another vehicle is directly ahead in the same lane, close, and stopped (strongest), unknown, or moving;
* **stopped or slow**: stationary vehicles honk at the one in front more than free-flowing ones;
* **present** for the whole horn, not just a flicker.

Scores become confidences by sharing them out between the candidates **and** an explicit "off-screen / camera
vehicle" entry, then capping the total at `max_confidence` (0.70). So confidences are deliberately low and never
claim certainty. A box cut off by the bottom edge of the picture (`ego_bottom_margin`) is treated as the camera's
own vehicle - for example the front wheel of the motorbike the phone is mounted on - and is not a candidate.
A **microphone array** (several microphones a known distance apart) could estimate the direction of the sound
and make this much more reliable; it is a possible later hardware upgrade.

### What has been checked, and what has not
Stage 1
* A real car horn (CC0 recording): both beeps found as separate events with correct timing, confidence 0.76-0.84.
* The same horn mixed into noise: the short beeps were found only by the tone check (flagged `signal`).
* Artificial beeps: the network does not recognise them as horns; the tone check does.

Stage 2
* A public fixed-camera junction clip (Sofia, trams and cars, CC BY 3.0, first 30 s): about 100 vehicle tracks,
  cars, trams (labelled `bus`) and trucks boxed and tracked; a parked car correctly `stopped`; a tram crossing the
  frame correctly `moving`.
* A real distant LED signal in that clip (small red lamp): `red` for the whole 30 s.
* A synthetic signal drawn over the same clip (red, green, yellow, red): the transitions were found within
  about 0.1 s.
* Unit tests for the moving/stopped logic and the colour classifier.

Stage 3
* Unit tests for the lead-vehicle geometry, each clue, the confidence cap, empty results, the camera-vehicle rule,
  the reports and reading the saved Stage 1/2 files back.
* Run on a handheld motorbike clip: the preview pictures showed the camera bike's own front wheel being ranked
  first as a "car"; that is why the `ego_bottom_margin` rule exists. After it, the pipeline runs end to end, but the
  rankings there are **not verified against real honkers** - the clip's horn events were not confirmed by ear yet.

**Not checked yet**
* Real, dense **Indian** traffic (audio or video). All thresholds are untuned first guesses.
* The mouse selection window (`--select-signal`) has not been exercised in an automated test; `--signal-roi` has.
* A GPU run.

### Known limitations
* **No auto-rickshaws.** The YOLO model is trained on COCO, which has no auto-rickshaw class; autos will appear as
  `car` or `motorcycle`. The code is ready for a custom model: change `vehicles.weights` and `vehicles.class_map`.
* **Fixed camera assumed.** On a moving or shaky camera, parked vehicles will look like they are moving
  (this also feeds the Stage 3 "stopped" clue; on a moving camera it is unreliable).
* **Stage 3 is a ranked guess**, not an identification (see above). The "blocked" clue assumes the camera looks
  along the direction of traffic and needs a visible vehicle directly ahead.
* Small or distant vehicles are often missed at `imgsz: 640`; in dense traffic labels overlap on the video.
* Tiny signals can be overexposed (white centre) or confused between red and amber; tune `signal_light.*`.
* Stage 1: sirens, whistles and loud speech are also tonal and can look like horns in the tone check; very dense
  honking can merge into one long event.

## 5. Tests

```powershell
python -m pytest -q
```

## 6. Project layout

```
main.py               entry point
config.yaml           all thresholds and settings
requirements.txt
horn_detector/        the code, one module per concern
  config.py           loads config.yaml
  audio_extract.py    ffmpeg audio extraction
  model_horn.py       pretrained audio classifier        (Stage 1)
  signal_horn.py      simple tone detector                (Stage 1)
  events.py           HornEvent + frame-scores -> events  (Stage 1)
  horn_audio.py       Stage 1 orchestration
  plotting.py         diagnostic PNG                      (Stage 1)
  report.py           horn CSV / JSON writer              (Stage 1)
  vehicles.py         YOLO + ByteTrack wrapper            (Stage 2)
  motion.py           moving / stopped logic              (Stage 2)
  traffic_light.py    signal colour + region selection    (Stage 2)
  video_io.py         reading frames, writing video       (Stage 2)
  annotate.py         drawing on frames                   (Stage 2)
  video_analysis.py   Stage 2 orchestration
  vision_report.py    tracks CSV / scene JSON writer      (Stage 2)
  attribution.py      ranks vehicles that may have honked (Stage 3)
  attribution_report.py  attribution CSV / JSON + loading saved Stage 1/2 results (Stage 3)
  attribution_preview.py candidate pictures               (Stage 3)
samples/              test clips (+ generator for a synthetic one)
tests/                unit tests
models/               downloaded model cache (created on first run)
output/               results
```

## 7. Uninstall and clean up

Everything lives in this folder: libraries (`.venv`), downloaded models (`models`), results (`output`).

```powershell
# leave the venv first if it is active
deactivate

# remove just the libraries and models, keeping your code
Remove-Item -Recurse -Force .\.venv, .\models

# or remove the whole project
cd ..
Remove-Item -Recurse -Force .\horn-detector-app
```

Python itself (if you installed it for this project) can be removed from Windows "Settings > Apps > Installed apps".
Nothing else on the system (PATH, Java, JAVA_HOME) is touched by this project.
