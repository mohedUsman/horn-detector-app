# Unnecessary Horn Detector (Indian traffic videos)

Analyses recorded traffic clips, detects vehicle horns, (in later stages) works out which vehicle
honked and judges whether the horn was necessary.

**Current status: Stage 1 of 5 (horn detection from audio).**

| Stage | What | Status |
|---|---|---|
| 1 | Horn events from audio (start, end, confidence) + plot | built (neural-network path not yet verified) |
| 2 | Vehicle tracking, moving/stopped, traffic signal colour | not started |
| 3 | Which vehicle honked (ranked candidates) | not started |
| 4 | Necessary / unnecessary verdict (configurable rules) | not started |
| 5 | Annotated video + final CSV/JSON report | not started |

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

## 2. Download sizes (first run)

| What | Size | When |
|---|---|---|
| Python libraries (PyTorch CPU, etc.) | roughly 0.5 GB | `pip install` |
| Audio model `MIT/ast-finetuned-audioset-10-10-0.4593` | **about 330 MB** | first run of `main.py` (cached in `models\` afterwards) |

Stage 2 will add the YOLO vehicle model (a few MB for the "nano" version).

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
Skip activation and call the venv's Python directly instead, e.g.
`.\.venv\Scripts\python.exe main.py --video samples\synthetic_horn_test.mp4`.
(Or allow scripts for this one window only: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.)

### Optional: NVIDIA GPU
The code uses a CUDA GPU automatically when PyTorch can see one, otherwise the CPU. The default
install is CPU-only and works fine. For GPU, follow the selector on https://pytorch.org/get-started/locally/
and run its `pip install ... --index-url ...` command **with the venv activated**.

## 4. Run Stage 1

```powershell
# (venv activated) create the small synthetic smoke-test clip once
python samples\make_synthetic_sample.py

# run horn detection on it
python main.py --video samples\synthetic_horn_test.mp4
```

Using your own clip:

```powershell
python main.py --video "C:\path\to\your_clip.mp4"
```

Outputs go to `output\` (or `--out <folder>`):

* `<clip>_horns.csv` and `<clip>_horns.json` - one row per horn event (start, end, duration, confidence)
* `<clip>_horns.png` - **visual check**: waveform, spectrogram, score curves; detected events shaded red
* `<clip>_audio.wav` - the extracted audio (play it to compare with the plot)

Useful options: `--mode model|signal|combined`, `--config my_config.yaml`, `--no-plot`.

### How Stage 1 detects horns
* **model**: a pretrained audio classifier (AST, trained on Google AudioSet, which has a "Vehicle horn" class)
  is run on sliding 2-second windows.
* **signal**: a simple check for steady narrow-band tones (what a horn looks like on a spectrogram).
* **combined** (default): the network proposes events; the tone check sharpens their start/end and
  lowers the confidence of events with no clear tone. If the network cannot be loaded, the program
  logs a warning and falls back to **signal**.

All thresholds are in `config.yaml`. The starting values are untuned guesses.
Known weakness: sirens, whistles and loud speech are also tonal; very dense honking can merge into one long event.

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
  model_horn.py       pretrained audio classifier
  signal_horn.py      simple tone detector
  events.py           HornEvent + frame-scores -> events logic
  horn_audio.py       Stage 1 orchestration
  plotting.py         diagnostic PNG
  report.py           CSV / JSON writer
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
