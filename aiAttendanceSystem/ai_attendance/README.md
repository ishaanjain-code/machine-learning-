# AI Attendance System

A production-quality, Python-based attendance management system powered by real-time face recognition, emotion detection, and a PySide6 GUI.

---

## Features

| Feature | Details |
|---|---|
| **Multi-face detection** | OpenCV DNN SSD (res10) — fast CPU inference, no GPU required |
| **Face recognition** | dlib 128-d encodings via `face_recognition` |
| **Emotion detection** | DeepFace (FER-2013) — 7 emotion classes |
| **Live attendance** | Real-time table with emotion colour-coding |
| **No duplicates** | Per-session deduplication + configurable cooldown window |
| **Roster reconciliation** | Import CSV roster; see who is present / absent / extra |
| **CSV & XLSX export** | Unique timestamped filenames per session |
| **Auto start / stop** | APScheduler daily cron triggers |
| **Password-protected settings** | bcrypt-hashed, settings locked behind auth dialog |
| **Configurable times** | Set daily start / end times from the Settings dialog |
| **Logging** | Rotating file handler (10 MB × 5 backups) + console |
| **Tests** | pytest suite covering all core modules and UI smoke tests |

---

## Requirements

- Python 3.10+
- A webcam (built-in or USB)
- ~2 GB disk space (for dlib / OpenCV models)
- Internet access on first run (downloads the OpenCV DNN face detector ~2 MB)

### System dependencies (Linux)

```bash
sudo apt-get install -y \
    cmake build-essential libopenblas-dev liblapack-dev \
    libx11-dev libgtk-3-dev python3-dev
```

### System dependencies (macOS)

```bash
brew install cmake dlib
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourorg/ai-attendance.git
cd ai-attendance

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install as a package with entry-points
pip install -e .
```

---

## Quick Start

### Step 1 — Prepare your dataset

Create one sub-folder per person under `dataset/`. Each folder name becomes the recognised display name.

```
dataset/
    Alice Smith/
        photo1.jpg
        photo2.jpg
        photo3.png
    Bob Jones/
        portrait.jpeg
        selfie.jpg
```

**Tips for good recognition accuracy:**
- Use at least 5–10 photos per person
- Vary lighting, angle, and expression
- Images should be at least 200×200 px
- Faces should be clearly visible and front-facing

### Step 2 — Train the model

```bash
python scripts/train.py
```

Optional flags:
```
--dataset PATH    Custom dataset directory (default: dataset/)
--output  PATH    Custom encodings path (default: models/encodings.pkl)
--model   hog     Use HOG detector (CPU, default)
--model   cnn     Use CNN detector (more accurate, GPU recommended)
--verbose         Enable DEBUG logging
```

### Step 3 — Run the application

```bash
python main.py
# or if installed:
ai-attendance
```

---

## Using the Application

### Main Window

```
┌──────────────────────────────────────────────────────────┐
│  ▶ Start  ■ Stop  ⬇ Export  👥 Roster  ⚙ Settings  🧠 Train │
├─────────────────────────┬────────────────────────────────┤
│   Live camera feed      │   Session attendance table     │
│   with overlays         │   (name, time, emotion, conf)  │
├─────────────────────────┴────────────────────────────────┤
│  Status bar                                 HH:MM:SS     │
└──────────────────────────────────────────────────────────┘
```

### Toolbar Actions

| Button | Action |
|---|---|
| **▶ Start** | Begin a new attendance session |
| **■ Stop** | End session; auto-exports records |
| **⬇ Export** | Manually export to CSV / XLSX / both |
| **👥 Roster** | Import roster CSV and reconcile |
| **⚙ Settings** | Open password-protected settings |
| **🧠 Train Model** | Re-train recognition model from dataset |

### Settings

The Settings dialog is password-protected. On first launch you will be prompted to create a password (or skip).

| Setting | Description |
|---|---|
| Daily Start Time | HH:MM — when auto-schedule begins recording |
| Daily End Time | HH:MM — when auto-schedule stops recording |
| Auto-schedule | Enable daily automatic start / stop |
| Camera Index | OpenCV device index (0 = default camera) |
| Frame Width / Height | Capture resolution |
| Recognition Tolerance | Lower = stricter matching (default 0.50) |
| Detection Confidence | Minimum DNN face detection score (default 0.70) |
| Duplicate Cooldown | Seconds before the same person can be re-recorded |
| Export Directory | Where CSV / XLSX files are saved |
| Roster CSV | Path to the roster file |
| Log Level | DEBUG / INFO / WARNING / ERROR |

---

## Dataset / Roster

### Roster CSV format

```csv
name,employee_id,department
Alice Smith,E001,Engineering
Bob Jones,E002,Marketing
```

The `name` column is required. All other columns are optional and ignored.

### Attendance export format

```csv
name,timestamp,emotion,confidence,session_id
Alice Smith,2024-06-01T09:01:00,happy,0.9500,abc12345-...
Bob Jones,2024-06-01T09:02:30,neutral,0.8000,abc12345-...
```

Files are named: `attendance_YYYY-MM-DD_HH-MM-SS_<session-prefix>.csv`

---

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=term-missing

# Run only unit tests (no camera / filesystem)
pytest -m unit

# Verbose output
pytest -v
```

---

## Project Structure

```
ai_attendance/
├── main.py                     # Application entry point
├── requirements.txt
├── setup.py
├── pytest.ini
│
├── dataset/                    # Place labelled face images here
│   └── <Person Name>/
│       └── *.jpg / *.png
│
├── models/
│   ├── encodings.pkl           # Generated by train.py
│   ├── deploy.prototxt         # Auto-downloaded on first run
│   └── res10_300x300_ssd_iter_140000.caffemodel
│
├── logs/
│   └── attendance.log
│
├── exports/                    # Auto-generated CSV / XLSX files
│
├── config/
│   └── config.json
│
├── roster/
│   └── roster.csv              # Sample roster
│
├── src/
│   ├── core/
│   │   ├── config_manager.py
│   │   ├── face_trainer.py
│   │   ├── face_recognizer.py
│   │   ├── emotion_detector.py
│   │   ├── attendance_manager.py
│   │   ├── export_manager.py
│   │   ├── scheduler.py
│   │   └── logger.py
│   │
│   ├── ui/
│   │   ├── main_window.py
│   │   ├── camera_widget.py
│   │   ├── attendance_table.py
│   │   ├── settings_dialog.py
│   │   ├── roster_dialog.py
│   │   └── export_dialog.py
│   │
│   └── utils/
│       ├── image_utils.py
│       └── validators.py
│
├── scripts/
│   └── train.py
│
└── tests/
    ├── conftest.py
    ├── test_config_manager.py
    ├── test_face_trainer.py
    ├── test_face_recognizer.py
    ├── test_attendance_manager.py
    ├── test_export_manager.py
    ├── test_scheduler.py
    └── test_ui_main_window.py
```

---

## Security Notes

- The settings password is stored as a **bcrypt hash** (cost factor 12). The plaintext is never written to disk.
- If you forget the password, delete `config/config.json` to reset all settings (including the password).
- All file paths are sanitised before use to prevent path traversal.
- The system is fully **offline** — no data leaves the machine.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| "Camera unavailable" | Check `camera_index` in Settings. Try 0, 1, 2 etc. |
| "No faces detected" | Ensure the OpenCV DNN model downloaded (check `models/`). Improve lighting. |
| "Encodings file not found" | Run `python scripts/train.py` first. |
| Low recognition accuracy | Add more training images; try `--model cnn` for training. |
| DeepFace slow on first run | DeepFace downloads its model on first call (~200 MB). Subsequent calls are fast. |
| Import error: dlib | Install cmake first; see System Dependencies above. |
| Settings dialog won't open | Forgotten password → delete `config/config.json` to reset. |

---

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full system design, threading model, and data-flow diagram.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
