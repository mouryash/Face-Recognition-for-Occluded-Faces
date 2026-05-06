# FaceGuard – Real-Time Masked Face Recognition System

A production-ready face recognition system that works even when subjects are
wearing masks, using MTCNN + FaceNet (InceptionResnetV1) with a FastAPI backend
and live MJPEG webcam stream.

---

## Architecture

```
faceguard/
├── backend/
│   └── main.py          ← FastAPI + MTCNN + FaceNet inference
├── frontend/
│   └── index.html       ← Single-file UI (MJPEG + WebAPI)
├── embeddings/
│   └── embeddings.pkl   ← Persisted face embeddings (auto-created)
├── alerts/              ← Unknown-face snapshots (auto-created)
├── requirements.txt
├── start.sh             ← Linux/macOS launcher
└── start.bat            ← Windows launcher
```

---

## Quick Start

### Prerequisites
- Python 3.9 or higher
- A webcam

### Linux / macOS
```bash
chmod +x start.sh
./start.sh
```

### Windows
Double-click `start.bat`, or:
```bat
start.bat
```

The first run downloads the FaceNet VGGFace2 weights (~90 MB).  
Open **http://localhost:8000** in your browser.

---

## Manual Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd backend
uvicorn main:app --port 8000 --reload
```
### Testing

Run backend tests with pytest:
```bash
cd backend
pytest ../tests/
```
---

## Usage

### 1. Register a Person
1. Type the person's name in the sidebar.
2. Click **+ Add** — the registration modal opens.
3. Position your face (with or without mask) in the frame.
4. Click **📸 Capture** — the registration image is captured automatically.
5. Embeddings are stored locally in `embeddings/embeddings.pkl`.

### 2. Live Recognition
1. Click **▶ Start** to open the webcam stream.
2. Green box + name = recognised person.
3. Red box + "UNKNOWN" = unrecognised → snapshot saved to `alerts/`.

### 3. Delete a User
Click the 🗑 button next to any registered user in the sidebar.

---

## How Mask Handling Works

When **recognising** (not registering), the system crops each detected face to
its **top 58 %** before extracting the embedding. This means:

- Eyes, eyebrows, forehead, and nose bridge are fully included.
- Mouth, chin, and lower nose (typically covered by a mask) are excluded.
- FaceNet still produces a high-quality 512-d embedding from the visible region.

During **registration**, the full face is used so that the stored embedding
captures the maximum amount of discriminative upper-face information.

---

## Tuning

| Constant | File | Default | Effect |
|---|---|---|---|
| `COSINE_THRESHOLD` | `main.py` | `0.55` | Lower = stricter match |
| `MASK_CROP_RATIO` | `main.py` | `0.58` | Top fraction used for recognition |
| `PROCESS_EVERY_N` | `main.py` | `2` | Skip frames (higher = faster, less responsive) |
| `REGISTER_FRAMES` | `frontend/index.html` | `1` | Capture count during registration |

---

## Performance Notes

- **Models loaded once** at startup, never reloaded mid-stream.
- Frames resized to 640×480 before processing.
- Every 2nd frame is processed (configurable).
- MTCNN thresholds relaxed (`[0.5, 0.6, 0.6]`) to detect partially occluded faces.
- Embedding comparison uses vectorised NumPy cosine similarity — negligible CPU cost.
- OpenCV MJPEG streaming at 80 % JPEG quality keeps bandwidth low.

---

## API Reference

| Method | Path | Description |
|---|---|---|
| GET | `/api/stream` | MJPEG camera stream |
| POST | `/api/stream/stop` | Stop the stream |
| GET | `/api/status` | Detections, alerts, user list |
| POST | `/api/register` | Register new user `{name, frames[]}` |
| GET | `/api/users` | List registered users |
| DELETE | `/api/users/{name}` | Delete a user |
| GET | `/api/alerts` | Recent unknown alerts |
| GET | `/api/health` | Health check |

---

## Troubleshooting

**Camera not opening**  
→ Ensure no other app is using the webcam. Try changing `idx=0` to `idx=1` in `cam.open()`.

**Models not loaded**  
→ Run `pip install facenet-pytorch` inside your virtual environment.

**Poor recognition accuracy**  
→ Register more frames (increase `REGISTER_FRAMES` to 15–20) or lower `COSINE_THRESHOLD` slightly.

**High CPU usage**  
→ Increase `PROCESS_EVERY_N` to 3 or 4 to skip more frames.

---

## License
MIT — free for personal and commercial use.
