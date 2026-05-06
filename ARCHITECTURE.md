# FaceGuard - Project Architecture & Technical Overview

## 🎯 Project Summary
**FaceGuard** is a real-time masked face recognition system that identifies people even when wearing masks. It uses deep learning models (MTCNN + FaceNet) to detect and recognize faces with a FastAPI backend and a modern web frontend.

**Key Features:**
- Register/manage people in a database
- Live webcam streaming with real-time face recognition
- Mask-robust recognition (crops top 58% of face)
- Alert system for unknown faces
- Web-based UI (no installation needed)
- Local embeddings storage

---

## 📦 Project Structure

```
faceguard/
├── backend/
│   └── main.py              # FastAPI server + ML inference
├── frontend/
│   └── index.html           # Single-file web UI
├── embeddings/
│   └── embeddings.pkl       # Face embeddings database (auto-created)
├── alerts/                  # Unknown face snapshots (auto-created)
├── tests/
│   └── test_main.py         # Unit tests
├── requirements.txt         # Python dependencies
├── start.bat               # Windows launcher
└── start.sh                # Linux/macOS launcher
```

---

## 🔧 Technology Stack

### Backend
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Framework | **FastAPI** 0.110.0+ | REST API server |
| Server | **Uvicorn** 0.29.0+ | ASGI server (high performance) |
| Face Detection | **MTCNN** (facenet-pytorch) | Lightweight face detection |
| Face Recognition | **FaceNet (InceptionResnetV1)** | 512-D face embedding extraction |
| Deep Learning | **PyTorch** 2.2.0+ | Neural network inference |
| Image Processing | **OpenCV** 4.9.0+ | Frame capture & manipulation |
| Storage | **Pickle** | Local embeddings serialization |

### Frontend
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Language | **HTML5 + CSS3 + JavaScript** | Single-file responsive UI |
| Streaming | **MJPEG** (Motion JPEG) | Low-latency video stream |
| API Communication | **Fetch API** | Async HTTP requests |
| Styling | **CSS3 Grid/Flexbox** | Modern responsive design |
| Design | Dark theme with glassmorphism | Beautiful, modern UI |

### Infrastructure
- **Python 3.9+**
- **Virtual Environment** (venv)
- **Threading** for concurrent operations
- **Cross-platform** (Windows, Linux, macOS)

---

## 🧠 Core Architecture

### System Diagram
```
┌─────────────────────────────────────────────────────────────┐
│                    WEB BROWSER (Frontend)                   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Single-page app (index.html)                         │   │
│  │  - Tab 1: LIVE STREAM (MJPEG video)                   │   │
│  │  - Tab 2: MANAGE USERS (register/delete)              │   │
│  │  - Tab 3: ALERTS (unknown faces log)                  │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────┬───────────────────────────────────────────┘
                   │ HTTP/REST + WebSocket (MJPEG stream)
                   ▼
┌─────────────────────────────────────────────────────────────┐
│              FastAPI Backend (port 8000)                    │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  API Endpoints:                                       │   │
│  │  - GET  /api/status        → Server health check      │   │
│  │  - GET  /video_feed        → MJPEG stream             │   │
│  │  - POST /register          → Add new person           │   │
│  │  - GET  /list_users        → Get all users            │   │
│  │  - DELETE /delete_user/:name → Remove person          │   │
│  │  - GET  /alerts            → Get alert log            │   │
│  └──────────────────────────────────────────────────────┘   │
│                          ▲                                    │
│        ┌─────────────────┼─────────────────┐                │
│        ▼                 ▼                 ▼                 │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────┐        │
│  │  MTCNN   │   │   FaceNet    │   │ Embedding    │        │
│  │Detector  │   │ InceptionV1  │   │ Matcher      │        │
│  │          │   │              │   │ (Cosine)     │        │
│  │Finds     │   │Extracts 512D │   │Compares with │        │
│  │faces     │   │embeddings    │   │database      │        │
│  └──────────┘   └──────────────┘   └──────────────┘        │
│        │                 │                 │                 │
│        └─────────────────┼─────────────────┘                │
│                          ▼                                    │
│              ┌──────────────────────────┐                    │
│              │  EmbeddingStore          │                    │
│              │  (Thread-safe + Pickle)  │                    │
│              └──────────────────────────┘                    │
│                          │                                    │
└──────────────────────────┼───────────────────────────────────┘
                           │
                           ▼
         ┌─────────────────────────────────────┐
         │   embeddings/embeddings.pkl         │
         │   (Persistent database)             │
         │   Format: {                         │
         │     "John": [emb1, emb2, ...],      │
         │     "Mary": [emb3, emb4, ...],      │
         │   }                                 │
         └─────────────────────────────────────┘
                           
         ┌─────────────────────────────────────┐
         │   alerts/unknown_*.jpg              │
         │   (Snapshots of unknown faces)      │
         └─────────────────────────────────────┘
```

---

## 🔄 How It Works - Step by Step

### 1️⃣ **Startup Phase**
```
User runs: start.bat / start.sh
    ↓
Creates/activates virtual environment (.venv)
    ↓
Installs dependencies from requirements.txt
    ↓
Loads ML models (MTCNN + FaceNet)
    ↓
Initializes EmbeddingStore (loads embeddings.pkl)
    ↓
Starts FastAPI server on http://localhost:8000
    ↓
User opens browser → index.html loads
```

### 2️⃣ **Registration Phase** (User adds a new person)
```
User clicks "Register Person" button
    ↓
Opens modal with webcam preview
    ↓
User enters name & clicks "Capture"
    ↓
Frontend sends: POST /register
  {
    "name": "John Doe",
    "image_base64": "..."  // Raw frame
  }
    ↓
Backend:
  1. Decode base64 image
  2. Run MTCNN → detect face
  3. Crop face region (full face, no mask crop)
  4. Preprocess → resize 160×160, normalize
  5. Run FaceNet → extract 512-D embedding
  6. Store in EmbeddingStore under "John Doe"
  7. Persist to embeddings.pkl
    ↓
Response: {"status": "registered"}
    ↓
UI updates: "John Doe" appears in Users list
```

### 3️⃣ **Live Recognition Phase** (Streaming + detection)
```
User clicks "Start Stream" button
    ↓
Frontend requests: GET /video_feed
    ↓
Backend camera thread:
  Every ~33ms (30 FPS):
    1. Capture frame from webcam
    2. Downscale to 320×240 for speed
    3. Every 4th frame (PROCESS_EVERY_N):
       a. Run MTCNN → find all faces in frame
       b. For each detected face:
          - Crop face region
          - Apply MASK_CROP_RATIO (top 58%)
          - Preprocess & normalize
          - Extract embedding via FaceNet
          - Compare with database (cosine similarity)
          - If similarity > COSINE_THRESHOLD (0.40):
            * Match found → Green box + name
          - Else:
            * Unknown → Red box + "UNKNOWN"
            * Save snapshot to alerts/
       c. Update cam.last_results
    4. Draw results (boxes + names) on frame
    5. Encode as JPEG
    6. Output as MJPEG stream
    ↓
Frontend receives MJPEG stream
    ↓
Browser displays live video with overlays
```

### 4️⃣ **Alert System** (Unknown face detection)
```
During live recognition, unknown face detected:
    ↓
Trigger _save_alert():
  1. Generate timestamp: YYYYMMdd_HHMMSS_microsec
  2. Save frame snapshot: alerts/unknown_TIMESTAMP.jpg
  3. Log entry: {timestamp, confidence, filename}
  4. Keep last 20 alerts (circular buffer)
    ↓
User clicks "Alerts" tab
    ↓
Frontend requests: GET /alerts
    ↓
Backend returns alert_log (last 20 unknowns)
    ↓
UI displays:
  - Timestamp
  - Confidence score
  - Thumbnail image
  - Links to view full snapshot
```

### 5️⃣ **User Management**
```
List Users:
  Frontend: GET /list_users
  Backend: Return all keys from EmbeddingStore
  UI: Display grid of registered faces

Delete User:
  Frontend: DELETE /delete_user/John Doe
  Backend: Remove entry from EmbeddingStore + persist
  UI: Remove from grid

Get Statistics:
  Frontend: GET /api/status
  Backend: Return {
    "total_detections": 1523,
    "known": 892,
    "unknown": 631,
    "registered_users": 8
  }
```

---

## 🤖 Machine Learning Models

### MTCNN (Multi-task Cascaded Convolutional Networks)
- **Purpose**: Face detection
- **Input**: RGB image
- **Output**: Bounding boxes [x1, y1, x2, y2] for each face
- **Why**: Fast, lightweight, reliable for masked faces
- **Config**:
  - `keep_all=True` → Detect all faces (not just max)
  - `min_face_size=40` → Ignore tiny noisy detections
  - `thresholds=[0.5, 0.6, 0.6]` → Relaxed for masks
  - `post_process=False` → Raw detections (faster)

### FaceNet (InceptionResnetV1)
- **Purpose**: Face embedding extraction
- **Input**: Preprocessed face (1, 3, 160, 160)
- **Output**: 512-dimensional embedding vector
- **Pre-trained on**: VGGFace2 dataset
- **Properties**:
  - L2-normalized (length = 1)
  - Close embeddings = similar faces
  - Robust to masks, angles, lighting

### Mask Handling Strategy
```
Registration (full face):
  Face detection → Full face crop → Process → Store embedding
  
Recognition (masked face):
  Face detection → Crop top 58% of face → Process → Compare
  
Why 58%?
  - Eyes: Fully visible & distinctive
  - Eyebrows: Fully visible & distinctive
  - Forehead: Fully visible
  - Nose bridge: Mostly visible
  - Excluded: Mouth, chin (covered by masks)
  
Result: Can match masked person against full-face registration
```

---

## 📊 Key Constants & Configuration

| Variable | Value | Purpose |
|----------|-------|---------|
| `FRAME_W, FRAME_H` | 320×240 | Streaming resolution (speed) |
| `COSINE_THRESHOLD` | 0.40 | Min similarity to match (lower=stricter) |
| `PROCESS_EVERY_N` | 4 | Process 1 in 4 frames (skip for speed) |
| `MASK_CROP_RATIO` | 0.58 | Use top 58% of face for recognition |
| `MIN_FACE_SIZE` | 40px | Ignore tiny detections |
| `REGISTER_FRAMES` | 1 | Frames captured per registration |
| `Device` | CPU | PyTorch device (change to CUDA for GPU) |

---

## 🔌 API Endpoints

### GET `/api/status`
Returns server health & analytics
```json
{
  "status": "ok",
  "models_loaded": true,
  "total_detections": 1523,
  "known_detections": 892,
  "unknown_detections": 631
}
```

### GET `/video_feed`
Streams MJPEG video with overlays
- **Content-Type**: `multipart/x-mixed-replace; boundary=frame`
- **Response**: Continuous JPEG stream

### POST `/register`
Register a new person
```json
{
  "name": "John Doe",
  "image_base64": "iVBORw0KGgoAAAANS..."
}
```
**Response**: `{"status": "registered", "user": "John Doe"}`

### GET `/list_users`
Get all registered people
**Response**: `["John Doe", "Jane Smith", "Bob Jones"]`

### DELETE `/delete_user/{name}`
Remove a person from database
**Response**: `{"status": "deleted", "user": "John Doe"}`

### GET `/alerts`
Get log of unknown face detections
**Response**:
```json
[
  {
    "timestamp": "20260418_022241_089177",
    "confidence": 0.35,
    "snapshot": "unknown_20260418_022241_089177.jpg"
  }
]
```

### GET `/download_alert/{filename}`
Download alert snapshot image

---

## 💾 Data Storage

### embeddings.pkl (Local File)
**Location**: `embeddings/embeddings.pkl`
**Format**: Python pickle (serialized dictionary)
**Structure**:
```python
{
  "John Doe": [
    np.array([0.12, 0.34, -0.45, ...]),  # 512-D vector
    np.array([0.11, 0.35, -0.46, ...]),  # Multiple registrations
  ],
  "Jane Smith": [
    np.array([0.89, -0.12, 0.34, ...]),
  ]
}
```
**Thread-safe**: Uses `threading.Lock()` for concurrent access
**Persistence**: Automatically saved to disk after each registration/deletion

### Alerts Directory
**Location**: `alerts/`
**Contents**: PNG/JPEG snapshots of unknown faces
**Naming**: `unknown_YYYYMMdd_HHMMSS_microsecs.jpg`
**Retention**: Last 20 alerts kept in memory; files persist indefinitely

---

## 🔐 Security & Performance Considerations

### Security
- ✅ Runs locally (no data sent to cloud)
- ✅ Embeddings stored locally
- ✅ No authentication (assumes local network)
- ⚠️ **Future**: Add password protection for admin panel

### Performance
- ✅ Downsamples frames (320×240) for speed
- ✅ Skips frames (processes 1 in 4)
- ✅ GPU support available (change device to CUDA)
- ✅ MJPEG compression for streaming
- ⚠️ **Bottleneck**: Face detection (MTCNN) is slower than matching

### Optimization Tips
```python
# For faster processing:
PROCESS_EVERY_N = 6  # Skip more frames
FRAME_W, FRAME_H = 240, 180  # Smaller resolution

# For better accuracy:
COSINE_THRESHOLD = 0.45  # Higher threshold
MASK_CROP_RATIO = 0.60  # Use slightly more of face
```

---

## 🚀 Workflow for Future Edits

### Adding a New Endpoint
1. Add route in `backend/main.py` (e.g., `@app.post("/your-endpoint")`)
2. Call appropriate utility function (e.g., `store.get_all()`)
3. Return JSON response
4. Add button/form in `frontend/index.html` to call it

### Changing Model Parameters
- Modify constants in `backend/main.py` (top section)
- No rebuild needed; restart server

### Improving Recognition Accuracy
- Adjust `COSINE_THRESHOLD` (lower = stricter)
- Adjust `MASK_CROP_RATIO` (tune for your use case)
- Register more examples per person
- Ensure good lighting during registration

### Adding GPU Support
```python
# In backend/main.py, change:
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

### Adding Email/SMS Alerts
```python
# Modify _save_alert() function to integrate:
from sendgrid import SendGridAPIClient  # Already in requirements!
# Send email when unknown face detected
```

---

## 📝 Development Notes

### Threading Model
- **Main thread**: FastAPI server
- **Camera thread**: Continuous frame capture & processing
- **Lock mechanism**: `threading.Lock()` protects EmbeddingStore

### Error Handling
- Invalid images → return "Unknown"
- No faces detected → skip frame
- Corrupted embeddings.pkl → recreate on first registration
- Camera unavailable → show placeholder in UI

### Testing
```bash
# Run tests:
cd backend
pytest ../tests/
```

---

## 🎓 Key Concepts for Future Development

1. **Cosine Similarity**: Measures angle between embeddings (0-1, higher=more similar)
2. **L2 Normalization**: Ensures all embeddings have length 1 (better comparison)
3. **MJPEG Streaming**: Sequence of JPEG frames over HTTP (no overhead of video codecs)
4. **Pickle Serialization**: Fast, human-readable dict → binary conversion
5. **Thread Safety**: Locks prevent race conditions when multiple requests access embeddings

---

## 📚 Resources & Documentation

- **FastAPI**: https://fastapi.tiangolo.com/
- **FaceNet Paper**: https://arxiv.org/abs/1503.03832
- **MTCNN Paper**: https://arxiv.org/abs/1604.02878
- **PyTorch**: https://pytorch.org/
- **OpenCV**: https://docs.opencv.org/

---

## ✅ Checklist for Common Modifications

- [ ] Change listening port → Edit `start.bat` (change `--port 8000`)
- [ ] Adjust frame rate → Edit `FRAME_W, FRAME_H` and `cap.set(cv2.CAP_PROP_FPS, 30)`
- [ ] Store embeddings in database → Replace pickle with PostgreSQL/MongoDB
- [ ] Add user authentication → Add JWT tokens to API
- [ ] Deploy to cloud → Containerize with Docker, use cloud storage
- [ ] Support multiple cameras → Modify CameraState to manage multiple sources

