"""
FaceGuard - Lightweight local masked-face recognition for 8GB RAM systems.
Authorized-person-only workflow (no category logic).
"""

import json
import logging
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("faceguard")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DB_DIR = BASE_DIR / "database"
DB_PATH = DB_DIR / "faceguard.db"
ALERTS_ROOT = BASE_DIR / "alerts"
PRELOAD_MANIFEST_PATH = DB_DIR / "preload_manifest.json"
REGISTERED_PEOPLE_ROOT = DB_DIR / "registered_people"

DB_DIR.mkdir(parents=True, exist_ok=True)
ALERTS_ROOT.mkdir(parents=True, exist_ok=True)
REGISTERED_PEOPLE_ROOT.mkdir(parents=True, exist_ok=True)

FRAME_W, FRAME_H = 640, 480
DETECT_EVERY_N = 3
JPEG_QUALITY = 65
CAMERA_STARTUP_TIMEOUT_SECONDS = 5.0
MASK_CROP_RATIO = 0.58
MIN_FACE_SIZE = 40
MAX_FACES_PER_FRAME = 5
UNKNOWN_COOLDOWN_SECONDS = 20
FACE_CACHE_SECONDS = 7
COSINE_THRESHOLD = 0.10
DETECTOR_DOWNSCALE = 0.5
CAMERA_INDICES = (0, 1, 2)

try:
    import torch
    from facenet_pytorch import InceptionResnetV1, MTCNN

    DEVICE = torch.device("cpu")
    detector = MTCNN(
        keep_all=True,
        min_face_size=MIN_FACE_SIZE,
        thresholds=[0.6, 0.7, 0.8],
        post_process=False,
        device=DEVICE,
    )
    embedder = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    MODELS_LOADED = True
    log.info("Models loaded")
except Exception as exc:
    log.warning("Model load failed: %s", exc)
    MODELS_LOADED = False
    detector = None
    embedder = None


def db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def column_exists(conn: sqlite3.Connection, table: str, col: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r["name"] == col for r in rows)


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def ensure_registered_category(conn: sqlite3.Connection) -> Optional[int]:
    if not column_exists(conn, "persons", "category_id"):
        return None

    if not table_exists(conn, "categories"):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS categories (
                category_id INTEGER PRIMARY KEY AUTOINCREMENT,
                category_name TEXT NOT NULL UNIQUE
            )
            """
        )

    row = conn.execute(
        "SELECT category_id FROM categories WHERE category_name = ?",
        ("Registered",),
    ).fetchone()
    if row:
        return int(row["category_id"])

    conn.execute("INSERT INTO categories (category_name) VALUES (?)", ("Registered",))
    row = conn.execute(
        "SELECT category_id FROM categories WHERE category_name = ?",
        ("Registered",),
    ).fetchone()
    return int(row["category_id"])


def init_db() -> None:
    conn = db_conn()
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS persons (
                person_id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                unique_id TEXT NOT NULL UNIQUE,
                embedding_path TEXT NOT NULL,
                image_path TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                image_path TEXT NOT NULL,
                similarity_score REAL NOT NULL
            )
            """
        )

        # Backward compatibility: if old alerts table has category_id, keep it.
        # If it doesn't, current schema is already correct.
    conn.close()


init_db()


class CameraState:
    def __init__(self) -> None:
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.frame_lock = threading.Lock()
        self.result_lock = threading.Lock()
        self.last_frame: Optional[np.ndarray] = None
        self.last_annotated: Optional[np.ndarray] = None
        self.last_results: List[dict] = []
        self.last_unknown_popup: Optional[dict] = None
        self.last_camera_error: str = ""
        self.last_camera_index: Optional[int] = None
        self.last_camera_backend: str = ""
        self.total_detections = 0
        self.authorized_detections = 0
        self.unknown_detections = 0


cam = CameraState()
frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
alert_queue: queue.Queue[dict] = queue.Queue(maxsize=50)


@dataclass
class PersonEmbedding:
    person_id: int
    full_name: str
    unique_id: str
    embedding: np.ndarray


class RecognitionStore:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.people: List[PersonEmbedding] = []
        self.face_cache: Dict[str, Tuple[str, float, float]] = {}
        self.unknown_cooldown: Dict[str, float] = {}

    def refresh_people(self) -> int:
        people = self._load_people()
        with self.lock:
            self.people = people
            self.face_cache.clear()
            self.unknown_cooldown.clear()
        return len(people)

    def _load_people(self) -> List[PersonEmbedding]:
        conn = db_conn()
        has_category_id = column_exists(conn, "persons", "category_id")

        if has_category_id:
            rows = conn.execute(
                """
                SELECT person_id, full_name, unique_id, embedding_path
                FROM persons
                ORDER BY person_id ASC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT person_id, full_name, unique_id, embedding_path
                FROM persons
                ORDER BY person_id ASC
                """
            ).fetchall()
        conn.close()

        loaded: List[PersonEmbedding] = []
        for row in rows:
            emb_path = Path(row["embedding_path"])
            if not emb_path.exists():
                continue
            try:
                emb = np.load(str(emb_path)).astype(np.float32)
                loaded.append(
                    PersonEmbedding(
                        person_id=row["person_id"],
                        full_name=row["full_name"],
                        unique_id=row["unique_id"],
                        embedding=emb,
                    )
                )
            except Exception:
                continue
        return loaded


rec_store = RecognitionStore()
rec_store.refresh_people()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b) / denom)


def preprocess_face(face_bgr: np.ndarray):
    if face_bgr is None or face_bgr.size == 0:
        return None
    h, _ = face_bgr.shape[:2]
    crop_h = max(1, int(h * MASK_CROP_RATIO))
    face_bgr = face_bgr[:crop_h, :]
    resized = cv2.resize(face_bgr, (160, 160))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 127.5) - 1.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


def preprocess_registration_face(face_bgr: np.ndarray):
    if face_bgr is None or face_bgr.size == 0:
        return None
    resized = cv2.resize(face_bgr, (160, 160))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 127.5) - 1.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


def get_embedding(face_tensor) -> Optional[np.ndarray]:
    if not MODELS_LOADED or face_tensor is None:
        return None
    with torch.no_grad():
        emb = embedder(face_tensor)
        emb = emb / emb.norm(dim=1, keepdim=True)
    return emb.cpu().numpy()[0].astype(np.float32)


def build_embedding_from_image(image_path: Path) -> Optional[np.ndarray]:
    if not MODELS_LOADED:
        return None

    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        return None

    boxes = detect_faces(image)
    if boxes:
        x1, y1, x2, y2 = boxes[0]
        image = image[y1:y2, x1:x2]

    face_tensor = preprocess_registration_face(image)
    return get_embedding(face_tensor)


def sync_registered_people_folder() -> int:
    image_patterns = ("profile.jpg", "profile.jpeg", "profile.png", "*.jpg", "*.jpeg", "*.png")
    current_ids = set()
    synced = 0

    conn = db_conn()
    with conn:
        category_id = ensure_registered_category(conn)
        for person_dir in sorted(REGISTERED_PEOPLE_ROOT.iterdir()):
            if not person_dir.is_dir():
                continue

            full_name = person_dir.name.strip()
            if not full_name:
                continue

            unique_id = f"folder_{person_dir.name.lower().replace(' ', '_')}"
            current_ids.add(unique_id)

            image_path = None
            for pattern in image_patterns:
                matches = sorted(person_dir.glob(pattern))
                if matches:
                    image_path = matches[0]
                    break

            if image_path is None:
                log.warning("Skipping registered folder '%s': no image found", person_dir.name)
                continue

            embedding_path = person_dir / "embedding.npy"
            if not embedding_path.exists() or embedding_path.stat().st_mtime < image_path.stat().st_mtime:
                emb = build_embedding_from_image(image_path)
                if emb is None:
                    log.warning("Skipping registered folder '%s': could not generate embedding", person_dir.name)
                    continue
                np.save(str(embedding_path), emb.astype(np.float32))

            if category_id is None:
                conn.execute(
                    """
                    INSERT INTO persons (full_name, unique_id, embedding_path, image_path)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(unique_id) DO UPDATE SET
                        full_name = excluded.full_name,
                        embedding_path = excluded.embedding_path,
                        image_path = excluded.image_path
                    """,
                    (full_name, unique_id, str(embedding_path), str(image_path)),
                )
            else:
                exists = conn.execute(
                    "SELECT person_id FROM persons WHERE unique_id = ?",
                    (unique_id,),
                ).fetchone()
                if exists:
                    conn.execute(
                        """
                        UPDATE persons
                        SET full_name = ?, category_id = ?, embedding_path = ?, image_path = ?
                        WHERE unique_id = ?
                        """,
                        (full_name, category_id, str(embedding_path), str(image_path), unique_id),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO persons (full_name, unique_id, category_id, embedding_path, image_path)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (full_name, unique_id, category_id, str(embedding_path), str(image_path)),
                    )
            synced += 1

        folder_rows = conn.execute(
            "SELECT unique_id FROM persons WHERE unique_id LIKE 'folder_%'"
        ).fetchall()
        stale_ids = [row["unique_id"] for row in folder_rows if row["unique_id"] not in current_ids]
        for unique_id in stale_ids:
            conn.execute("DELETE FROM persons WHERE unique_id = ?", (unique_id,))

    conn.close()
    if synced:
        log.info("Synced %s registered person(s) from folder", synced)
    return synced


def try_open_camera() -> Tuple[Optional[cv2.VideoCapture], Optional[int], str, str]:
    backend_options: List[Tuple[str, Optional[int]]] = []
    for backend_name in ("CAP_DSHOW", "CAP_MSMF"):
        backend_value = getattr(cv2, backend_name, None)
        if backend_value is not None:
            backend_options.append((backend_name, backend_value))
    backend_options.append(("default", None))

    attempts: List[str] = []
    for idx in CAMERA_INDICES:
        for backend_name, backend in backend_options:
            trial = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
            if not trial.isOpened():
                attempts.append(f"{backend_name}:{idx}=open_failed")
                trial.release()
                continue

            trial.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            trial.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            trial.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = trial.read()
            if ok and frame is not None and frame.size > 0:
                return trial, idx, backend_name, ""

            attempts.append(f"{backend_name}:{idx}=read_failed")
            trial.release()

    error = "No working camera source found. Tried " + ", ".join(attempts)
    return None, None, "", error


def preload_people_from_manifest() -> int:
    if not PRELOAD_MANIFEST_PATH.exists():
        return 0

    try:
        payload = json.loads(PRELOAD_MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Failed to read preload manifest: %s", exc)
        return 0

    persons = payload.get("persons", [])
    if not persons:
        return 0

    conn = db_conn()
    loaded = 0

    with conn:
        for item in persons:
            try:
                full_name = str(item["full_name"]).strip()
                unique_id = str(item["unique_id"]).strip()
                image_path = Path(str(item["image_path"]).strip())
                embedding_path_raw = item.get("embedding_path")
            except Exception:
                continue

            if not full_name or not unique_id:
                continue

            if not image_path.is_absolute():
                image_path = BASE_DIR / image_path

            if embedding_path_raw:
                embedding_path = Path(str(embedding_path_raw).strip())
                if not embedding_path.is_absolute():
                    embedding_path = BASE_DIR / embedding_path
            else:
                embedding_path = image_path.with_name("embedding.npy")

            if not image_path.exists():
                log.warning("Skipping preload person '%s': image missing at %s", full_name, image_path)
                continue

            if not embedding_path.exists():
                emb = build_embedding_from_image(image_path)
                if emb is None:
                    log.warning("Skipping preload person '%s': could not generate embedding", full_name)
                    continue
                embedding_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(embedding_path), emb.astype(np.float32))

            conn.execute(
                """
                INSERT INTO persons (full_name, unique_id, embedding_path, image_path)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(unique_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    embedding_path = excluded.embedding_path,
                    image_path = excluded.image_path
                """,
                (full_name, unique_id, str(embedding_path), str(image_path)),
            )
            loaded += 1

    conn.close()
    if loaded:
        log.info("Preloaded %s person(s) from manifest", loaded)
    return loaded


rec_store.refresh_people()


def make_face_key(box: List[int]) -> str:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return f"{cx // 40}_{cy // 40}"


def match_embedding(query_emb: np.ndarray) -> Tuple[str, float, str]:
    with rec_store.lock:
        people = list(rec_store.people)
    if not people:
        return "Unknown Person", 0.0, "Unknown Person"

    best_name = "Unknown Person"
    best_score = -1.0
    for person in people:
        score = cosine_similarity(query_emb, person.embedding)
        if score > best_score:
            best_score = score
            best_name = person.full_name

    if best_score >= COSINE_THRESHOLD:
        return best_name, best_score, "Authorized Person"
    return "Unknown Person", max(0.0, best_score), "Unknown Person"


def detect_faces(frame: np.ndarray) -> List[List[int]]:
    if not MODELS_LOADED:
        return []

    small_w = max(1, int(frame.shape[1] * DETECTOR_DOWNSCALE))
    small_h = max(1, int(frame.shape[0] * DETECTOR_DOWNSCALE))
    small = cv2.resize(frame, (small_w, small_h))
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    try:
        boxes, _ = detector.detect(rgb_small)
    except Exception:
        boxes = None

    if boxes is None:
        return []

    scale_x = frame.shape[1] / float(small_w)
    scale_y = frame.shape[0] / float(small_h)

    converted: List[List[int]] = []
    for b in boxes[:MAX_FACES_PER_FRAME]:
        x1, y1, x2, y2 = b
        fx1, fy1 = int(max(0, x1 * scale_x)), int(max(0, y1 * scale_y))
        fx2, fy2 = int(min(frame.shape[1], x2 * scale_x)), int(min(frame.shape[0], y2 * scale_y))
        if (fx2 - fx1) < MIN_FACE_SIZE or (fy2 - fy1) < MIN_FACE_SIZE:
            continue
        converted.append([fx1, fy1, fx2, fy2])
    return converted


sync_registered_people_folder()
rec_store.refresh_people()


def persist_unknown_alert(similarity: float, face_image: Optional[np.ndarray] = None) -> str:
    now = datetime.now()
    date_part = now.strftime("%Y-%m-%d")
    time_part = now.strftime("%H:%M:%S")
    timestamp = now.strftime("%Y%m%d_%H%M%S_%f")
    
    image_path = ""
    if face_image is not None:
        try:
            img_filename = f"unknown_{timestamp}.jpg"
            img_filepath = ALERTS_ROOT / img_filename
            cv2.imwrite(str(img_filepath), face_image)
            image_path = img_filename
            log.info(f"Saved unknown alert image: {img_filename}")
        except Exception as e:
            log.warning(f"Failed to save alert image: {e}")

    conn = db_conn()
    has_category_id = column_exists(conn, "alerts", "category_id")
    with conn:
        if has_category_id:
            conn.execute(
                """
                INSERT INTO alerts (date, time, category_id, image_path, similarity_score)
                VALUES (?, ?, NULL, ?, ?)
                """,
                (date_part, time_part, image_path, float(similarity)),
            )
        else:
            conn.execute(
                """
                INSERT INTO alerts (date, time, image_path, similarity_score)
                VALUES (?, ?, ?, ?)
                """,
                (date_part, time_part, image_path, float(similarity)),
            )
    conn.close()
    return image_path


def alert_writer_worker() -> None:
    while True:
        item = alert_queue.get()
        if item is None:
            break
        similarity = float(item.get("similarity", 0.0))
        image_path = persist_unknown_alert(similarity, item.get("face_image"))
        with cam.result_lock:
            cam.last_unknown_popup = {
                "time": item.get("time") or datetime.now().isoformat(),
                "message": "Unknown Person",
                "score": round(similarity, 3),
                "image_path": image_path,
            }


alert_thread = threading.Thread(target=alert_writer_worker, daemon=True)
alert_thread.start()


def annotate(frame: np.ndarray, results: List[dict]) -> np.ndarray:
    for r in results:
        x1, y1, x2, y2 = r["box"]
        name = r["name"]
        status = r["status"]
        score = r["confidence"]
        matched = status == "Authorized Person"
        color = (0, 200, 0) if matched else (0, 0, 220)
        label = f"{name} | {status} | {score:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.putText(
        frame,
        f"FaceGuard {datetime.now().strftime('%H:%M:%S')}",
        (10, FRAME_H - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
    )
    return frame


def recognition_worker() -> None:
    frame_index = 0
    latest_boxes: List[List[int]] = []

    while True:
        frame = frame_queue.get()
        if frame is None:
            break

        frame_index += 1
        results: List[dict] = []

        if frame_index % DETECT_EVERY_N == 0:
            latest_boxes = detect_faces(frame)

        now_ts = time.time()

        for box in latest_boxes[:MAX_FACES_PER_FRAME]:
            key = make_face_key(box)

            with rec_store.lock:
                cached = rec_store.face_cache.get(key)
            if cached and cached[2] > now_ts:
                name, score, _ = cached
                status = "Authorized Person" if name != "Unknown Person" else "Unknown Person"
                results.append({"box": box, "name": name, "status": status, "confidence": score})
                continue

            x1, y1, x2, y2 = box
            face = frame[y1:y2, x1:x2]
            face_tensor = preprocess_face(face)
            emb = get_embedding(face_tensor)

            if emb is None:
                name, score, status = "Unknown Person", 0.0, "Unknown Person"
            else:
                name, score, status = match_embedding(emb)

            with rec_store.lock:
                rec_store.face_cache[key] = (name, score, now_ts + FACE_CACHE_SECONDS)

            results.append({"box": box, "name": name, "status": status, "confidence": score})

            with cam.result_lock:
                cam.total_detections += 1
                if status == "Authorized Person":
                    cam.authorized_detections += 1
                else:
                    cam.unknown_detections += 1

            if status == "Unknown Person":
                with rec_store.lock:
                    last_alert = rec_store.unknown_cooldown.get(key, 0.0)
                if now_ts - last_alert >= UNKNOWN_COOLDOWN_SECONDS:
                    with rec_store.lock:
                        rec_store.unknown_cooldown[key] = now_ts
                    # Capture the face region for the alert
                    x1, y1, x2, y2 = box
                    face_crop = frame[y1:y2, x1:x2].copy()
                    try:
                        alert_queue.put_nowait(
                            {
                                "similarity": score,
                                "face_image": face_crop,
                                "time": datetime.now().isoformat(),
                            }
                        )
                    except queue.Full:
                        pass

        annotated = annotate(frame.copy(), results)
        with cam.result_lock:
            cam.last_results = results
            cam.last_annotated = annotated


def camera_worker(camera_index: int = 0) -> None:
    while True:
        cap, selected_index, backend_name, camera_error = try_open_camera()
        if cap is None:
            log.error(camera_error)
            with cam.result_lock:
                cam.last_camera_error = camera_error
                cam.last_camera_index = None
                cam.last_camera_backend = ""
            cam.running = False
            return

        log.info("Camera opened on index %s via %s", selected_index, backend_name)

        cam.cap = cap
        cam.running = True
        read_failures = 0
        with cam.result_lock:
            cam.last_camera_error = ""
            cam.last_camera_index = selected_index
            cam.last_camera_backend = backend_name

        while cam.running:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                read_failures += 1
                with cam.result_lock:
                    cam.last_camera_error = f"Camera read failed on index {selected_index} via {backend_name}"
                if read_failures >= 10:
                    log.warning(
                        "Camera read failed repeatedly on index %s via %s; reopening source",
                        selected_index,
                        backend_name,
                    )
                    break
                time.sleep(0.05)
                continue

            read_failures = 0
            with cam.result_lock:
                cam.last_camera_error = ""

            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            with cam.frame_lock:
                cam.last_frame = frame.copy()

            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                frame_queue.put_nowait(frame)
            except queue.Full:
                pass

        cap.release()
        cam.cap = None
        with cam.result_lock:
            cam.last_camera_index = None
            cam.last_camera_backend = ""

        if not cam.running:
            break

        time.sleep(0.2)


camera_thread: Optional[threading.Thread] = None
recognition_thread: Optional[threading.Thread] = None


def ensure_workers() -> None:
    global camera_thread, recognition_thread
    sync_registered_people_folder()
    rec_store.refresh_people()

    if recognition_thread is None or not recognition_thread.is_alive():
        recognition_thread = threading.Thread(target=recognition_worker, daemon=True)
        recognition_thread.start()

    if camera_thread is None or not camera_thread.is_alive():
        camera_thread = threading.Thread(target=camera_worker, daemon=True)
        camera_thread.start()


def stop_workers() -> None:
    cam.running = False


app = FastAPI(title="FaceGuard", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/stream")
def stream():
    ensure_workers()

    def gen():
        startup_deadline = time.time() + CAMERA_STARTUP_TIMEOUT_SECONDS

        while True:
            with cam.result_lock:
                frame = cam.last_annotated.copy() if cam.last_annotated is not None else None
            if frame is None:
                with cam.frame_lock:
                    frame = cam.last_frame.copy() if cam.last_frame is not None else None

            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    time.sleep(0.03)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                continue

            worker_alive = camera_thread is not None and camera_thread.is_alive()
            if cam.running or worker_alive or time.time() < startup_deadline:
                time.sleep(0.03)
                continue
            break

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/stream/stop")
def stream_stop():
    stop_workers()
    return {"status": "stopped"}


@app.get("/api/health")
def health():
    return {"ok": True, "models": MODELS_LOADED}


@app.post("/api/persons/reload")
def reload_persons():
    count = rec_store.refresh_people()
    return {"status": "ok", "authorized_persons": count}


@app.get("/api/users")
def list_users():
    conn = db_conn()
    has_category_name = column_exists(conn, "categories", "category_name") and column_exists(conn, "persons", "category_id")
    if has_category_name:
        rows = conn.execute(
            """
            SELECT p.person_id, p.full_name, p.unique_id
            FROM persons p
            ORDER BY p.person_id DESC
            """
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT person_id, full_name, unique_id
            FROM persons
            ORDER BY person_id DESC
            """
        ).fetchall()
    conn.close()
    return {"users": [dict(r) for r in rows]}


@app.get("/api/alerts")
def list_alerts(limit: int = 20):
    conn = db_conn()
    has_category_id = column_exists(conn, "alerts", "category_id")
    if has_category_id:
        rows = conn.execute(
            """
            SELECT alert_id, date, time, image_path, similarity_score
            FROM alerts
            ORDER BY alert_id DESC
            LIMIT ?
            """,
            (max(1, min(200, limit)),),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT alert_id, date, time, image_path, similarity_score
            FROM alerts
            ORDER BY alert_id DESC
            LIMIT ?
            """,
            (max(1, min(200, limit)),),
        ).fetchall()
    conn.close()
    return {"alerts": [dict(r) for r in rows]}


@app.get("/api/status")
def status():
    with cam.result_lock:
        detections = list(cam.last_results)
        popup = cam.last_unknown_popup
        cam.last_unknown_popup = None
        camera_error = cam.last_camera_error
        camera_index = cam.last_camera_index
        camera_backend = cam.last_camera_backend
        totals = {
            "total_detections": cam.total_detections,
            "known_detections": cam.authorized_detections,
            "unknown_detections": cam.unknown_detections,
        }

    conn = db_conn()
    recent = conn.execute(
        """
        SELECT alert_id, date, time, image_path, similarity_score
        FROM alerts
        ORDER BY alert_id DESC
        LIMIT 5
        """
    ).fetchall()
    auth_count = conn.execute("SELECT COUNT(*) AS cnt FROM persons").fetchone()["cnt"]
    conn.close()

    return {
        "models_loaded": MODELS_LOADED,
        "camera_open": cam.running,
        "recognition_active": cam.running,
        "camera_error": camera_error,
        "camera_index": camera_index,
        "camera_backend": camera_backend,
        "authorized_persons": int(auth_count),
        "detections": detections,
        "recent_alerts": [dict(r) for r in recent],
        "unknown_popup": popup,
        **totals,
    }


@app.get("/api/analytics")
def analytics():
    today = datetime.now().strftime("%Y-%m-%d")
    conn = db_conn()
    row = conn.execute("SELECT COUNT(*) AS cnt FROM alerts WHERE date = ?", (today,)).fetchone()
    auth_count = conn.execute("SELECT COUNT(*) AS cnt FROM persons").fetchone()["cnt"]
    conn.close()

    with cam.result_lock:
        return {
            "total_detections": cam.total_detections,
            "known_detections": cam.authorized_detections,
            "unknown_detections": cam.unknown_detections,
            "alerts_today": int(row["cnt"]),
            "authorized_persons": int(auth_count),
        }


@app.get("/api/camera/test")
def camera_test():
    cap, camera_index, backend_name, camera_error = try_open_camera()
    if cap is not None:
        ok, frame = cap.read()
        cap.release()
        return {
            "ok": bool(ok and frame is not None and frame.size > 0),
            "camera_index": camera_index,
            "camera_backend": backend_name,
            "camera_error": "",
        }

    return {
        "ok": False,
        "camera_index": None,
        "camera_backend": "",
        "camera_error": camera_error,
    }


@app.get("/api/alert/image/{image_name}")
def get_alert_image(image_name: str):
    """Serve alert images from the alerts directory."""
    try:
        # Sanitize filename to prevent directory traversal
        if ".." in image_name or "/" in image_name or "\\" in image_name:
            return {"error": "Invalid image name"}, 400
        
        image_path = ALERTS_ROOT / image_name
        if not image_path.exists():
            return {"error": "Image not found"}, 404
        
        return FileResponse(image_path, media_type="image/jpeg")
    except Exception as e:
        log.error(f"Error serving alert image: {e}")
        return {"error": "Failed to serve image"}, 500


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
