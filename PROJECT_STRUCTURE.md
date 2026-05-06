# FaceGuard Project Structure

This project is organized for a simple authorized-vs-unknown face recognition workflow.

## Root
- `backend/` : FastAPI backend and recognition engine
- `frontend/` : Dashboard UI (HTML/CSS/JS)
- `database/` : SQLite DB + local embedding/profile file references
- `tests/` : API/backend tests
- `alerts/` : Runtime alert folder (currently no photo saving for unknowns)
- `README.md` : Main setup instructions
- `ARCHITECTURE.md` : Technical architecture notes
- `requirements.txt` : Python dependencies
- `start.bat` / `start.sh` : Quick start scripts

## Backend
- `backend/main.py` : Main app, camera thread, recognition thread, APIs
- `backend/preload_manifest.py` : Bulk preload persons metadata into SQLite

## Frontend
- `frontend/index.html` : Dashboard with Dashboard/Persons/Alerts tabs

## Database
- `database/faceguard.db` : SQLite database
- `database/categories/...` : Existing local person file layout from older versions (still supported)
- `database/preload_manifest.json` : Example preload manifest

## Recommended workflow
1. Preload authorized persons into DB (and embedding files).
2. Start backend (`uvicorn backend.main:app ...`).
3. Open dashboard and start camera.
4. Monitor Authorized Person / Unknown Person detections.
