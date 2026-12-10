# Ai-Model — Edge Camera Face Detection Gateway

Standalone **PyTorch MTCNN + OpenCV** camera gateway (local folder: `AI Model`, GitHub repository: `Ai-Model`) for the Dual-Gate AI Face Recognition Attendance System.

## Key Features
- **Automatic Network Camera Switching (`--mode auto`):**
  - Connected to `OFFICE_WIFI_SSIDS` (or office RTSP camera reachable) → uses **Office Mode** (both RTSP cameras for Gate 1 LOGIN & Gate 2 LOGOUT).
  - Connected to `PHONE_WIFI_SSIDS` or away from office network → uses **Laptop Mode** (built-in webcam for LOGIN), and hot-swaps live if Wi-Fi changes.
- Non-blocking `ThreadedCamera` RTSP reader with fast TCP reachability pre-check and segfault-safe shutdown (`q` / `Ctrl+C`)
- Real-time live preview frame relay (`POST /api/stream/frame`) for the web dashboard alongside backend attendance capture (`POST /api/attendance/process`)
- **Passive Video Liveness & Tracking (`MultiFaceTracker`, `TrackedFaceBuffer`):** Collects 5 distinct crisp (`>= 42.0` Laplacian) `2.7x` context frames (`MIN_SHARPNESS_LAPLACIAN=42.0`, `MJPG 1280x720`, `frame_seq` + SHA-256 frame-reuse guard, `4.0s` local stale expiry) with `640px` scaled `MTCNN` detection and bounded async submission (`MAX_PENDING_BACKEND_REQUESTS=4`).
- **Transient Failure Retry (`LIVENESS_RETRY_COOLDOWN_SECONDS=2.0`):** Resets stationary suppression after `liveness_uncertain`, `alignment_failed`, or HTTP/network errors (`SPOOF` uses `5.0s`), locking stationary suppression only after handled attendance results.
- **Explicit Profiles (`--profile local_dual | office`):** Isolates HP Built-in (`SYSTEM_CAM`) + Logitech C270 (`LAPTOP_LOGOUT_CAM`) via `/dev/v4l/by-id/*` without modifying `.env` RTSP URLs.

## Setup & Run

1. **Create `.env` from template:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set `OFFICE_WIFI_SSIDS`, optional `PHONE_WIFI_SSIDS`, and your office RTSP camera URLs.

2. **Create virtual environment & install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run (Auto Wi-Fi Mode by default):**
   ```bash
   python stream.py
   ```
   Or force a specific mode manually:
   ```bash
   python stream.py --mode office
   python stream.py --mode laptop
   python stream.py --profile local_dual
   ```
   Press `q` in the OpenCV window (or `Ctrl+C`) to stop cleanly.
