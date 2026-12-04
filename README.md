# Ai-Model — Edge Camera Face Detection Gateway

Standalone **PyTorch MTCNN + OpenCV** camera gateway (local folder: `AI Model`, GitHub repository: `Ai-Model`) for the Dual-Gate AI Face Recognition Attendance System.

## Key Features
- **Automatic Network Camera Switching (`--mode auto`):**
  - Connected to `OFFICE_WIFI_SSIDS` (or office RTSP camera reachable) → uses **Office Mode** (both RTSP cameras for Gate 1 LOGIN & Gate 2 LOGOUT).
  - Connected to `PHONE_WIFI_SSIDS` or away from office network → uses **Laptop Mode** (built-in webcam for LOGIN), and hot-swaps live if Wi-Fi changes.
- Non-blocking `ThreadedCamera` RTSP reader with fast TCP reachability pre-check and segfault-safe shutdown (`q` / `Ctrl+C`)
- Real-time live preview frame relay (`POST /api/stream/frame`) for the web dashboard alongside backend attendance capture (`POST /api/attendance/process`)
- Stationary capture retry guard (`awaiting_first_capture`) and `UNCLEAR_FALLBACK_SECONDS` unknown routing for persistently blurry faces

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
   ```
   Press `q` in the OpenCV window (or `Ctrl+C`) to stop cleanly.
