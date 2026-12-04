"""AI camera gateway for AIFace attendance.

Supports automatic network-based camera switching (--mode or CAMERA_MODE in .env):
- auto (default): Uses both office RTSP cameras on company Wi-Fi/LAN (Techgentsia),
  and automatically switches to the laptop/system webcam on phone hotspot (Galaxy A55)
  or whenever the office network is unavailable.
- office: Forces both office RTSP cameras (Gate 1 LOGIN + Gate 2 LOGOUT).
- laptop: Forces the laptop/system webcam for LOGIN (and optional Gate 2 LOGOUT).

Camera sources and credentials must be configured in .env, never hard-coded.
"""
import argparse
import os
import signal
import socket
import subprocess
import threading
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

# Reduce OpenCV FFMPEG RTSP hang from 30s to 5s and use reliable TCP framing
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"facenet_pytorch\..*")

import cv2
import numpy as np
import requests
import torch
from dotenv import load_dotenv
from facenet_pytorch import MTCNN

load_dotenv(Path(__file__).resolve().parent / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000/api/attendance/process")


def _build_stream_frame_url(attendance_url: str) -> str:
    parts = urlsplit(attendance_url)
    return urlunsplit((parts.scheme, parts.netloc, "/api/stream/frame", "", ""))


STREAM_FRAME_URL = os.getenv(
    "STREAM_FRAME_URL", _build_stream_frame_url(BACKEND_URL)
).strip()
STREAM_PREVIEW_INTERVAL_SECONDS = max(
    0.5, float(os.getenv("STREAM_PREVIEW_INTERVAL_SECONDS", "1.2"))
)
MIN_SHARPNESS = float(os.getenv("MIN_SHARPNESS_LAPLACIAN", "80.0"))
MOVEMENT_THRESHOLD_PX = int(os.getenv("STATIONARY_MOVEMENT_PIXELS", "25"))
MOTION_DEBOUNCE_SECONDS = float(os.getenv("MOTION_DEBOUNCE_SECONDS", "1.2"))
FACE_LOST_RESET_SECONDS = float(os.getenv("FACE_LOST_RESET_SECONDS", "1.5"))
UNCLEAR_FALLBACK_SECONDS = max(0.5, float(os.getenv("UNCLEAR_FALLBACK_SECONDS", "1.5")))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("BACKEND_REQUEST_TIMEOUT_SECONDS", "3.5"))

DEFAULT_CAMERA_MODE = os.getenv("CAMERA_MODE", "auto").strip().lower() or "auto"
CAM_SYSTEM_LOGIN_SRC = os.getenv("CAM_SYSTEM_LOGIN_SRC", os.getenv("CAM_LOGIN_SRC", "0")).strip()
CAM_OFFICE_LOGIN_SRC = os.getenv("CAM_OFFICE_LOGIN_SRC", os.getenv("CAM1_RTSP_URL", "")).strip()
CAM_OFFICE_LOGOUT_SRC = os.getenv(
    "CAM_OFFICE_LOGOUT_SRC",
    os.getenv("CAM_LOGOUT_SRC", os.getenv("CAM2_RTSP_URL", "")),
).strip()
CAM_LAPTOP_LOGOUT_SRC = os.getenv("CAM_LAPTOP_LOGOUT_SRC", "").strip()

OFFICE_WIFI_SSIDS = [
    item.strip().lower()
    for item in os.getenv("OFFICE_WIFI_SSIDS", "Techgentsia").split(",")
    if item.strip()
]
PHONE_WIFI_SSIDS = [
    item.strip().lower()
    for item in os.getenv("PHONE_WIFI_SSIDS", "Galaxy A55").split(",")
    if item.strip()
]
AUTO_SWITCH_CHECK_SECONDS = max(
    3.0, float(os.getenv("AUTO_SWITCH_CHECK_SECONDS", "10.0"))
)
RTSP_PROBE_TIMEOUT_SECONDS = max(
    0.3, float(os.getenv("RTSP_PROBE_TIMEOUT_SECONDS", "1.0"))
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
mtcnn = MTCNN(keep_all=True, min_face_size=60, thresholds=[0.6, 0.7, 0.7], factor=0.709, device=DEVICE)
running = True


def signal_handler(sig, frame):
    global running
    print("\n[*] Shutting down edge video pipelines...")
    running = False


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def is_rtsp_source(src: str) -> bool:
    lowered = str(src).strip().lower()
    return lowered.startswith(("rtsp://", "rtmp://", "http://", "https://"))


def mask_camera_source(src: str) -> str:
    """Hide username/password when printing RTSP URLs to console logs."""
    raw = str(src).strip()
    if not is_rtsp_source(raw):
        return f"device:{raw}"
    parts = urlsplit(raw)
    if "@" not in parts.netloc:
        return raw
    host_part = parts.netloc.split("@", 1)[1]
    return urlunsplit((parts.scheme, f"***:***@{host_part}", parts.path, parts.query, parts.fragment))


def get_active_wifi_ssid() -> Optional[str]:
    """Return currently connected Wi-Fi SSID on Linux via NetworkManager (nmcli)."""
    try:
        proc = subprocess.run(
            ["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi", "list", "--rescan", "no"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("yes:"):
                    ssid = line.split(":", 1)[1].strip()
                    if ssid:
                        return ssid
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    try:
        conn_proc = subprocess.run(
            ["nmcli", "-t", "-f", "TYPE,NAME", "connection", "show", "--active"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if conn_proc.returncode == 0:
            for line in conn_proc.stdout.splitlines():
                if ":" in line:
                    conn_type, conn_name = line.split(":", 1)
                    if ("wireless" in conn_type.lower() or conn_type.strip().lower() == "wifi") and conn_name.strip():
                        return conn_name.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return None


def is_rtsp_reachable(rtsp_url: str, timeout: float = RTSP_PROBE_TIMEOUT_SECONDS) -> bool:
    """Check whether an office RTSP camera IP:port accepts TCP connections."""
    if not is_rtsp_source(rtsp_url):
        return False
    parsed = urlsplit(rtsp_url)
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or 554
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_network_camera_mode(
    active_ssid: Optional[str] = None,
    office_ssids: Optional[List[str]] = None,
    phone_ssids: Optional[List[str]] = None,
    probe_fn=is_rtsp_reachable,
) -> Tuple[str, str]:
    """Select 'office' on company Wi-Fi/LAN or 'laptop' on phone hotspot/remote network."""
    ssid = active_ssid if active_ssid is not None else get_active_wifi_ssid()
    office_list = office_ssids if office_ssids is not None else OFFICE_WIFI_SSIDS
    phone_list = phone_ssids if phone_ssids is not None else PHONE_WIFI_SSIDS

    if ssid:
        ssid_lower = ssid.strip().lower()
        if ssid_lower in office_list and CAM_OFFICE_LOGIN_SRC and CAM_OFFICE_LOGOUT_SRC:
            return "office", f"office_wifi:{ssid}"
        if ssid_lower in phone_list:
            return "laptop", f"phone_wifi:{ssid}"

    office_urls = [url for url in (CAM_OFFICE_LOGIN_SRC, CAM_OFFICE_LOGOUT_SRC) if url]
    if len(office_urls) == 2 and any(probe_fn(url) for url in office_urls):
        return "office", f"office_rtsp_reachable:{ssid or 'wired_or_lan'}"

    if ssid:
        return "laptop", f"non_office_wifi:{ssid}"
    return "laptop", "offline_or_office_rtsp_unreachable"


def resolve_camera_plan(mode: str) -> Dict[str, Optional[Dict[str, str]]]:
    """Resolve Gate 1 (LOGIN) and Gate 2 (LOGOUT) camera configs for auto, office, or laptop mode."""
    requested = (mode or DEFAULT_CAMERA_MODE).strip().lower()
    if requested not in {"auto", "office", "laptop"}:
        raise ValueError(f"Unsupported camera mode '{mode}'. Use 'auto', 'office', or 'laptop'.")

    reason = f"manual:{requested}"
    resolved_mode = requested
    if requested == "auto":
        resolved_mode, reason = detect_network_camera_mode()

    if resolved_mode == "office":
        if not CAM_OFFICE_LOGIN_SRC:
            raise RuntimeError("CAM_OFFICE_LOGIN_SRC / CAM1_RTSP_URL is missing in .env for office mode.")
        if not CAM_OFFICE_LOGOUT_SRC:
            raise RuntimeError("CAM_OFFICE_LOGOUT_SRC / CAM2_RTSP_URL is missing in .env for office mode.")
        return {
            "requested_mode": requested,
            "mode": "office",
            "reason": reason,
            "login": {
                "source": CAM_OFFICE_LOGIN_SRC,
                "camera_id": "OFFICE_RTSP_LOGIN",
                "camera_type": "LOGIN",
                "window_name": "Gate 1 - OFFICE LOGIN",
            },
            "logout": {
                "source": CAM_OFFICE_LOGOUT_SRC,
                "camera_id": "OFFICE_RTSP",
                "camera_type": "LOGOUT",
                "window_name": "Gate 2 - OFFICE LOGOUT",
            },
        }

    if not CAM_SYSTEM_LOGIN_SRC:
        raise RuntimeError("CAM_SYSTEM_LOGIN_SRC / CAM_LOGIN_SRC is missing in .env for laptop mode.")

    logout_cfg = None
    if CAM_LAPTOP_LOGOUT_SRC:
        logout_cfg = {
            "source": CAM_LAPTOP_LOGOUT_SRC,
            "camera_id": "OFFICE_RTSP",
            "camera_type": "LOGOUT",
            "window_name": "Gate 2 - LOGOUT",
        }

    return {
        "requested_mode": requested,
        "mode": "laptop",
        "reason": reason,
        "login": {
            "source": CAM_SYSTEM_LOGIN_SRC,
            "camera_id": "SYSTEM_CAM",
            "camera_type": "LOGIN",
            "window_name": "Gate 1 - LAPTOP LOGIN",
        },
        "logout": logout_cfg,
    }


class NetworkModeMonitor:
    """Polls Wi-Fi / LAN reachability in the background for automatic live camera switching."""

    def __init__(self, initial_mode: str, initial_reason: str):
        self._lock = threading.Lock()
        self._target_mode = initial_mode
        self._reason = initial_reason
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stopped and running:
            deadline = time.time() + AUTO_SWITCH_CHECK_SECONDS
            while time.time() < deadline and not self._stopped and running:
                time.sleep(0.5)
            if self._stopped or not running:
                break
            mode, reason = detect_network_camera_mode()
            with self._lock:
                self._target_mode = mode
                self._reason = reason

    def get_target(self) -> Tuple[str, str]:
        with self._lock:
            return self._target_mode, self._reason

    def stop(self):
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class FaceTrackerState:
    """Movement tracker whose cooldown is updated only after a usable crop is queued."""
    def __init__(self):
        self.last_centroid = None
        self.last_box_size = None
        self.last_successful_capture_time = 0.0
        self.is_stationary = False
        self.absence_started_at = None
        self.unclear_started_at = None
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            self.last_centroid = None
            self.last_box_size = None
            self.last_successful_capture_time = 0.0
            self.is_stationary = False
            self.absence_started_at = None
            self.unclear_started_at = None

    def should_dispatch_unclear(self, current_time: float, wait_seconds: float) -> bool:
        with self.lock:
            if self.unclear_started_at is None:
                self.unclear_started_at = current_time
                return False
            if current_time - self.unclear_started_at >= wait_seconds:
                self.unclear_started_at = None
                return True
            return False

    def clear_unclear_timer(self):
        with self.lock:
            self.unclear_started_at = None

    def evaluate_movement(self, box, current_time):
        x1, y1, x2, y2 = [float(v) for v in box]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        size = (x2 - x1, y2 - y1)
        with self.lock:
            self.absence_started_at = None
            if self.last_centroid is None:
                self.last_centroid, self.last_box_size = (cx, cy), size
                self.is_stationary = False
                return True, "initial_detection"

            dist = float(np.hypot(cx - self.last_centroid[0], cy - self.last_centroid[1]))
            size_diff = abs(size[0] - self.last_box_size[0]) + abs(size[1] - self.last_box_size[1])
            moved = dist >= MOVEMENT_THRESHOLD_PX or size_diff >= MOVEMENT_THRESHOLD_PX * 1.5
            since_capture = current_time - self.last_successful_capture_time

            if moved:
                self.is_stationary = False
                self.last_centroid, self.last_box_size = (cx, cy), size
                if since_capture >= MOTION_DEBOUNCE_SECONDS:
                    return True, "motion_recapture"
                return False, "motion_debounce"

            if self.last_successful_capture_time <= 0.0:
                self.is_stationary = False
                return True, "awaiting_first_capture"

            self.is_stationary = True
            return False, "stationary_suppression"

    def mark_no_face(self, current_time):
        with self.lock:
            if self.absence_started_at is None:
                self.absence_started_at = current_time
                return

            if current_time - self.absence_started_at >= FACE_LOST_RESET_SECONDS:
                self.last_centroid = None
                self.last_box_size = None
                self.last_successful_capture_time = 0.0
                self.is_stationary = False
                self.absence_started_at = current_time
                self.unclear_started_at = None

    def mark_capture_queued(self, current_time, box=None):
        with self.lock:
            self.last_successful_capture_time = current_time
            self.unclear_started_at = None
            if box is not None:
                x1, y1, x2, y2 = [float(v) for v in box]
                self.last_centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                self.last_box_size = (x2 - x1, y2 - y1)


gate_trackers = {"LOGIN": FaceTrackerState(), "LOGOUT": FaceTrackerState()}


class ThreadedCamera:
    """Non-blocking background video reader that avoids freezing startup on offline streams."""

    def __init__(self, src, is_rtsp=False):
        self.src = src
        self.is_rtsp = is_rtsp
        self.cap = None
        self.frame = None
        self.ret = False
        self.stopped = False
        self.status_text = "Connecting..."
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def _set_status(self, text: str):
        with self.lock:
            self.status_text = text

    def _open_capture(self):
        source = int(self.src) if (not self.is_rtsp and str(self.src).isdigit()) else self.src
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG) if self.is_rtsp else cv2.VideoCapture(source)
        if not self.is_rtsp:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap

    def update(self):
        try:
            while not self.stopped:
                if self.cap is None or not self.cap.isOpened():
                    self._set_status("Connecting to camera stream...")
                    self._release_capture()
                    if self.is_rtsp and not is_rtsp_reachable(self.src, timeout=1.5):
                        self._set_status("RTSP camera unreachable - retrying...")
                        for _ in range(15):
                            if self.stopped:
                                break
                            time.sleep(0.1)
                        continue
                    if not self.stopped:
                        self._open_capture()
                    if self.cap is None or not self.cap.isOpened():
                        self._set_status("Camera unreachable - retrying...")
                        for _ in range(15):
                            if self.stopped:
                                break
                            time.sleep(0.1)
                    continue

                grabbed, frame = self.cap.read()
                if not grabbed or frame is None:
                    with self.lock:
                        self.ret, self.frame = False, None
                        self.status_text = "No frames received - reconnecting..."
                    self._release_capture()
                    for _ in range(10):
                        if self.stopped:
                            break
                        time.sleep(0.1)
                    continue

                with self.lock:
                    self.ret, self.frame = True, frame
                    self.status_text = "Live"
        finally:
            self._release_capture()

    def _release_capture(self):
        cap = self.cap
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                print(f"[CAMERA] release error: {exc}")

    def read(self):
        with self.lock:
            if not self.ret or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def get_status(self) -> str:
        with self.lock:
            return self.status_text

    def stop(self):
        # Set stopped and wait for the reader thread to exit so C++ VideoCapture.release()
        # only runs inside update()'s finally block (prevents OpenCV double-free segfault).
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=6.0)


def calculate_sharpness(image_bgr):
    if image_bgr is None or image_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_face_crop_with_quality(
    clean_frame, box, target_size=(240, 240)
) -> Tuple[Optional[np.ndarray], float, bool]:
    """Return (resized_crop, sharpness, is_clear); rejects invalid/blank crops."""
    if clean_frame is None or clean_frame.size == 0:
        return None, 0.0, False
    h_img, w_img = clean_frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w < 50 or h < 50:
        return None, 0.0, False

    pad_w, pad_h = int(w * 0.35), int(h * 0.35)
    nx1, ny1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
    nx2, ny2 = min(w_img, x2 + pad_w), min(h_img, y2 + pad_h)
    crop = clean_frame[ny1:ny2, nx1:nx2]
    if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 30:
        return None, 0.0, False

    sharpness = calculate_sharpness(crop)
    if sharpness <= 0.0:
        return None, 0.0, False
    resized = cv2.resize(crop, target_size, interpolation=cv2.INTER_LANCZOS4)
    return resized, sharpness, sharpness >= MIN_SHARPNESS


def extract_canonical_face_crop(clean_frame, box, target_size=(240, 240)):
    crop, sharpness, is_clear = extract_face_crop_with_quality(clean_frame, box, target_size)
    if not is_clear:
        return None, sharpness
    return crop, sharpness


def send_frame_to_backend(
    cropped_face, camera_id: str, camera_type: str, sharpness: float, is_clear: bool = True
):
    """Send one validated crop; log HTTP and application-level status separately."""
    ok, encoded_img = cv2.imencode(".jpg", cropped_face, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        print(f"[{camera_id}] JPEG encoding failed")
        return False

    files = {"file": ("face.jpg", encoded_img.tobytes(), "image/jpeg")}
    data = {
        "camera_id": camera_id.upper(),
        "camera_type": camera_type.upper(),
        "is_clear": "true" if is_clear else "false",
    }
    started = time.time()
    try:
        response = requests.post(BACKEND_URL, files=files, data=data, timeout=REQUEST_TIMEOUT_SECONDS)
        elapsed_ms = (time.time() - started) * 1000
        try:
            result = response.json()
        except ValueError:
            result = {}
        status = result.get("status", "unknown")
        print(f"[{camera_id} -> {camera_type} {elapsed_ms:.0f}ms | Sharpness: {sharpness:.1f}] HTTP {response.status_code} | Status: {status} | User: {result.get('user_id')} | Score: {result.get('similarity_score')}")
        if not response.ok:
            return False
        # A 200 response may represent a suppression/rejection, not a persisted attendance event.
        non_success = {"uncertain_evaluating", "already_logged_in_suppressed", "no_active_login_found", "cooldown_throttled", "illegal_gate_operation", "unknown_suppressed", "rejected", "error"}
        return status not in non_success
    except requests.RequestException as exc:
        print(f"[{camera_id}] Backend request failed: {exc}")
        return False


def build_status_placeholder(
    window_name: str, masked_source: str, status_text: str, mode_info: str, color: Tuple[int, int, int]
) -> np.ndarray:
    """Render an informative status window while waiting for a camera stream."""
    canvas = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (12, 12), (628, 348), color, 2)
    cv2.putText(canvas, window_name, (28, 60), cv2.FONT_HERSHEY_DUPLEX, 0.85, color, 2)
    cv2.putText(canvas, f"Source: {masked_source[:52]}", (28, 125), cv2.FONT_HERSHEY_DUPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(canvas, f"Status: {status_text}", (28, 175), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 215, 255), 1)
    cv2.putText(canvas, f"Network Mode: {mode_info}", (28, 225), cv2.FONT_HERSHEY_DUPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(canvas, "Press 'q' to quit or switch Wi-Fi for auto-mode.", (28, 305), cv2.FONT_HERSHEY_DUPLEX, 0.48, (140, 160, 180), 1)
    return canvas


_LAST_REJECT_LOG_AT: Dict[str, float] = {}
_LAST_PREVIEW_PUSH_AT: Dict[str, float] = {}
_PREVIEW_PUSH_IN_FLIGHT: Dict[str, bool] = {}
_PREVIEW_PUSH_LOCK = threading.Lock()


def _push_live_preview_worker(
    frame_bgr: np.ndarray, camera_id: str, camera_type: str, mode_info: str
):
    try:
        resized = cv2.resize(frame_bgr, (480, 270))
        ok, encoded = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 65]
        )
        if not ok:
            return
        files = {"file": ("preview.jpg", encoded.tobytes(), "image/jpeg")}
        data = {
            "camera_id": camera_id.upper(),
            "camera_type": camera_type.upper(),
            "mode_info": mode_info,
        }
        requests.post(STREAM_FRAME_URL, files=files, data=data, timeout=1.0)
    except requests.RequestException:
        pass
    finally:
        with _PREVIEW_PUSH_LOCK:
            _PREVIEW_PUSH_IN_FLIGHT[camera_id] = False


def maybe_push_live_preview(
    frame_bgr: np.ndarray, camera_id: str, camera_type: str, mode_info: str
):
    if not STREAM_FRAME_URL or frame_bgr is None or frame_bgr.size == 0:
        return
    now_ts = time.time()
    with _PREVIEW_PUSH_LOCK:
        if _PREVIEW_PUSH_IN_FLIGHT.get(camera_id):
            return
        if now_ts - _LAST_PREVIEW_PUSH_AT.get(camera_id, 0.0) < STREAM_PREVIEW_INTERVAL_SECONDS:
            return
        _LAST_PREVIEW_PUSH_AT[camera_id] = now_ts
        _PREVIEW_PUSH_IN_FLIGHT[camera_id] = True
    threading.Thread(
        target=_push_live_preview_worker,
        args=(frame_bgr.copy(), camera_id, camera_type, mode_info),
        daemon=True,
    ).start()


def process_camera(
    camera, camera_key, camera_id, camera_type, window_name, color, masked_source="", mode_info=""
):
    ret, frame = camera.read()
    if not ret or frame is None:
        gate_trackers[camera_key].mark_no_face(time.time())
        placeholder = build_status_placeholder(
            window_name, masked_source or camera_id, camera.get_status(), mode_info, color
        )
        cv2.imshow(window_name, placeholder)
        return

    display_frame = frame.copy()
    try:
        boxes, _ = mtcnn.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    except Exception as exc:
        print(f"[{camera_id}] Face detection failed: {exc}")
        boxes = None

    if boxes is not None and len(boxes) > 0:
        # Current design intentionally processes the largest/first detector result only.
        primary_box = max(boxes, key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]))
        tracker = gate_trackers[camera_key]
        should_capture, reason = tracker.evaluate_movement(primary_box, time.time())
        if should_capture:
            crop, sharpness, is_clear = extract_face_crop_with_quality(frame, primary_box)
            if crop is None:
                now_log = time.time()
                if now_log - _LAST_REJECT_LOG_AT.get(camera_id, 0.0) >= 3.0:
                    _LAST_REJECT_LOG_AT[camera_id] = now_log
                    print(f"[{camera_id}] Crop rejected (too small/unreadable, sharpness={sharpness:.1f}); retry remains eligible")
            elif is_clear:
                # Only update the cooldown after a usable crop has been accepted for dispatch.
                tracker.mark_capture_queued(time.time(), primary_box)
                threading.Thread(
                    target=send_frame_to_backend,
                    args=(crop, camera_id, camera_type, sharpness, True),
                    daemon=True,
                ).start()
            elif tracker.should_dispatch_unclear(time.time(), UNCLEAR_FALLBACK_SECONDS):
                tracker.mark_capture_queued(time.time(), primary_box)
                print(
                    f"[{camera_id}] Unclear crop fallback (sharpness={sharpness:.1f}); routing as UNKNOWN"
                )
                threading.Thread(
                    target=send_frame_to_backend,
                    args=(crop, camera_id, camera_type, sharpness, False),
                    daemon=True,
                ).start()
            else:
                print(f"[{camera_id}] Blurry crop (sharpness={sharpness:.1f}); waiting for clearer frame")

        x1, y1, x2, y2 = [int(v) for v in primary_box]
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
        label = f"{camera_type} ({'STATIONARY' if tracker.is_stationary else 'MOVING'}) - {reason}"
        cv2.putText(display_frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_DUPLEX, 0.45, color, 1)
    else:
        gate_trackers[camera_key].mark_no_face(time.time())

    maybe_push_live_preview(display_frame, camera_id, camera_type, mode_info)
    cv2.imshow(window_name, cv2.resize(display_frame, (640, 360)))


def parse_args():
    parser = argparse.ArgumentParser(description="AIFace Edge Camera Gateway")
    parser.add_argument(
        "--mode",
        choices=["auto", "office", "laptop"],
        default=DEFAULT_CAMERA_MODE,
        help="auto = Wi-Fi/LAN auto switch; office = dual RTSP; laptop = system webcam",
    )
    return parser.parse_args()


def _open_cameras_for_plan(plan: Dict[str, Optional[Dict[str, str]]]):
    login_cfg = plan["login"]
    logout_cfg = plan["logout"]
    login_masked = mask_camera_source(login_cfg["source"])
    logout_masked = mask_camera_source(logout_cfg["source"]) if logout_cfg else ""

    login = ThreadedCamera(login_cfg["source"], is_rtsp=is_rtsp_source(login_cfg["source"]))
    logout = (
        ThreadedCamera(logout_cfg["source"], is_rtsp=is_rtsp_source(logout_cfg["source"]))
        if logout_cfg
        else None
    )
    print(f"[*] Edge Streaming Gateway initialized (mode={plan['mode']} | reason={plan['reason']}).")
    print(f"    - Login  ({login_cfg['camera_id']}) -> {login_masked}")
    if logout_cfg:
        print(f"    - Logout ({logout_cfg['camera_id']}) -> {logout_masked}")
    else:
        print("    - Logout -> disabled in laptop mode (set CAM_LAPTOP_LOGOUT_SRC if needed)")
    return login, logout, login_cfg, logout_cfg, login_masked, logout_masked


def run_hybrid_streams(mode: Optional[str] = None):
    global running
    requested_mode = (mode or DEFAULT_CAMERA_MODE).strip().lower()
    plan = resolve_camera_plan(requested_mode)
    login, logout, login_cfg, logout_cfg, login_masked, logout_masked = _open_cameras_for_plan(plan)

    monitor = (
        NetworkModeMonitor(plan["mode"], plan["reason"])
        if requested_mode == "auto"
        else None
    )

    try:
        while running:
            if monitor is not None:
                target_mode, reason = monitor.get_target()
                if target_mode != plan["mode"]:
                    print(f"\n[AUTO SWITCH] Network changed ({reason}): {plan['mode']} -> {target_mode}")
                    login.stop()
                    if logout is not None:
                        logout.stop()
                    cv2.destroyAllWindows()
                    gate_trackers["LOGIN"].reset()
                    gate_trackers["LOGOUT"].reset()

                    plan = resolve_camera_plan(target_mode)
                    plan["reason"] = reason
                    login, logout, login_cfg, logout_cfg, login_masked, logout_masked = _open_cameras_for_plan(plan)

            mode_info = f"{plan['mode']} ({plan['reason']})"
            process_camera(
                login,
                "LOGIN",
                login_cfg["camera_id"],
                login_cfg["camera_type"],
                login_cfg["window_name"],
                (0, 255, 0),
                masked_source=login_masked,
                mode_info=mode_info,
            )
            if logout is not None and logout_cfg is not None:
                process_camera(
                    logout,
                    "LOGOUT",
                    logout_cfg["camera_id"],
                    logout_cfg["camera_type"],
                    logout_cfg["window_name"],
                    (0, 0, 255),
                    masked_source=logout_masked,
                    mode_info=mode_info,
                )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        running = False
        if monitor is not None:
            monitor.stop()
        login.stop()
        if logout is not None:
            logout.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    cli_args = parse_args()
    run_hybrid_streams(cli_args.mode)
