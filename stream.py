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
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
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
MIN_SHARPNESS = float(os.getenv("MIN_SHARPNESS_LAPLACIAN", "42.0"))
MOVEMENT_THRESHOLD_PX = int(os.getenv("STATIONARY_MOVEMENT_PIXELS", "25"))
MOTION_DEBOUNCE_SECONDS = float(os.getenv("MOTION_DEBOUNCE_SECONDS", "1.2"))
FACE_LOST_RESET_SECONDS = float(os.getenv("FACE_LOST_RESET_SECONDS", "1.5"))
UNCLEAR_FALLBACK_SECONDS = max(0.5, float(os.getenv("UNCLEAR_FALLBACK_SECONDS", "1.5")))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("BACKEND_REQUEST_TIMEOUT_SECONDS", "3.5"))
LIVENESS_RETRY_COOLDOWN_SECONDS = max(
    0.5, float(os.getenv("LIVENESS_RETRY_COOLDOWN_SECONDS", "2.0"))
)
SPOOF_RETRY_COOLDOWN_SECONDS = max(
    1.0, float(os.getenv("SPOOF_RETRY_COOLDOWN_SECONDS", "5.0"))
)
LIVENESS_SEQUENCE_FRAMES = max(2, min(10, int(os.getenv("LIVENESS_SEQUENCE_FRAMES", "5"))))
LIVENESS_SAMPLE_INTERVAL_SECONDS = max(
    0.04, float(os.getenv("LIVENESS_SAMPLE_INTERVAL_SECONDS", "0.08"))
)
LIVENESS_SEQUENCE_TIMEOUT_SECONDS = max(
    1.5, float(os.getenv("LIVENESS_SEQUENCE_TIMEOUT_SECONDS", "4.0"))
)
LIVENESS_CROP_SCALE = max(1.5, float(os.getenv("LIVENESS_CROP_SCALE", "2.7")))
MAX_PENDING_BACKEND_REQUESTS = max(
    1, int(os.getenv("MAX_PENDING_BACKEND_REQUESTS", "4"))
)
TRACK_IOU_THRESHOLD = max(0.05, float(os.getenv("TRACK_IOU_THRESHOLD", "0.25")))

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


def resolve_local_device_source(src: str):
    """Resolve digit index, /dev/videoN, or /dev/v4l/by-id/* symlink into OpenCV V4L2 target."""
    raw = str(src).strip()
    if not raw or is_rtsp_source(raw):
        return raw
    if raw.isdigit():
        return int(raw)
    resolved = os.path.realpath(raw) if raw.startswith("/dev/") else raw
    base = os.path.basename(resolved)
    if base.startswith("video") and base[5:].isdigit():
        return int(base[5:])
    return resolved


def discover_local_camera_pair() -> Tuple[str, Optional[str]]:
    """Locate stable HP Built-in (login) and Logitech/USB webcam (logout) /dev/v4l/by-id paths."""
    by_id_dir = Path("/dev/v4l/by-id")
    hp_src: Optional[str] = None
    usb_logout_src: Optional[str] = None
    fallback_cams: List[str] = []

    if by_id_dir.is_dir():
        for entry in sorted(by_id_dir.iterdir()):
            if not entry.name.endswith("-video-index0"):
                continue
            full_path = str(entry)
            lower_name = entry.name.lower()
            if "hp_truevision" in lower_name or "integrated" in lower_name or "hp_" in lower_name:
                if hp_src is None:
                    hp_src = full_path
            elif "logitech" in lower_name or "c270" in lower_name or "046d_" in lower_name:
                if usb_logout_src is None:
                    usb_logout_src = full_path
            else:
                fallback_cams.append(full_path)

    if hp_src is None and fallback_cams:
        hp_src = fallback_cams.pop(0)
    if usb_logout_src is None and fallback_cams:
        usb_logout_src = fallback_cams.pop(0)

    login_src = hp_src or CAM_SYSTEM_LOGIN_SRC or "0"
    logout_src = usb_logout_src or (CAM_LAPTOP_LOGOUT_SRC or None)
    return login_src, logout_src


def resolve_camera_plan(
    mode: str, profile: str = "default"
) -> Dict[str, Optional[Dict[str, str]]]:
    """Resolve Gate 1 (LOGIN) and Gate 2 (LOGOUT) camera configs for auto/office/laptop or explicit profiles."""
    clean_profile = (profile or "default").strip().lower()
    if clean_profile == "local_dual":
        login_src, logout_src = discover_local_camera_pair()
        logout_cfg = (
            {
                "source": logout_src,
                "camera_id": "LAPTOP_LOGOUT_CAM",
                "camera_type": "LOGOUT",
                "window_name": "Gate 2 - USB LOGOUT",
            }
            if logout_src
            else None
        )
        return {
            "requested_mode": "laptop",
            "mode": "laptop",
            "profile": "local_dual",
            "reason": "profile:local_dual",
            "login": {
                "source": login_src,
                "camera_id": "SYSTEM_CAM",
                "camera_type": "LOGIN",
                "window_name": "Gate 1 - HP LAPTOP LOGIN",
            },
            "logout": logout_cfg,
        }

    requested = "office" if clean_profile == "office" else (mode or DEFAULT_CAMERA_MODE).strip().lower()
    if requested not in {"auto", "office", "laptop"}:
        raise ValueError(f"Unsupported camera mode '{mode}'. Use 'auto', 'office', or 'laptop'.")

    reason = f"profile:{clean_profile}" if clean_profile == "office" else f"manual:{requested}"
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
            "profile": "office",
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
            "camera_id": "LAPTOP_LOGOUT_CAM",
            "camera_type": "LOGOUT",
            "window_name": "Gate 2 - USB LOGOUT",
        }

    return {
        "requested_mode": requested,
        "mode": "laptop",
        "profile": "laptop",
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
    """Movement tracker that supports retry backoff after UNCERTAIN/errors and suppresses stationary duplicates only after handled outcomes."""
    def __init__(self):
        self.last_centroid = None
        self.last_box_size = None
        self.last_successful_capture_time = 0.0
        self.retry_after_at = 0.0
        self.is_stationary = False
        self.absence_started_at = None
        self.unclear_started_at = None
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            self.last_centroid = None
            self.last_box_size = None
            self.last_successful_capture_time = 0.0
            self.retry_after_at = 0.0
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
            if self.retry_after_at > 0.0:
                if current_time < self.retry_after_at:
                    self.is_stationary = False
                    return False, "retry_backoff"
                self.retry_after_at = 0.0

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
                self.retry_after_at = 0.0
                self.is_stationary = False
                self.absence_started_at = current_time
                self.unclear_started_at = None

    def mark_capture_queued(self, current_time, box=None):
        with self.lock:
            self.last_successful_capture_time = current_time
            self.retry_after_at = 0.0
            self.unclear_started_at = None
            if box is not None:
                x1, y1, x2, y2 = [float(v) for v in box]
                self.last_centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                self.last_box_size = (x2 - x1, y2 - y1)

    def mark_retry_backoff(self, current_time, cooldown_seconds: float, box=None):
        """Allow stationary face to re-collect fresh liveness frames after a transient failure."""
        with self.lock:
            self.last_successful_capture_time = 0.0
            self.retry_after_at = current_time + max(0.5, float(cooldown_seconds))
            self.is_stationary = False
            self.unclear_started_at = None
            if box is not None:
                x1, y1, x2, y2 = [float(v) for v in box]
                self.last_centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                self.last_box_size = (x2 - x1, y2 - y1)


class TrackedFaceBuffer:
    """Isolated per-face temporal frame collector (never mixes tracks or reuses LIVE)."""

    def __init__(self, track_id: str, box: List[float], now_ts: float):
        self.track_id = track_id
        self.box = [float(v) for v in box]
        self.tracker = FaceTrackerState()
        self.frames: Deque[Tuple[bytes, bytes, float, float]] = deque(
            maxlen=LIVENESS_SEQUENCE_FRAMES
        )
        self.sequence_started_at: Optional[float] = None
        self.last_sample_at: float = 0.0
        self.last_seen_at: float = now_ts
        self.last_liveness_status: str = "PROCESSING"
        self.last_uncertain_dispatched_at: float = 0.0
        self.in_flight: bool = False
        self.seq_counter: int = 0
        self.last_sequence_id: str = ""
        self.last_frame_seq: Optional[int] = None
        self.last_context_digest: Optional[bytes] = None

    def next_sequence_id(self) -> str:
        self.seq_counter += 1
        self.last_sequence_id = f"{self.track_id}_seq_{self.seq_counter:04d}"
        return self.last_sequence_id

    def is_sequence_expired(self, now_ts: float) -> bool:
        return bool(
            self.sequence_started_at is not None
            and (now_ts - self.sequence_started_at) > LIVENESS_SEQUENCE_TIMEOUT_SECONDS
        )

    def reset_sequence(self):
        self.frames.clear()
        self.sequence_started_at = None
        self.last_sample_at = 0.0
        self.last_frame_seq = None
        self.last_context_digest = None

    def append_sample(
        self,
        context_jpg: bytes,
        face_jpg: bytes,
        sharpness: float,
        now_ts: float,
        frame_seq: Optional[int] = None,
    ) -> bool:
        if frame_seq is not None and frame_seq == self.last_frame_seq:
            return False
        if now_ts - self.last_sample_at < LIVENESS_SAMPLE_INTERVAL_SECONDS:
            return False
        digest = hashlib.sha256(context_jpg).digest()
        if digest == self.last_context_digest:
            return False
        if not self.frames:
            self.sequence_started_at = now_ts
        self.frames.append((context_jpg, face_jpg, sharpness, now_ts))
        self.last_sample_at = now_ts
        self.last_frame_seq = frame_seq
        self.last_context_digest = digest
        return True


def _compute_box_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class MultiFaceTracker:
    """Per-gate tracker assigning isolated track IDs and bounded frame buffers."""

    def __init__(self, gate_key: str):
        self.gate_key = gate_key
        self._lock = threading.Lock()
        self._seq = 0
        self.tracks: Dict[str, TrackedFaceBuffer] = {}

    def reset(self):
        with self._lock:
            for tr in self.tracks.values():
                tr.reset_sequence()
            self.tracks.clear()

    def prune_stale(self, now_ts: float):
        with self._lock:
            expired = [
                tid
                for tid, tr in self.tracks.items()
                if now_ts - tr.last_seen_at >= FACE_LOST_RESET_SECONDS
            ]
            for tid in expired:
                self.tracks[tid].reset_sequence()
                del self.tracks[tid]

    def match_detections(
        self, boxes: List[List[float]], now_ts: float
    ) -> List[TrackedFaceBuffer]:
        with self._lock:
            used_ids = set()
            matched: List[TrackedFaceBuffer] = []

            for raw_box in boxes:
                box = [float(v) for v in raw_box]
                bx = (box[0] + box[2]) / 2.0
                by = (box[1] + box[3]) / 2.0
                best_id = None
                best_score = -1.0

                for tid, tr in self.tracks.items():
                    if tid in used_ids:
                        continue
                    iou = _compute_box_iou(box, tr.box)
                    tcx = (tr.box[0] + tr.box[2]) / 2.0
                    tcy = (tr.box[1] + tr.box[3]) / 2.0
                    dist = float(np.hypot(bx - tcx, by - tcy))
                    box_diag = max(
                        40.0,
                        float(np.hypot(tr.box[2] - tr.box[0], tr.box[3] - tr.box[1])),
                    )
                    if iou >= TRACK_IOU_THRESHOLD or dist <= box_diag * 0.75:
                        score = iou + max(0.0, 1.0 - dist / (box_diag * 1.5))
                        if score > best_score:
                            best_score = score
                            best_id = tid

                if best_id is not None:
                    tr = self.tracks[best_id]
                    tr.box = box
                    tr.last_seen_at = now_ts
                    used_ids.add(best_id)
                    matched.append(tr)
                else:
                    self._seq += 1
                    new_id = f"{self.gate_key.lower()}_face_{self._seq:03d}"
                    tr = TrackedFaceBuffer(new_id, box, now_ts)
                    self.tracks[new_id] = tr
                    used_ids.add(new_id)
                    matched.append(tr)

            stale = [
                tid
                for tid, tr in self.tracks.items()
                if tid not in used_ids and now_ts - tr.last_seen_at >= FACE_LOST_RESET_SECONDS
            ]
            for tid in stale:
                self.tracks[tid].reset_sequence()
                del self.tracks[tid]

            return matched

    def snapshot_states(self) -> List[Dict[str, object]]:
        with self._lock:
            return [
                {
                    "track_id": tr.track_id,
                    "liveness_status": tr.last_liveness_status,
                    "frames_collected": len(tr.frames),
                    "min_frames": LIVENESS_SEQUENCE_FRAMES,
                }
                for tr in list(self.tracks.values())[:6]
            ]


gate_trackers = {"LOGIN": FaceTrackerState(), "LOGOUT": FaceTrackerState()}
gate_multi_trackers = {
    "LOGIN": MultiFaceTracker("LOGIN"),
    "LOGOUT": MultiFaceTracker("LOGOUT"),
}
_SUBMISSION_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_SUBMISSION_SEM = threading.BoundedSemaphore(MAX_PENDING_BACKEND_REQUESTS)


class ThreadedCamera:
    """Non-blocking background video reader that avoids freezing startup on offline streams."""

    def __init__(self, src, is_rtsp=False):
        self.src = src
        self.is_rtsp = is_rtsp
        self.cap = None
        self.frame = None
        self.ret = False
        self.frame_seq = 0
        self.stopped = False
        self.status_text = "Connecting..."
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def _set_status(self, text: str):
        with self.lock:
            self.status_text = text

    def _open_capture(self):
        source = self.src if self.is_rtsp else resolve_local_device_source(self.src)
        if self.is_rtsp:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            if sys.platform.startswith("linux"):
                cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(source)
            else:
                cap = cv2.VideoCapture(source)
            if cap.isOpened():
                # Request MJPG before HD resolution so local USB/built-in cameras avoid slow/artifacted YUYV fallback.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._opened_at = time.monotonic()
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

                if (
                    not self.is_rtsp
                    and (time.monotonic() - getattr(self, "_opened_at", 0.0)) < 1.5
                    and float(np.mean(frame)) < 10.0
                ):
                    # Discard blank/under-exposed frames while USB MJPG sensor exposure settles after open.
                    continue

                with self.lock:
                    self.ret, self.frame = True, frame
                    self.frame_seq += 1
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

    def read_with_seq(self) -> Tuple[bool, Optional[np.ndarray], int]:
        """Return (ret, frame_copy, hardware_frame_seq) so callers never sample the same captured frame twice."""
        with self.lock:
            if not self.ret or self.frame is None:
                return False, None, self.frame_seq
            return True, self.frame.copy(), self.frame_seq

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


def extract_context_face_crop(
    clean_frame, box, scale: float = LIVENESS_CROP_SCALE, target_size=(216, 216)
) -> Optional[np.ndarray]:
    """Extract center-expanded 2.7x BGR context patch matching MiniFASNetV2 ONNX scale."""
    if clean_frame is None or clean_frame.size == 0:
        return None
    src_h, src_w = clean_frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    box_w, box_h = x2 - x1, y2 - y1
    if box_w < 30.0 or box_h < 30.0:
        return None

    clamped_scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, float(scale))
    new_w, new_h = box_w * clamped_scale, box_h * clamped_scale
    cx, cy = x1 + box_w / 2.0, y1 + box_h / 2.0

    nx1 = max(0, int(cx - new_w / 2.0))
    ny1 = max(0, int(cy - new_h / 2.0))
    nx2 = min(src_w - 1, int(cx + new_w / 2.0))
    ny2 = min(src_h - 1, int(cy + new_h / 2.0))
    crop = clean_frame[ny1 : ny2 + 1, nx1 : nx2 + 1]
    if crop is None or crop.size == 0:
        return None
    return cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)


def send_frame_to_backend(
    cropped_face, camera_id: str, camera_type: str, sharpness: float, is_clear: bool = True
):
    """Compatibility single-crop helper preserved cleanly."""
    ok, encoded_img = cv2.imencode(".jpg", cropped_face, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        return False
    return send_sequence_to_backend(
        sequence_samples=[(encoded_img.tobytes(), encoded_img.tobytes(), sharpness, time.time())],
        camera_id=camera_id,
        camera_type=camera_type,
        track_id="face_001",
        is_clear=is_clear,
        context_cropped=False,
    )


def send_sequence_to_backend(
    sequence_samples: List[Tuple[bytes, bytes, float, float]],
    camera_id: str,
    camera_type: str,
    track_id: str,
    is_clear: bool = True,
    context_cropped: bool = True,
    track_ref: Optional[TrackedFaceBuffer] = None,
    sequence_id: str = "",
):
    """Send tracked multi-frame context sequence + sharpest primary crop under bounded concurrency."""
    if not sequence_samples:
        return False
    best_sample = max(sequence_samples, key=lambda item: item[2])
    primary_face_jpg = best_sample[1]
    best_sharpness = best_sample[2]
    seq_started = sequence_samples[0][3]
    seq_timestamps = [round(float(item[3]), 4) for item in sequence_samples]

    multipart_files = [("file", ("face.jpg", primary_face_jpg, "image/jpeg"))]
    for idx, (ctx_jpg, _face_jpg, _sharp, _ts) in enumerate(sequence_samples):
        multipart_files.append(("frames", (f"seq_{idx}.jpg", ctx_jpg, "image/jpeg")))

    data = {
        "camera_id": camera_id.upper(),
        "camera_type": camera_type.upper(),
        "track_id": track_id,
        "sequence_id": sequence_id,
        "is_clear": "true" if is_clear else "false",
        "context_cropped": "true" if context_cropped else "false",
        "sequence_started_at": f"{seq_started:.3f}",
        "frame_timestamps": json.dumps(seq_timestamps),
    }
    started = time.time()
    try:
        response = requests.post(
            BACKEND_URL,
            files=multipart_files,
            data=data,
            timeout=max(REQUEST_TIMEOUT_SECONDS, 5.0),
        )
        elapsed_ms = (time.time() - started) * 1000
        try:
            result = response.json()
        except ValueError:
            result = {}
        status = result.get("status", "unknown")
        live_status = result.get("liveness_status", "UNKNOWN")
        if track_ref is not None:
            track_ref.last_liveness_status = str(live_status)
        reason_suffix = f" | Reason: {result.get('reason')}" if live_status != "LIVE" and result.get("reason") else ""
        print(
            f"[{camera_id}->{camera_type} | {track_id} | {sequence_id or '-'} | {len(sequence_samples)}f {elapsed_ms:.0f}ms | Sharp: {best_sharpness:.1f}] "
            f"HTTP {response.status_code} | Liveness: {live_status} ({result.get('real_score', '-')}) | Status: {status} | User: {result.get('user_id')} | Score: {result.get('similarity_score')}{reason_suffix}"
        )
        if track_ref is not None:
            now_done = time.time()
            retryable_statuses = {
                "liveness_uncertain",
                "alignment_failed",
                "liveness_model_error",
                "error",
                "unknown",
            }
            if not response.ok or status in retryable_statuses:
                track_ref.tracker.mark_retry_backoff(
                    now_done, LIVENESS_RETRY_COOLDOWN_SECONDS, track_ref.box
                )
            elif status == "spoof_detected":
                track_ref.tracker.mark_retry_backoff(
                    now_done, SPOOF_RETRY_COOLDOWN_SECONDS, track_ref.box
                )
            else:
                track_ref.tracker.mark_capture_queued(now_done, track_ref.box)
        if not response.ok:
            return False
        non_success = {
            "spoof_detected",
            "liveness_uncertain",
            "liveness_model_error",
            "alignment_failed",
            "uncertain_evaluating",
            "already_logged_in_suppressed",
            "no_active_login_found",
            "cooldown_throttled",
            "illegal_gate_operation",
            "unknown_suppressed",
            "rejected",
            "error",
        }
        return status not in non_success
    except requests.RequestException as exc:
        print(f"[{camera_id} | {track_id}] Backend request failed: {exc}")
        if track_ref is not None:
            track_ref.last_liveness_status = "PROCESSING"
            track_ref.tracker.mark_retry_backoff(
                time.time(), LIVENESS_RETRY_COOLDOWN_SECONDS, track_ref.box
            )
        return False


def _submit_sequence_bounded(
    sequence_samples: List[Tuple[bytes, bytes, float, float]],
    camera_id: str,
    camera_type: str,
    track_id: str,
    is_clear: bool,
    track_ref: TrackedFaceBuffer,
    sequence_id: str = "",
) -> bool:
    if track_ref.in_flight:
        return False
    if not _SUBMISSION_SEM.acquire(blocking=False):
        print(f"[{camera_id} | {track_id}] Submission queue full; retaining buffer.")
        return False

    track_ref.in_flight = True

    def _worker():
        try:
            send_sequence_to_backend(
                sequence_samples=sequence_samples,
                camera_id=camera_id,
                camera_type=camera_type,
                track_id=track_id,
                is_clear=is_clear,
                context_cropped=True,
                track_ref=track_ref,
                sequence_id=sequence_id,
            )
        finally:
            track_ref.in_flight = False
            _SUBMISSION_SEM.release()

    _SUBMISSION_EXECUTOR.submit(_worker)
    return True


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
    frame_bgr: np.ndarray,
    camera_id: str,
    camera_type: str,
    mode_info: str,
    track_states_json: str,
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
            "track_states": track_states_json,
        }
        requests.post(STREAM_FRAME_URL, files=files, data=data, timeout=1.0)
    except requests.RequestException:
        pass
    finally:
        with _PREVIEW_PUSH_LOCK:
            _PREVIEW_PUSH_IN_FLIGHT[camera_id] = False


def maybe_push_live_preview(
    frame_bgr: np.ndarray,
    camera_id: str,
    camera_type: str,
    mode_info: str,
    track_states: Optional[List[Dict[str, object]]] = None,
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
    track_states_json = json.dumps(track_states or [])
    threading.Thread(
        target=_push_live_preview_worker,
        args=(frame_bgr.copy(), camera_id, camera_type, mode_info, track_states_json),
        daemon=True,
    ).start()


def process_camera(
    camera, camera_key, camera_id, camera_type, window_name, color, masked_source="", mode_info=""
):
    now_ts = time.time()
    multi_tracker = gate_multi_trackers[camera_key]
    ret, frame, frame_seq = camera.read_with_seq()
    if not ret or frame is None:
        gate_trackers[camera_key].mark_no_face(now_ts)
        multi_tracker.prune_stale(now_ts)
        placeholder = build_status_placeholder(
            window_name, masked_source or camera_id, camera.get_status(), mode_info, color
        )
        cv2.imshow(window_name, placeholder)
        return

    display_frame = frame.copy()
    try:
        rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fh, fw = rgb_full.shape[:2]
        det_scale = min(1.0, 640.0 / float(max(fw, fh)))
        if det_scale < 0.99:
            det_img = cv2.resize(
                rgb_full,
                (max(1, int(round(fw * det_scale))), max(1, int(round(fh * det_scale)))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            det_img = rgb_full
        raw_boxes, _ = mtcnn.detect(det_img)
        if raw_boxes is not None and len(raw_boxes) > 0 and det_scale < 0.99:
            boxes = raw_boxes / det_scale
        else:
            boxes = raw_boxes
    except Exception as exc:
        print(f"[{camera_id}] Face detection failed: {exc}")
        boxes = None

    if boxes is not None and len(boxes) > 0:
        matched_tracks = multi_tracker.match_detections(list(boxes), now_ts)
        for tr in matched_tracks:
            if tr.is_sequence_expired(now_ts):
                now_log = time.time()
                if now_log - _LAST_REJECT_LOG_AT.get(f"{tr.track_id}_exp", 0.0) >= 3.0:
                    _LAST_REJECT_LOG_AT[f"{tr.track_id}_exp"] = now_log
                    print(f"[{camera_id} | {tr.track_id}] Partial liveness buffer expired locally ({len(tr.frames)}/{LIVENESS_SEQUENCE_FRAMES}); resetting cleanly")
                tr.reset_sequence()

            if tr.in_flight:
                x1, y1, x2, y2 = [int(v) for v in tr.box]
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                label = f"{tr.track_id} [{tr.last_liveness_status} IN_FLIGHT]"
                cv2.putText(display_frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_DUPLEX, 0.42, color, 1)
                continue

            should_collect, reason = tr.tracker.evaluate_movement(tr.box, now_ts)
            if should_collect:
                face_crop, sharpness, is_clear = extract_face_crop_with_quality(frame, tr.box)
                ctx_crop = extract_context_face_crop(frame, tr.box) if face_crop is not None else None
                if face_crop is None or ctx_crop is None:
                    now_log = time.time()
                    if now_log - _LAST_REJECT_LOG_AT.get(tr.track_id, 0.0) >= 3.0:
                        _LAST_REJECT_LOG_AT[tr.track_id] = now_log
                        print(f"[{camera_id} | {tr.track_id}] Crop rejected (too small/unreadable, sharpness={sharpness:.1f}); retry eligible")
                elif is_clear:
                    ok_f, enc_face = cv2.imencode(".jpg", face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    ok_c, enc_ctx = cv2.imencode(".jpg", ctx_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if ok_f and ok_c:
                        tr.append_sample(
                            enc_ctx.tobytes(),
                            enc_face.tobytes(),
                            sharpness,
                            now_ts,
                            frame_seq=frame_seq,
                        )
                        if len(tr.frames) >= LIVENESS_SEQUENCE_FRAMES:
                            seq_snapshot = list(tr.frames)
                            seq_id = tr.next_sequence_id()
                            if _submit_sequence_bounded(
                                seq_snapshot,
                                camera_id,
                                camera_type,
                                tr.track_id,
                                True,
                                tr,
                                sequence_id=seq_id,
                            ):
                                tr.reset_sequence()
                                tr.last_liveness_status = "PROCESSING"
                else:
                    # Wait for sharp frames instead of prematurely wiping partial buffer and triggering 1.5s UNCERTAIN spam.
                    now_log = time.time()
                    if now_log - _LAST_REJECT_LOG_AT.get(f"{tr.track_id}_blur", 0.0) >= 3.0:
                        _LAST_REJECT_LOG_AT[f"{tr.track_id}_blur"] = now_log
                        print(f"[{camera_id} | {tr.track_id}] Soft/blurry frame skipped (sharpness={sharpness:.1f} < {MIN_SHARPNESS:.1f}); keeping {len(tr.frames)}/{LIVENESS_SEQUENCE_FRAMES} collected frames")

            x1, y1, x2, y2 = [int(v) for v in tr.box]
            draw_color = (0, 0, 255) if tr.last_liveness_status == "SPOOF" else color
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), draw_color, 2)
            label = f"{tr.track_id} [{tr.last_liveness_status} {len(tr.frames)}/{LIVENESS_SEQUENCE_FRAMES}] {reason}"
            cv2.putText(display_frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_DUPLEX, 0.42, draw_color, 1)
    else:
        gate_trackers[camera_key].mark_no_face(now_ts)
        multi_tracker.prune_stale(now_ts)

    maybe_push_live_preview(
        display_frame,
        camera_id,
        camera_type,
        mode_info,
        track_states=multi_tracker.snapshot_states(),
    )
    cv2.imshow(window_name, cv2.resize(display_frame, (640, 360)))


def parse_args():
    parser = argparse.ArgumentParser(description="AIFace Edge Camera Gateway")
    parser.add_argument(
        "--mode",
        choices=["auto", "office", "laptop"],
        default=DEFAULT_CAMERA_MODE,
        help="auto = Wi-Fi/LAN auto switch; office = dual RTSP; laptop = system webcam",
    )
    parser.add_argument(
        "--profile",
        choices=["default", "local_dual", "office"],
        default="default",
        help="default = follow --mode/Wi-Fi; local_dual = HP + C270 isolated local profile; office = force Office RTSP",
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


def run_hybrid_streams(mode: Optional[str] = None, profile: str = "default"):
    global running
    clean_profile = (profile or "default").strip().lower()
    requested_mode = (mode or DEFAULT_CAMERA_MODE).strip().lower()
    plan = resolve_camera_plan(requested_mode, profile=clean_profile)
    login, logout, login_cfg, logout_cfg, login_masked, logout_masked = _open_cameras_for_plan(plan)

    monitor = (
        NetworkModeMonitor(plan["mode"], plan["reason"])
        if clean_profile == "default" and requested_mode == "auto"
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
                    gate_multi_trackers["LOGIN"].reset()
                    gate_multi_trackers["LOGOUT"].reset()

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
        _SUBMISSION_EXECUTOR.shutdown(wait=False)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    cli_args = parse_args()
    run_hybrid_streams(cli_args.mode, profile=cli_args.profile)
