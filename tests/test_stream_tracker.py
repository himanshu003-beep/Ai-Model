"""Unit tests for AI Model multi-face tracking isolation and Wi-Fi camera switching."""

import os
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("CAM_OFFICE_LOGIN_SRC", "rtsp://user:pass@192.168.2.179:554/Streaming/Channels/101")
os.environ.setdefault("CAM_OFFICE_LOGOUT_SRC", "rtsp://user:pass@192.168.2.178:554/Streaming/Channels/101")

AI_MODEL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_MODEL_DIR))

import stream  # noqa: E402


class TestEdgeMultiFaceTrackerAndSwitching(unittest.TestCase):
    def test_multi_face_tracks_never_mix_buffers_and_expire_cleanly(self):
        tracker = stream.MultiFaceTracker("LOGIN")
        t0 = time.time()

        # Two simultaneous faces well separated across the frame
        box_a = [40, 40, 140, 140]
        box_b = [350, 50, 450, 150]
        tracks = tracker.match_detections([box_a, box_b], t0)
        self.assertEqual(len(tracks), 2)
        tr_a, tr_b = tracks[0], tracks[1]
        self.assertNotEqual(tr_a.track_id, tr_b.track_id)

        tr_a.append_sample(b"ctx_a1", b"face_a1", 100.0, t0 + 0.1)
        tr_b.append_sample(b"ctx_b1", b"face_b1", 100.0, t0 + 0.1)
        self.assertEqual(len(tr_a.frames), 1)
        self.assertEqual(len(tr_b.frames), 1)
        self.assertEqual(tr_a.frames[0][0], b"ctx_a1")
        self.assertEqual(tr_b.frames[0][0], b"ctx_b1")

        # Next frame slightly shifted keeps same IDs
        tracks2 = tracker.match_detections(
            [[45, 42, 145, 142], [352, 53, 452, 153]], t0 + 0.2
        )
        self.assertEqual(tracks2[0].track_id, tr_a.track_id)
        self.assertEqual(tracks2[1].track_id, tr_b.track_id)

        # Resetting clears sequence buffer (never reuses stale LIVE frames)
        tr_a.reset_sequence()
        self.assertEqual(len(tr_a.frames), 0)
        self.assertIsNone(tr_a.sequence_started_at)

        # Pruning after disappearance clears orphaned buffer completely
        tracker.prune_stale(t0 + stream.FACE_LOST_RESET_SECONDS + 1.0)
        self.assertEqual(len(tracker.tracks), 0)

    def test_wifi_auto_switching_office_vs_laptop_preserved(self):
        mode_office, reason_office = stream.detect_network_camera_mode(
            active_ssid="Techgentsia",
            office_ssids=["techgentsia"],
            phone_ssids=["galaxy a55"],
            probe_fn=lambda _u: False,
        )
        self.assertEqual(mode_office, "office")
        self.assertIn("Techgentsia", reason_office)

        mode_phone, reason_phone = stream.detect_network_camera_mode(
            active_ssid="Galaxy A55",
            office_ssids=["techgentsia"],
            phone_ssids=["galaxy a55"],
            probe_fn=lambda _u: False,
        )
        self.assertEqual(mode_phone, "laptop")
        self.assertIn("Galaxy A55", reason_phone)

    def test_context_face_crop_2_7x_scale(self):
        import numpy as np
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        ctx = stream.extract_context_face_crop(frame, [260, 180, 340, 260], scale=2.7, target_size=(216, 216))
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.shape, (216, 216, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
