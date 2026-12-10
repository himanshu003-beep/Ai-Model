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

    def test_sequence_id_and_expiry_lifecycle(self):
        t0 = time.time()
        tb = stream.TrackedFaceBuffer("login_face_099", [10, 10, 110, 110], t0)
        seq1 = tb.next_sequence_id()
        seq2 = tb.next_sequence_id()
        self.assertNotEqual(seq1, seq2)
        self.assertIn("login_face_099", seq1)
        self.assertEqual(tb.last_sequence_id, seq2)

        tb.append_sample(b"ctx1", b"face1", 55.0, t0 + 0.1)
        self.assertFalse(tb.is_sequence_expired(t0 + 0.5))
        self.assertTrue(
            tb.is_sequence_expired(t0 + 0.1 + stream.LIVENESS_SEQUENCE_TIMEOUT_SECONDS + 0.2)
        )

    def test_in_flight_overlap_blocks_duplicate_submission(self):
        t0 = time.time()
        tb = stream.TrackedFaceBuffer("login_face_007", [20, 20, 120, 120], t0)
        tb.in_flight = True
        samples = [(b"ctx", b"face", 60.0, t0 + i * 0.05) for i in range(5)]
        dispatched = stream._submit_sequence_bounded(
            sequence_samples=samples,
            camera_id="OFFICE_RTSP_LOGIN",
            camera_type="LOGIN",
            track_id=tb.track_id,
            is_clear=True,
            track_ref=tb,
            sequence_id="seq-overlap-test",
        )
        self.assertFalse(dispatched)

    def test_full_submission_semaphore_blocks_gracefully(self):
        t0 = time.time()
        tb = stream.TrackedFaceBuffer("login_face_008", [20, 20, 120, 120], t0)
        samples = [(b"ctx", b"face", 60.0, t0 + i * 0.05) for i in range(5)]
        acquired = 0
        try:
            while stream._SUBMISSION_SEM.acquire(blocking=False):
                acquired += 1
            dispatched = stream._submit_sequence_bounded(
                sequence_samples=samples,
                camera_id="OFFICE_RTSP_LOGIN",
                camera_type="LOGIN",
                track_id=tb.track_id,
                is_clear=True,
                track_ref=tb,
                sequence_id="seq-full-queue",
            )
            self.assertFalse(dispatched)
            self.assertFalse(tb.in_flight)
        finally:
            for _ in range(acquired):
                stream._SUBMISSION_SEM.release()

    def test_append_sample_rejects_reused_frame_seq_and_frozen_bytes(self):
        t0 = time.time()
        tb = stream.TrackedFaceBuffer("logout_face_002", [20, 20, 120, 120], t0)
        self.assertTrue(tb.append_sample(b"ctx_frame_1", b"face_1", 90.0, t0 + 0.1, frame_seq=101))
        # Same hardware frame_seq even past sample interval must NOT be sampled twice
        self.assertFalse(tb.append_sample(b"ctx_frame_1b", b"face_1b", 90.0, t0 + 0.3, frame_seq=101))
        # New frame_seq with identical frozen JPEG bytes must also be ignored
        self.assertFalse(tb.append_sample(b"ctx_frame_1", b"face_1", 90.0, t0 + 0.5, frame_seq=102))
        # New frame_seq + distinct fresh bytes succeeds
        self.assertTrue(tb.append_sample(b"ctx_frame_2", b"face_2", 95.0, t0 + 0.7, frame_seq=103))
        self.assertEqual(len(tb.frames), 2)

    def test_stationary_face_retries_after_uncertain_and_suppresses_after_handled(self):
        ft = stream.FaceTrackerState()
        box = [100, 100, 220, 220]
        t0 = time.time()

        ok0, reason0 = ft.evaluate_movement(box, t0)
        self.assertTrue(ok0)
        self.assertEqual(reason0, "initial_detection")

        # After UNCERTAIN / HTTP error -> short backoff, NOT permanent stationary lock
        ft.mark_retry_backoff(t0, 2.0, box)
        ok_wait, reason_wait = ft.evaluate_movement(box, t0 + 1.0)
        self.assertFalse(ok_wait)
        self.assertEqual(reason_wait, "retry_backoff")

        ok_retry, reason_retry = ft.evaluate_movement(box, t0 + 2.2)
        self.assertTrue(ok_retry)
        self.assertEqual(reason_retry, "awaiting_first_capture")

        # Once backend handled attendance -> stationary suppression activates
        ft.mark_capture_queued(t0 + 3.0, box)
        ok_done, reason_done = ft.evaluate_movement(box, t0 + 5.0)
        self.assertFalse(ok_done)
        self.assertEqual(reason_done, "stationary_suppression")

    def test_laptop_logout_camera_id_and_local_dual_profile(self):
        orig_logout = stream.CAM_LAPTOP_LOGOUT_SRC
        try:
            stream.CAM_LAPTOP_LOGOUT_SRC = "/dev/video0"
            plan_laptop = stream.resolve_camera_plan("laptop")
            self.assertIsNotNone(plan_laptop["logout"])
            self.assertEqual(plan_laptop["logout"]["camera_id"], "LAPTOP_LOGOUT_CAM")
        finally:
            stream.CAM_LAPTOP_LOGOUT_SRC = orig_logout

        plan_local = stream.resolve_camera_plan("auto", profile="local_dual")
        self.assertEqual(plan_local["mode"], "laptop")
        self.assertEqual(plan_local["profile"], "local_dual")
        self.assertEqual(plan_local["login"]["camera_id"], "SYSTEM_CAM")


if __name__ == "__main__":
    unittest.main(verbosity=2)
