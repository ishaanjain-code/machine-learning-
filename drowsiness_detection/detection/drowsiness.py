"""
Drowsiness classification module for DrowsyGuard.

Computes Eye Aspect Ratio (EAR) using MediaPipe Face Mesh landmarks and
head-pose pitch via OpenCV solvePnP. Maintains per-person consecutive
frame counters using IoU matching to track individuals across frames.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── MediaPipe Face Mesh landmark indices ──────────────────────────────────────
# Left eye:  p1=133, p2=160, p3=158, p4=33, p5=153, p6=144
# Right eye: p1=362, p2=385, p3=387, p4=263, p5=373, p6=380
_LEFT_EYE = [133, 160, 158, 33, 153, 144]
_RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# EAR threshold and consecutive-frame requirement
_EAR_THRESHOLD = 0.25
_EAR_CONSEC_FRAMES = 3

# Head-pose pitch threshold in degrees
_PITCH_THRESHOLD = 30.0

# 3-D model points for 6 canonical facial landmarks (neutral pose, cm-scale)
_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),       # Nose tip
        (0.0, -330.0, -65.0),  # Chin
        (-225.0, 170.0, -135.0),  # Left eye corner
        (225.0, 170.0, -135.0),   # Right eye corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ],
    dtype=np.float64,
)

# Corresponding MediaPipe Face Mesh landmark indices for pose estimation
_POSE_LANDMARK_IDS = [1, 152, 226, 446, 57, 287]


def _ear(landmarks: np.ndarray, indices: List[int]) -> float:
    """
    Compute Eye Aspect Ratio for a set of 6 landmark indices.

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Args:
        landmarks: Array of shape (N, 2) with (x, y) pixel coordinates.
        indices:   6-element list [p1, p2, p3, p4, p5, p6].

    Returns:
        EAR scalar value.
    """
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]
    a = np.linalg.norm(p2 - p6)
    b = np.linalg.norm(p3 - p5)
    c = np.linalg.norm(p1 - p4)
    if c < 1e-6:
        return 0.0
    return float((a + b) / (2.0 * c))


def _iou(box_a: Tuple, box_b: Tuple) -> float:
    """
    Compute Intersection-over-Union between two bounding boxes.

    Args:
        box_a: (x, y, w, h) for box A.
        box_b: (x, y, w, h) for box B.

    Returns:
        IoU score in [0, 1].
    """
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class DrowsinessDetector:
    """
    Classifies each detected person as AWAKE or SLEEPING.

    Uses EAR (primary) and head-pose pitch (fallback) computed from
    MediaPipe Face Mesh 468-point landmarks. Maintains per-person
    consecutive-frame counters matched via bounding-box IoU.
    """

    def __init__(self) -> None:
        """Initialise the drowsiness detector and attempt to load MediaPipe Face Mesh."""
        self._mesh = None
        self._use_mediapipe = False
        # Per-track state: maps track_id -> {"bbox": ..., "counter": int}
        self._tracks: Dict[int, Dict] = {}
        self._next_track_id = 0
        self._init_mesh()

    def _init_mesh(self) -> None:
        """Load MediaPipe Face Mesh."""
        try:
            import mediapipe as mp  # type: ignore

            self._mp_face_mesh = mp.solutions.face_mesh
            self._mesh = self._mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=6,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._use_mediapipe = True
            logger.info("DrowsinessDetector: MediaPipe Face Mesh ready")
        except Exception as exc:
            logger.warning("MediaPipe Face Mesh unavailable (%s); EAR will be skipped", exc)

    def reset(self) -> None:
        """Reset all per-person tracking state (call at mode start or stop)."""
        self._tracks.clear()
        self._next_track_id = 0

    def classify(
        self, rgb_frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Classify each detected person as AWAKE or SLEEPING.

        Args:
            rgb_frame:  RGB numpy array.
            detections: List of detection dicts from FaceDetector.detect().

        Returns:
            List of status dicts (same order as detections), each containing:
                - ``state``: "AWAKE" or "SLEEPING".
                - ``ear``:   Average EAR value (or None).
                - ``pitch``: Head pitch in degrees (or None).
                - ``counter``: Consecutive sleeping frames for this person.
        """
        if not detections:
            return []

        statuses = []
        h, w = rgb_frame.shape[:2]

        # ── Run Face Mesh on the whole frame ──────────────────────────────────
        mesh_landmarks_list: List[Optional[np.ndarray]] = [None] * len(detections)

        if self._use_mediapipe and self._mesh is not None:
            results = self._mesh.process(rgb_frame)
            if results.multi_face_landmarks:
                # Match mesh results to detections by finding the mesh face whose
                # nose tip (landmark 1) falls inside each detection bounding box.
                for face_lms in results.multi_face_landmarks:
                    lm_array = np.array(
                        [(lm.x * w, lm.y * h) for lm in face_lms.landmark],
                        dtype=np.float32,
                    )
                    nose_tip = lm_array[1]
                    for det_idx, det in enumerate(detections):
                        x, y, bw, bh = det["bbox"]
                        if x <= nose_tip[0] <= x + bw and y <= nose_tip[1] <= y + bh:
                            if mesh_landmarks_list[det_idx] is None:
                                mesh_landmarks_list[det_idx] = lm_array
                            break

        # ── Match detections to existing tracks (IoU) ─────────────────────────
        matched_track_ids: List[Optional[int]] = [None] * len(detections)
        used_tracks = set()

        for det_idx, det in enumerate(detections):
            best_iou = 0.3  # minimum IoU to consider a match
            best_tid = None
            for tid, track in self._tracks.items():
                if tid in used_tracks:
                    continue
                iou_score = _iou(det["bbox"], track["bbox"])
                if iou_score > best_iou:
                    best_iou = iou_score
                    best_tid = tid
            if best_tid is not None:
                matched_track_ids[det_idx] = best_tid
                used_tracks.add(best_tid)
            else:
                # New person — assign a new track
                matched_track_ids[det_idx] = self._next_track_id
                self._tracks[self._next_track_id] = {"bbox": det["bbox"], "counter": 0}
                self._next_track_id += 1

        # ── Classify each person ──────────────────────────────────────────────
        new_tracks: Dict[int, Dict] = {}

        for det_idx, det in enumerate(detections):
            tid = matched_track_ids[det_idx]
            track = self._tracks.get(tid, {"bbox": det["bbox"], "counter": 0})
            track["bbox"] = det["bbox"]  # update position

            lm = mesh_landmarks_list[det_idx]
            avg_ear: Optional[float] = None
            pitch: Optional[float] = None
            is_sleeping = False

            if lm is not None:
                # Compute EAR
                left_ear = _ear(lm, _LEFT_EYE)
                right_ear = _ear(lm, _RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2.0

                if avg_ear < _EAR_THRESHOLD:
                    track["counter"] += 1
                else:
                    track["counter"] = 0

                if track["counter"] >= _EAR_CONSEC_FRAMES:
                    is_sleeping = True

                # Head-pose fallback (if eyes are borderline)
                if not is_sleeping:
                    pitch = self._compute_pitch(lm, h, w)
                    if pitch is not None and pitch > _PITCH_THRESHOLD:
                        is_sleeping = True
            else:
                # No landmarks — reset counter; cannot classify reliably
                track["counter"] = 0

            new_tracks[tid] = track
            statuses.append(
                {
                    "state": "SLEEPING" if is_sleeping else "AWAKE",
                    "ear": avg_ear,
                    "pitch": pitch,
                    "counter": track["counter"],
                }
            )

        # Remove stale tracks not matched this frame
        self._tracks = new_tracks
        return statuses

    @staticmethod
    def _compute_pitch(
        landmarks: np.ndarray, h: int, w: int
    ) -> Optional[float]:
        """
        Estimate head pitch using OpenCV solvePnP.

        Args:
            landmarks: Face Mesh landmark array of shape (N, 2).
            h:         Frame height in pixels.
            w:         Frame width in pixels.

        Returns:
            Pitch angle in degrees (positive = chin-down), or None on failure.
        """
        try:
            import cv2  # type: ignore

            image_points = np.array(
                [landmarks[i] for i in _POSE_LANDMARK_IDS], dtype=np.float64
            )

            focal_length = w
            camera_matrix = np.array(
                [[focal_length, 0, w / 2], [0, focal_length, h / 2], [0, 0, 1]],
                dtype=np.float64,
            )
            dist_coeffs = np.zeros((4, 1))

            success, rot_vec, _ = cv2.solvePnP(
                _MODEL_POINTS,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                return None

            rot_mat, _ = cv2.Rodrigues(rot_vec)
            # Decompose rotation matrix to Euler angles
            sy = np.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
            singular = sy < 1e-6
            if not singular:
                pitch_rad = np.arctan2(-rot_mat[2, 0], sy)
            else:
                pitch_rad = np.arctan2(-rot_mat[2, 0], sy)

            return float(np.degrees(pitch_rad))
        except Exception as exc:
            logger.debug("solvePnP failed: %s", exc)
            return None
