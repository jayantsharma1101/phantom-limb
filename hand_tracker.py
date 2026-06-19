"""
Wraps MediaPipe's HandLandmarker (Tasks API) and turns raw landmarks
into stable, semantically useful gesture features per hand: fingertip
positions, thumb-to-fingertip pinch distances, hand openness, and hand
centroid. Every coordinate is run through a One Euro Filter before it
ever reaches the synth engine.

Note: MediaPipe deprecated the old `mp.solutions.hands` API in favor of
this Tasks-based one. If you're following an older tutorial, the `.task`
model file + `HandLandmarker.create_from_options` pattern below is the
current way to do this.
"""

import math
import os
import time
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

FINGERTIPS = {
    "thumb": THUMB_TIP,
    "index": INDEX_TIP,
    "middle": MIDDLE_TIP,
    "ring": RING_TIP,
    "pinky": PINKY_TIP,
}


def ensure_model():
    """Downloads the hand landmark model on first run if it's missing."""
    if os.path.exists(MODEL_PATH):
        return
    print(f"Downloading hand landmark model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


class HandState:
    """Smoothed, semantic snapshot of one hand for a single frame."""

    def __init__(self, label):
        self.label = label  # "Left" or "Right" (selfie-view mirrored)
        self.landmarks = {}    # landmark_id (0-20) -> (x, y) normalized [0,1], all smoothed
        self.fingertips = {}   # name -> (x, y) normalized [0,1]
        self.pinch = {}        # name -> distance from thumb tip
        self.openness = 0.0    # 0 (fist) .. 1 (open palm), rough heuristic
        self.centroid = (0.5, 0.5)


class HandTracker:
    def __init__(self, max_hands=2, smoothing_mincutoff=0.8, smoothing_beta=0.4):
        ensure_model()
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mincutoff = smoothing_mincutoff
        self._beta = smoothing_beta
        self._filters = {}  # (hand_label, landmark_idx, axis) -> OneEuroFilter
        self._start_time = time.time()

        # Imported here to avoid a hard dependency at module import time
        # for anything that only wants the constants above.
        from filters import OneEuroFilter
        self._OneEuroFilter = OneEuroFilter

    def _get_filter(self, hand_label, idx, axis):
        key = (hand_label, idx, axis)
        if key not in self._filters:
            self._filters[key] = self._OneEuroFilter(
                mincutoff=self._mincutoff, beta=self._beta
            )
        return self._filters[key]

    def process(self, frame_rgb):
        """frame_rgb: HxWx3 uint8 RGB array. Returns a list of HandState
        (0, 1, or 2 entries)."""
        ts_ms = int((time.time() - self._start_time) * 1000)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        states = []
        if not result.hand_landmarks:
            return states

        now = time.time()
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name  # "Left" or "Right"
            state = HandState(label)

            # Filter all 21 landmarks through their own OneEuroFilter.
            for lm_idx in range(21):
                lm = landmarks[lm_idx]
                fx = self._get_filter(label, lm_idx, "x")(lm.x, now)
                fy = self._get_filter(label, lm_idx, "y")(lm.y, now)
                state.landmarks[lm_idx] = (fx, fy)

            # Fingertips are a named view into the full landmark set.
            xs, ys = [], []
            for name, idx in FINGERTIPS.items():
                fx, fy = state.landmarks[idx]
                state.fingertips[name] = (fx, fy)
                xs.append(fx)
                ys.append(fy)

            thumb_x, thumb_y = state.fingertips["thumb"]
            for name, (fx, fy) in state.fingertips.items():
                if name == "thumb":
                    continue
                state.pinch[name] = math.hypot(fx - thumb_x, fy - thumb_y)

            wx, wy = state.landmarks[WRIST]
            spread = sum(
                math.hypot(fx - wx, fy - wy)
                for fx, fy in state.fingertips.values()
            ) / len(state.fingertips)
            state.openness = max(0.0, min(1.0, spread / 0.3))
            state.centroid = (sum(xs) / len(xs), sum(ys) / len(ys))

            states.append(state)

        return states

    def close(self):
        self._landmarker.close()
