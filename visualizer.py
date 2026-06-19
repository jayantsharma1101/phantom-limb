"""
Dystopian surveillance-HUD overlay.

Render pipeline:
  glitch skeletons on glow layer
  -> Gaussian bloom blended onto camera frame
  -> chromatic aberration
  -> scrolling scanlines
  -> dB meter + HUD text + corner brackets  (unaffected by blur)
"""

import time

import cv2
import numpy as np

# Hand skeleton colors (BGR)
HAND_COLORS = [
    (60, 60, 235),    # blood red  – hand 0
    (60, 230, 80),    # acid green – hand 1
]
AMBER = (0, 160, 230)       # electric amber for corner brackets
ACID_GREEN = (60, 230, 80)  # HUD text and meter green segments

# MediaPipe landmark chains (wrist -> ... -> fingertip)
FINGER_CHAINS = {
    "thumb":  [0, 1, 2, 3, 4],
    "index":  [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring":   [0, 13, 14, 15, 16],
    "pinky":  [0, 17, 18, 19, 20],
}
FINGERTIP_IDS = {4, 8, 12, 16, 20}

_rng = np.random.default_rng()


def draw_glitch_skeleton(layer, pts, color, t, corruption=0.06):
    """Draw hand skeleton as a corrupted military-surveillance feed.

    pts: dict of landmark_id -> (px, py) in pixel coords.
    Randomly skips ~6% of bone segments and jitters ~30% of joints.
    Corner-bracket reticle is placed at the index fingertip (id 8).
    """
    for chain in FINGER_CHAINS.values():
        for a, b in zip(chain[:-1], chain[1:]):
            if a not in pts or b not in pts:
                continue
            if _rng.random() < corruption:
                continue  # corrupted segment — drop it
            p1 = pts[a]
            p2 = pts[b]
            if _rng.random() < 0.3:
                jx = int(_rng.integers(-3, 4))
                jy = int(_rng.integers(-3, 4))
                p1 = (p1[0] + jx, p1[1] + jy)
            cv2.line(layer, p1, p2, color, 1, cv2.LINE_AA)

    for lid, pt in pts.items():
        r = 5 if lid in FINGERTIP_IDS else 2
        cv2.circle(layer, pt, r, color, -1, cv2.LINE_AA)

    # Corner-bracket targeting reticle around index tip (drone-HUD style)
    if 8 in pts:
        ix, iy = pts[8]
        arm, gap = 14, 20
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            bx, by = ix + dx * gap, iy + dy * gap
            cv2.line(layer, (bx, by), (bx + dx * arm, by), color, 2)
            cv2.line(layer, (bx, by), (bx, by + dy * arm), color, 2)


def chromatic_aberration(img, shift=2):
    """Roll R channel right, B channel left – cheap digital-distortion artifact."""
    b, g, r = cv2.split(img)
    r = np.roll(r, shift, axis=1)
    b = np.roll(b, -shift, axis=1)
    return cv2.merge([b, g, r])


def add_scanlines(img, t, intensity=14):
    """Darken every 4th row by intensity; offset scrolls over time for a
    CRT/surveillance-feed look instead of static bands."""
    offset = int(t * 40) % 4
    result = img.copy()
    result[offset::4] = np.clip(
        result[offset::4].astype(np.int16) - intensity, 0, 255
    ).astype(np.uint8)
    return result


def draw_db_meter(img, x, y, height, db_value, db_min=-40, db_max=0):
    """Vertical segmented LED-style dB bar.

    Green below 60% fill, amber 60-85%, blood red above 85%.
    Unlit segments shown as dim-gray outlines.
    """
    n_segs = 20
    seg_h = height // n_segs
    seg_w = 16
    gap = 2

    fill = (db_value - db_min) / (db_max - db_min)
    fill = max(0.0, min(1.0, fill))
    n_lit = int(fill * n_segs)

    for i in range(n_segs):
        sy = y + height - (i + 1) * seg_h
        tl = (x, sy)
        br = (x + seg_w, sy + seg_h - gap)
        ratio = (i + 1) / n_segs
        if i < n_lit:
            if ratio <= 0.60:
                col = ACID_GREEN
            elif ratio <= 0.85:
                col = AMBER
            else:
                col = (60, 60, 235)   # blood red for danger zone
            cv2.rectangle(img, tl, br, col, -1)
        else:
            cv2.rectangle(img, tl, br, (35, 35, 35), 1)


class SciFiVisualizer:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self._start_time = time.time()

    def render(self, frame, hand_states, audio_params):
        """
        frame:        BGR uint8 camera frame (already flipped for selfie view)
        hand_states:  list of HandState
        audio_params: dict – gain, speed, cutoff, stutter (bool), db
        """
        t = time.time() - self._start_time
        h, w = self.height, self.width

        # --- Glow layer: skeletons only ---
        glow = np.zeros_like(frame)
        for i, state in enumerate(hand_states):
            if not state.landmarks:
                continue
            color = HAND_COLORS[i % len(HAND_COLORS)]
            pts = {
                lid: (int(nx * w), int(ny * h))
                for lid, (nx, ny) in state.landmarks.items()
            }
            draw_glitch_skeleton(glow, pts, color, t)

        # --- Bloom: blur glow and additively blend onto camera ---
        blurred = cv2.GaussianBlur(glow, (0, 0), sigmaX=9, sigmaY=9)
        bloom = cv2.addWeighted(glow, 1.0, blurred, 1.2, 0)
        out = cv2.add(frame, bloom)

        # --- Post-processing: CA then scanlines ---
        out = chromatic_aberration(out, shift=2)
        out = add_scanlines(out, t)

        # --- Overlays (drawn after blur/CA/scanlines, so they stay sharp) ---

        # dB meter – top-right corner
        meter_h = h // 3
        draw_db_meter(out, w - 32, 20, meter_h, audio_params.get("db", -40.0))

        # HUD text – bottom-left
        gain = audio_params.get("gain", 0.0)
        speed = audio_params.get("speed", 1.0)
        cutoff = audio_params.get("cutoff", 18000.0)
        stutter = audio_params.get("stutter", False)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        lines = [
            f"GAIN  {gain:.2f}",
            "MODE  STUTTER" if stutter else f"CUTOFF {int(cutoff):5d} Hz",
            f"SPEED {speed:.2f}x",
        ]
        for j, line in enumerate(lines):
            cv2.putText(
                out, line, (14, h - 72 + j * 22),
                font, scale, ACID_GREEN, 1, cv2.LINE_AA,
            )

        # Corner brackets (electric amber)
        self._draw_hud_frame(out)

        return out

    @staticmethod
    def _draw_hud_frame(frame):
        h, w = frame.shape[:2]
        arm = 30
        c = AMBER
        for x, y, dx, dy in [
            (10, 10, 1, 1),
            (w - 10, 10, -1, 1),
            (10, h - 10, 1, -1),
            (w - 10, h - 10, -1, -1),
        ]:
            cv2.line(frame, (x, y), (x + dx * arm, y), c, 2)
            cv2.line(frame, (x, y), (x, y + dy * arm), c, 2)
