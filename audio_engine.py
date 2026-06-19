"""
Gesture-controlled live remix/FX rig over a real audio track.

Hand 1 (first detected): vertical position -> speed, pinch -> gain,
                          horizontal position -> pan.
Hand 2 (second detected): openness -> filter cutoff, closed fist (<0.15)
                           -> stutter loop.

All audio parameters are eased toward gesture targets inside the audio
callback (same anti-click pattern as the old synth engine) so no
discontinuities reach the DAC between video frames.
"""

import subprocess
import threading

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
BLOCK_SIZE = 512

# Supply your own file at this path; any format ffmpeg supports works.
TRACK_PATH = "audio/M Huncho Ft sosocamo - WILD N FREE.mp3"


# ---------------------------------------------------------------------------
# DSP primitives (unit-tested externally – do not redesign the math)
# ---------------------------------------------------------------------------

class OnePoleLowpass:
    """DJ filter-knob sweep — cutoff recalculated from the eased gesture
    target once per block."""
    def __init__(self):
        self.y = np.zeros(2, dtype=np.float64)

    def process(self, block, cutoff_hz, sr=44100):
        cutoff_hz = min(cutoff_hz, sr / 2 - 100)
        alpha = 1.0 - np.exp(-2 * np.pi * cutoff_hz / sr)
        out = np.empty_like(block, dtype=np.float64)
        y = self.y.copy()
        for i in range(block.shape[0]):
            y = y + alpha * (block[i].astype(np.float64) - y)
            out[i] = y
        self.y = y
        return out.astype(np.float32)


class VariableSpeedPlayer:
    """Vinyl-style speed/pitch bend via linear-interpolated fractional read
    head. Wraps cleanly at track end."""
    def __init__(self, track):
        self.track = track
        self.n = track.shape[0]
        self.pos = 0.0

    def read(self, n_samples, speed):
        out = np.empty((n_samples, 2), dtype=np.float32)
        for i in range(n_samples):
            idx0 = int(self.pos) % self.n
            idx1 = (idx0 + 1) % self.n
            frac = self.pos - int(self.pos)
            out[i] = (1 - frac) * self.track[idx0] + frac * self.track[idx1]
            self.pos += speed
            if self.pos >= self.n:
                self.pos -= self.n
        return out


class Stutter:
    """Fist gesture freezes a short window and loops it — the glitch effect.
    capture() on fist-close, read() while held."""
    def __init__(self):
        self.buf = None
        self.pos = 0

    def capture(self, window):
        self.buf = window.copy()
        self.pos = 0

    def read(self, n):
        if self.buf is None or len(self.buf) == 0:
            return np.zeros((n, 2), dtype=np.float32)
        out = np.empty((n, 2), dtype=np.float32)
        L = len(self.buf)
        for i in range(n):
            out[i] = self.buf[self.pos % L]
            self.pos += 1
        return out


def dbfs(block):
    """Verified: full-scale sine reads ~-3.0 dBFS, as expected."""
    rms = np.sqrt(np.mean(block.astype(np.float64) ** 2) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


# ---------------------------------------------------------------------------
# Track loader
# ---------------------------------------------------------------------------

def _load_track(path):
    """Decode any ffmpeg-supported format to normalized float32 stereo at 44100 Hz.

    Equivalent to the pydub approach the spec describes, but calls ffmpeg
    directly to stay compatible with Python 3.13 (audioop was removed).
    Requires ffmpeg on PATH, which pydub also requires.
    """
    cmd = [
        "ffmpeg", "-nostdin", "-i", path,
        "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "2",
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    return samples.reshape(-1, 2)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class AudioEngine:
    def __init__(self):
        print(f"Loading track from {TRACK_PATH} ...")
        self._track = _load_track(TRACK_PATH)
        print(f"Loaded {len(self._track) / SAMPLE_RATE:.1f}s of stereo audio.")

        self._player = VariableSpeedPlayer(self._track)
        self._stutter = Stutter()
        self._lpf = OnePoleLowpass()

        # ~100ms stutter window
        self._stutter_window_samples = int(SAMPLE_RATE * 0.1)

        # Targets set by video thread, read by audio callback under lock.
        self._lock = threading.Lock()
        self._speed_target = 1.0
        self._gain_target = 1.0   # full volume by default; hand 1 pinch dims it
        self._pan_target = 0.5
        self._cutoff_target = 18000.0
        self._fist_held = False

        # Eased values — only written by audio callback; read from video
        # thread via GIL atomicity (floats/bool) for HUD display.
        self._speed = 1.0
        self._gain = 1.0
        self._pan = 0.5
        self._cutoff = 18000.0
        self._stutter_active = False

        # Separate lock for the post-effects dB value.
        self._db_lock = threading.Lock()
        self._db_value = -40.0

        self._stream = None

    # ------------------------------------------------------------------
    # Called from video thread every frame
    # ------------------------------------------------------------------

    def update(self, hand1=None, hand2=None):
        with self._lock:
            # Mute when nobody is in frame.
            if hand1 is None and hand2 is None:
                self._gain_target = 0.0
            elif hand1 is not None:
                # Hand 1 controls gain via pinch distance.
                pinch_dist = hand1.pinch.get("index", 0.25)
                self._gain_target = min(1.0, pinch_dist / 0.25)
            else:
                # Hand 2 only — no hand 1 to dim it, so play at full volume.
                self._gain_target = 1.0

            # Hand 2: everything else — speed, pan, filter, stutter.
            if hand2 is not None:
                _, iy = hand2.fingertips.get("index", (0.5, 0.5))
                # Vertical position [0,1] -> speed [0.5x .. 1.6x]
                self._speed_target = 0.5 + (1.0 - iy) * 1.1
                cx, _ = hand2.centroid
                self._pan_target = cx
                openness = hand2.openness
                # openness [0,1] -> cutoff [80 .. 18 000] Hz
                self._cutoff_target = 80.0 + openness * (18000.0 - 80.0)
                self._fist_held = openness < 0.15
            else:
                self._fist_held = False

    def get_db(self):
        with self._db_lock:
            return self._db_value

    def get_params(self):
        """Current eased params for HUD display. Thread-safe via GIL atomicity."""
        return {
            "gain": self._gain,
            "speed": self._speed,
            "cutoff": self._cutoff,
            "stutter": self._stutter_active,
        }

    # ------------------------------------------------------------------
    # Audio callback — runs on sounddevice's dedicated thread
    # ------------------------------------------------------------------

    def _callback(self, outdata, frames, time_info, status):
        dt = frames / SAMPLE_RATE

        with self._lock:
            speed_target = self._speed_target
            gain_target = self._gain_target
            pan_target = self._pan_target
            cutoff_target = self._cutoff_target
            fist_held = self._fist_held

        # Ease toward targets (same pattern as old synth: fast amp, slow pitch)
        self._speed += (speed_target - self._speed) * min(1.0, dt * 6.0)
        self._gain += (gain_target - self._gain) * min(1.0, dt * 10.0)
        self._pan += (pan_target - self._pan) * min(1.0, dt * 8.0)
        self._cutoff += (cutoff_target - self._cutoff) * min(1.0, dt * 4.0)

        # Stutter: capture on fist-close edge, freeze until release.
        # Reading directly from _track (no pos advance) means the player
        # resumes exactly from the capture point on release.
        if fist_held and not self._stutter_active:
            pos = int(self._player.pos)
            n = self._stutter_window_samples
            idxs = (np.arange(n) + pos) % self._player.n
            self._stutter.capture(self._track[idxs])
            self._stutter_active = True
        elif not fist_held:
            self._stutter_active = False

        if self._stutter_active:
            block = self._stutter.read(frames)
        else:
            block = self._player.read(frames, self._speed)

        # Lowpass filter
        block = self._lpf.process(block, self._cutoff)

        # Gain + stereo balance (pan=0.5 -> unity on both channels)
        block[:, 0] *= self._gain * 2.0 * (1.0 - self._pan)
        block[:, 1] *= self._gain * 2.0 * self._pan

        # Soft limiter
        block = np.tanh(block * 0.8).astype(np.float32)

        db = dbfs(block)
        with self._db_lock:
            self._db_value = db

        outdata[:] = block

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=2,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
