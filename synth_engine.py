"""
Generative synth engine.

The brief here was "gestures create sound, not just shape it." A
volume-knob mapping (hand height -> volume of a backing track) is
control, not generation. To actually generate, each voice is a small
additive oscillator stack that runs an autonomous drift process — slow
sine LFOs at incommensurate rates, per harmonic — so the timbre keeps
evolving even when your hand holds perfectly still. Gestures don't set
the sound directly; they set *targets* that the voice eases toward,
and the drift rides on top of that target.

The real engineering constraint: the audio callback fires on its own
thread roughly every 10-20ms, reading whatever gesture state the video
thread (~30Hz) last wrote. If a parameter jumps discontinuously between
callbacks, you get an audible click. So every parameter is eased toward
its target sample-block by sample-block inside the callback, not just
snapped to the latest value.
"""

import threading

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
BLOCK_SIZE = 512

# Pentatonic-ish scale (semitones from root). Pitch is quantized to this
# regardless of exact finger position, so the mapping always lands
# musically instead of sounding like a theremin warble.
SCALE_INTERVALS = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24]
ROOT_FREQ = 110.0  # A2


def scale_freq(t):
    """t in [0,1] -> frequency quantized to the scale, spanning ~2 octaves."""
    t = max(0.0, min(1.0, t))
    idx = round(t * (len(SCALE_INTERVALS) - 1))
    semitones = SCALE_INTERVALS[idx]
    return ROOT_FREQ * (2.0 ** (semitones / 12.0))


class Voice:
    """One generative oscillator stack: gesture-set targets plus its own
    autonomous drift, eased to avoid clicks between audio blocks."""

    def __init__(self, seed=0):
        self._phase = [0.0, 0.0, 0.0]  # 3 stacked harmonics
        rng = np.random.default_rng(seed)
        self._drift_phase = rng.uniform(0, 2 * np.pi, size=3)
        self._drift_rate = np.array([0.07, 0.11, 0.05]) * (1.0 + seed * 0.3)

        self.freq = ROOT_FREQ
        self.amp = 0.0
        self.brightness = 0.5
        self.pan = 0.5

        self.target_freq = ROOT_FREQ
        self.target_amp = 0.0
        self.target_brightness = 0.5
        self.target_pan = 0.5

    def set_targets(self, freq=None, amp=None, brightness=None, pan=None):
        if freq is not None:
            self.target_freq = freq
        if amp is not None:
            self.target_amp = amp
        if brightness is not None:
            self.target_brightness = brightness
        if pan is not None:
            self.target_pan = pan

    def render(self, n_samples, dt):
        # Ease toward targets - this is the anti-click smoothing.
        # Pitch eases slower than amplitude: fast hand motion shouldn't
        # cause audible pitch-bend artifacts, but mute/unmute (amp)
        # should feel responsive.
        self.freq += (self.target_freq - self.freq) * min(1.0, dt * 6.0)
        self.amp += (self.target_amp - self.amp) * min(1.0, dt * 10.0)
        self.brightness += (self.target_brightness - self.brightness) * min(1.0, dt * 4.0)
        self.pan += (self.target_pan - self.pan) * min(1.0, dt * 8.0)

        # Autonomous drift: independent slow sines nudging each
        # harmonic's weight, so the texture is alive even at a held
        # target.
        self._drift_phase = self._drift_phase + self._drift_rate * dt
        drift = 0.5 + 0.5 * np.sin(self._drift_phase)

        t = np.arange(n_samples) / SAMPLE_RATE
        out = np.zeros(n_samples)

        harmonic_ratios = (1.0, 2.0, 3.0)
        harmonic_weights = (1.0, self.brightness, self.brightness ** 2)
        weight_sum = sum(harmonic_weights) or 1.0

        for h, (ratio, weight) in enumerate(zip(harmonic_ratios, harmonic_weights)):
            w = 2 * np.pi * self.freq * ratio
            phase = self._phase[h] + w * t
            out += weight * drift[h] * np.sin(phase)
            self._phase[h] = float(phase[-1]) % (2 * np.pi)

        out *= self.amp / weight_sum
        return out


class SynthEngine:
    def __init__(self, num_voices=2):
        self.voices = [Voice(seed=i) for i in range(num_voices)]
        self._stream = None
        self._lock = threading.Lock()

    def update_voice(self, index, **targets):
        if index < 0 or index >= len(self.voices):
            return
        with self._lock:
            self.voices[index].set_targets(**targets)

    def _callback(self, outdata, frames, time_info, status):
        dt = frames / SAMPLE_RATE
        left = np.zeros(frames)
        right = np.zeros(frames)

        with self._lock:
            for voice in self.voices:
                mono = voice.render(frames, dt)
                left += mono * (1.0 - voice.pan)
                right += mono * voice.pan

        stereo = np.stack([left, right], axis=1)
        stereo = np.tanh(stereo * 0.8)  # soft limiter, keeps overlap from clipping
        outdata[:] = stereo.astype(np.float32)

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
