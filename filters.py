"""
One Euro Filter for landmark smoothing.

Based on Casiez, Roussel & Vogel (2012), "1-Euro Filter: A Simple
Speed-based Low-pass Filter for Noisy Input in Interactive Systems."

The problem: raw MediaPipe landmarks jitter a few pixels frame to frame
even when your hand is dead still. Feed that straight into an audio
parameter and you get an audible buzz on every "held" note. A naive fix
(a simple moving average) kills the jitter but adds lag, which makes
fast gestures feel sluggish.

The One Euro Filter resolves that tradeoff instead of picking a side: it
adapts its own cutoff frequency to the *speed* of the signal. Slow-moving
input gets heavily smoothed (kills jitter on held positions). Fast-moving
input gets lightly smoothed (kills lag on quick gestures). `beta`
controls how aggressively the cutoff opens up as speed increases.
"""

import math


class _LowPassFilter:
    def __init__(self):
        self._y = None

    def filter(self, x, alpha):
        if self._y is None:
            self._y = x
        else:
            self._y = alpha * x + (1.0 - alpha) * self._y
        return self._y

    @property
    def last_value(self):
        return self._y


class OneEuroFilter:
    def __init__(self, freq=30.0, mincutoff=1.0, beta=0.0, dcutoff=1.0):
        """
        freq: expected sampling rate (Hz). Updated automatically per-call
              from real timestamps, so this is just an initial guess.
        mincutoff: cutoff frequency when the signal isn't moving. Lower =
              smoother but more lag on held positions.
        beta: how much the cutoff opens up as speed increases. Higher =
              less lag on fast motion, but more jitter survives.
        dcutoff: cutoff for filtering the derivative (speed) estimate
              itself. Rarely needs tuning.
        """
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff

        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time = None

    @staticmethod
    def _alpha(cutoff, freq):
        te = 1.0 / freq
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x, timestamp):
        if self._last_time is not None:
            dt = timestamp - self._last_time
            if dt > 1e-6:
                self.freq = 1.0 / dt
        self._last_time = timestamp

        prev_x = self._x_filter.last_value
        dx = 0.0 if prev_x is None else (x - prev_x) * self.freq

        edx = self._dx_filter.filter(dx, self._alpha(self.dcutoff, self.freq))
        cutoff = self.mincutoff + self.beta * abs(edx)

        return self._x_filter.filter(x, self._alpha(cutoff, self.freq))
