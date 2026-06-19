# kinesynth

A webcam turns your hands into a live remix and FX rig over a real track.
No controller, no DAW — two hands on a dystopian surveillance HUD, shaping
the music in real time.

![preview](preview_frame.png)

## What it does

- **MediaPipe HandLandmarker** tracks up to 2 hands, 21 points each, live.
  Every landmark is run through a One Euro Filter before it touches audio.
- **Hand 1** is the DJ deck: raise/lower for speed (vinyl pitch-bend),
  pinch for gain, slide left/right for stereo pan.
- **Hand 2** is the FX rack: open hand = full-frequency signal; close it
  progressively for a lowpass sweep; make a fist to trigger a stutter loop
  that freezes and repeats a 100ms window of the track.
- A **dystopian HUD overlay** — corrupted bone skeletons, scrolling
  scanlines, chromatic aberration, a segmented dB meter, and a monospace
  readout of live values — sits on top of the camera feed. No soft glows.

## Setup

```bash
brew install ffmpeg          # or apt/choco — required for track decoding
pip install -r requirements.txt
```

Drop your audio file (any format ffmpeg supports) into `audio/` and set
`TRACK_PATH` at the top of `audio_engine.py`. Then:

```bash
python main.py
```

First run downloads the hand landmark model (~10MB) automatically.
Quit with `q` in the video window.

**Linux:** if you get `OSError: PortAudio library not found`, run
`sudo apt-get install libportaudio2` first.

## Gesture reference

| Hand | Gesture | Effect |
|---|---|---|
| 1 | Index finger height | Playback speed / pitch bend (0.5× – 1.6×) |
| 1 | Thumb-index pinch | Gain (open = loud, closed = muted) |
| 1 | Horizontal position | Stereo pan / balance |
| 2 | Hand openness | Lowpass filter cutoff (open = bright, ~18kHz) |
| 2 | Closed fist | Stutter loop — freezes a 100ms window and repeats it |

First hand MediaPipe detects = hand 1, second = hand 2.

## The parts that were actually hard

1. **Raw landmarks jitter** even when your hand is still — a few pixels
   of noise per frame. Feed that straight into a speed parameter and you
   get an audible wobble at every held position. Fixed with a **One Euro
   Filter** (`filters.py`): it adapts its smoothing to signal speed, so
   still positions get heavy smoothing and fast gestures stay responsive —
   the two things a plain moving average can't do at once.

2. **The video loop runs at ~30Hz; the audio callback fires every ~12ms.**
   If a parameter jumps discontinuously between callbacks you get an
   audible click. Every parameter (speed, gain, pan, cutoff) is eased
   sample-block by sample-block inside the callback, not snapped to the
   latest gesture value.

3. **Stutter without position drift.** When a fist triggers the stutter,
   the code reads a 100ms window directly from the track array (no
   read-head advance). The `VariableSpeedPlayer` position is frozen during
   the whole stutter. On fist release, playback resumes exactly from the
   capture point — no jump, no skip.

4. **pydub dropped for Python 3.13.** `audioop` was removed in Python
   3.13 and pydub depends on it. Track loading calls ffmpeg directly via
   subprocess, decoding to `f32le` PCM at 44100 Hz — the same data pydub
   would have produced, with no extra dependency.

## What I'd change next

- Hand identity is "first detected, second detected" — hands can swap
  roles if they leave and re-enter frame in a different order. Tracking
  by position continuity would fix this.
- Speed range (0.5×–1.6×) and filter range (80Hz–18kHz) are hardcoded.
  A short calibration pass or per-session config would let different
  performers tune them without editing source.
- The Python loops inside `VariableSpeedPlayer.read()` and
  `OnePoleLowpass.process()` run 512 iterations per audio block. They're
  fast enough, but could be vectorised with NumPy for a tighter callback
  budget.

## Stack

Python · OpenCV · MediaPipe (Tasks API) · NumPy · sounddevice · ffmpeg
