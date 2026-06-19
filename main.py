"""
kinesynth – gesture-controlled live remix/FX rig.

Run:  python main.py
Quit: press 'q' in the video window

Gesture guide:
  Hand 1 (first detected):
    vertical index position  -> playback speed / pitch bend (0.5x – 1.6x)
    thumb-index pinch        -> gain  (open = loud, closed = muted)
    horizontal position      -> stereo pan/balance
  Hand 2 (second detected):
    hand openness            -> lowpass filter cutoff (open = bright)
    closed fist (openness<0.15) -> stutter loop (holds ~100ms window)

Audio file: set TRACK_PATH in audio_engine.py, default "audio/track.mp3".
"""

import cv2

from hand_tracker import HandTracker
from audio_engine import AudioEngine
from visualizer import SciFiVisualizer

MAX_HANDS = 2


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera permissions.")

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read a frame from the webcam.")
    height, width = frame.shape[:2]

    tracker = HandTracker(max_hands=MAX_HANDS)
    visualizer = SciFiVisualizer(width, height)
    engine = AudioEngine()
    engine.start()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # selfie view
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_states = tracker.process(rgb)

            hand1 = hand_states[0] if len(hand_states) > 0 else None
            hand2 = hand_states[1] if len(hand_states) > 1 else None
            engine.update(hand1, hand2)

            audio_params = engine.get_params()
            audio_params["db"] = engine.get_db()

            out_frame = visualizer.render(frame, hand_states, audio_params)
            cv2.imshow("kinesynth", out_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        engine.stop()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
