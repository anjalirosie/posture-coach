"""Live posture coach with your webcam.

    python coach_live.py            # webcam 0
    python coach_live.py --camera 1
    python coach_live.py --video some_clip.mp4

Sit up straight for the first 10 seconds (calibration), then study as usual. Press q to quit.
Runs fully on your computer: no video is saved or sent anywhere.
"""
from __future__ import annotations

import argparse
import os
import time
import urllib.request

import cv2
import numpy as np

from posture.classifier import SoftmaxRegression
from posture.coach import Coach
from posture.features import Baseline, features, model_input
from posture.keypoints import from_mediapipe

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
MODEL_PATH = "models/pose_landmarker_lite.task"
CALIBRATION_S = 10
FPS = 2.0          # posture changes slowly: 2 analyses per second is plenty and saves battery


def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe pose model (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL_PATH),
                                        running_mode=vision.RunningMode.VIDEO)
    return mp, vision.PoseLandmarker.create_from_options(opts)


def detect_keypoints(mp, landmarker, frame_bgr, ts_ms):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
    return from_mediapipe(res.pose_landmarks[0]) if res.pose_landmarks else None


def draw(frame, kp, status, colour):
    h, w = frame.shape[:2]
    if kp is not None:
        pts = (kp[:, :2] * [w, h]).astype(int)
        for a, b in [(3, 4), (0, 1), (0, 2), (3, 5), (4, 6)]:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), colour, 3)
        for p in pts:
            cv2.circle(frame, tuple(p), 5, colour, -1)
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    model = SoftmaxRegression.load("models/posture_classifier.json")
    mp, landmarker = make_landmarker()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    baseline, coach = Baseline(), Coach(fps=FPS)
    start, last, message, message_until = time.time(), 0.0, "", 0.0
    status, colour = "Sit up straight: calibrating...", (255, 255, 255)
    kp = None
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if now - last >= 1 / FPS:
            last = now
            kp = detect_keypoints(mp, landmarker, frame, int((now - start) * 1000))
            f = features(kp) if kp is not None else None
            if now - start < CALIBRATION_S:
                baseline.add(f)
                status = f"Sit up straight: calibrating... {CALIBRATION_S - int(now - start)}"
            elif not baseline.ready:
                status, colour = "Couldn't see your shoulders. Restart facing the camera.", (0, 0, 255)
            elif f is None:
                status, colour = "Can't see you", (160, 160, 160)
            else:
                proba = model.predict_proba(model_input(baseline.relative(f)))[0]
                nudge = coach.step(proba)
                if nudge:
                    message, message_until = nudge, now + 6
                    print("\a" + nudge)                       # terminal bell
                label = ["good posture", "slouching", "leaning"][int(np.argmax(proba))]
                colour = (0, 200, 0) if coach.ema < coach.on else (0, 165, 255)
                status = f"{label}   (bad-posture score {coach.ema:.2f})"
        draw(frame, kp, message if now < message_until else status,
             (0, 0, 255) if now < message_until else colour)
        cv2.imshow("Posture coach (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
