# Posture Coach: A Webcam That Tells You When You're Slouching

Long study sessions plus a laptop usually means a sore neck. This app watches your
posture through the webcam while you work and gives you **one gentle nudge** when you've
been slouching or leaning for a while. It doesn't nag you every time you glance at your
phone. Everything runs locally, and no video is saved or sent anywhere.

![Simulated study session](media/session.gif)

*A simulated 20-minute session, sped up. Grey: when posture was really bad. Blue: the
coach's smoothed score. Red lines: nudges. Short spikes from glancing away or leaning in
to read are ignored. Sustained slouching gets one nudge, then a cool-down.*

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe Pose<br/>33 body landmarks]
    B --> C[7 upper-body keypoints]
    C --> D[Posture features<br/>in shoulder-width units]
    D --> E[Compare with YOUR<br/>upright calibration]
    E --> F[Softmax regression<br/>good / slouch / lean]
    F --> G[Coach: smoothing, hysteresis,<br/>30 s hold, 2 min cool-down]
    G --> H[Nudge]
```

1. **Pose estimation:** Google's pretrained MediaPipe Pose Landmarker finds body landmarks.
   I use the nose, ears, shoulders and hips.
2. **Features** a front-facing camera can see: the head sinks toward the shoulders, the
   head looks bigger as it comes forward, the shoulders tilt, and so on. They're measured
   in shoulder widths so sitting closer or further away doesn't matter.
3. **Personal calibration:** sit up straight for 10 seconds when the app starts. After
   that it judges *changes from your own* upright posture, because necks and shoulders
   differ between people.
4. **Classifier:** multinomial logistic regression, written from scratch in numpy.
5. **Coach logic:** decides *when* a nudge is worth it.

## Results

The classifier and coach are evaluated on simulated people and study sessions with known
ground truth (see "Being honest" below).

**Per-frame accuracy on 100 new simulated people:**

| Model | Accuracy |
|---|---|
| Logistic regression, raw features (no calibration) | 88.5% |
| Hand-tuned threshold rule, calibrated | 93.8% |
| **Logistic regression, calibrated** | **96.8%** |

**Nudges over 10 hours of simulated study sessions:**

| Policy | Slouch episodes caught | False nudges per hour | Median delay |
|---|---|---|---|
| Nudge on every bad frame | 89% | 19.8 | 52 s |
| **Coach (smoothed, 30 s hold)** | **100%** | **0.0** | 34 s |
| Coach (smoothed, 15 s hold) | 100% | 4.6 | 19 s |

Nudging on every bad frame is both annoying (about 20 false alarms an hour) *and* worse
at catching real slouching, because the cool-down gets used up on false alarms. The
30-second hold trades about 15 seconds of delay for zero false alarms.

**Being honest about the data:** there's no public dataset of people slouching at desks
with labels, so the classifier and coach are trained and scored on a simulated seated
person, with randomised body proportions, seat position, noise, head turns and
lean-ins. The live app uses a real pretrained pose model. I checked that it loads and runs
here, but I couldn't test it on a real person from this machine. Real-world accuracy needs
recorded sessions with labels, which is the next step.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python evaluate.py         # trains the classifier and prints the tables above
python demo.py             # regenerates media/session.gif

python coach_live.py       # live webcam (downloads the ~6 MB pose model on first run)
```

## Design choices

- **Use a pretrained pose model, and learn only what's specific.** Finding body landmarks
  takes a big network trained on huge datasets, so I reuse MediaPipe's. Deciding whether
  *your* posture is bad from 7 points is a small problem, so a small, explainable model fits.
- **Scale-invariant features.** Dividing by shoulder width means moving closer to the
  screen doesn't look like a posture change. There's a test for this.
- **Personal calibration** lifted accuracy from 88.5% to 96.8%. A person with a short neck
  sitting up straight can look like a person with a long neck slouching.
- **Feature engineering for a linear model.** Leaning left and leaning right are both bad,
  but a linear model can't express "too far either way" from one signed number. Adding
  `|shoulder_tilt|` and `|head_offset|` fixed that.
- **Logistic regression from scratch.** With 8 features, it's accurate, instant and fully
  interpretable. The learned weights say a lower head (`neck_height −1.96`,
  `ear_height −2.23`) and a bigger-looking head (`head_size +0.51`) mean slouching.
- **The coach is a product decision, not just a model.** EMA smoothing, hysteresis
  (on at 0.7, off at 0.4), a hold time and a cool-down turn a flickery per-frame classifier
  into something you'd actually keep running.
- **2 analyses per second.** Posture changes slowly. Running pose estimation at 30 fps
  would just drain the battery.
- **Privacy by design.** Frames are processed in memory and dropped. Nothing is recorded.

## Limitations and next steps

- Record and label real sessions (with consent) to measure real accuracy, then fine-tune.
- A side camera sees slouching much better, as neck angle. Support both views.
- Desktop notifications instead of a terminal bell, and a daily posture summary.
- Glasses, hoods and long hair can hide the ears. Fall back to nose-only features.

## Acknowledgements

Pose estimation uses Google's
[MediaPipe](https://developers.google.com/mediapipe) Pose Landmarker.

## License

MIT
