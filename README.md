# posture-coach

Back in high school, you could always catch me slouching, to the point where my mom almost got me a neck brace. So I built this instead.

It watches you through the webcam and gives you a nudge when you've been slouching or leaning for a while. It tries not to bug you every time you look at your phone. Everything runs locally and no video is saved.

![session](media/session.gif)

This is a simulated 20 minute session. Grey is when posture was actually bad, blue is the smoothed score, and red lines are nudges.

## How it works

1. MediaPipe Pose (Google's pretrained model) finds body landmarks. I use the nose, ears, shoulders and hips.
2. I turn those into features like how far the head has dropped toward the shoulders and how big the head looks (it gets bigger when you lean forward). Everything is divided by shoulder width so it doesn't matter how far you sit from the camera.
3. You sit up straight for the first 10 seconds and it saves that as your baseline. After that it looks at changes from your own posture.
4. Logistic regression (written from scratch in numpy) classifies good / slouch / lean.
5. The coach part smooths the score, waits for 30 seconds of bad posture before nudging, and then waits 2 minutes before it can nudge again.

## Results

I couldn't find a dataset of people slouching at desks, and I was too lazy to take a 100 pictures of me slouching (lol) so I trained and tested on a simulated person with random body proportions, noise, head turns, etc. I checked that the MediaPipe part loads and runs, but I haven't been able to test the live webcam mode on a real person yet.

Accuracy per frame on 100 new simulated people:
- logistic regression without calibration: 88.5%
- a threshold rule I tuned by hand: 93.8%
- logistic regression with calibration: 96.8%

Over 10 hours of simulated sessions:

| policy | slouch episodes caught | false nudges / hour | median delay |
|---|---|---|---|
| nudge on every bad frame | 89% | 19.8 | 52 s |
| smoothed, 30 s hold | 100% | 0 | 34 s |
| smoothed, 15 s hold | 100% | 4.6 | 19 s |

One interesting thing: leaning left and leaning right are both bad, but a linear model can't learn that from one signed number. Adding absolute values of the sideways features fixed it.

## Running it

```
pip install -r requirements.txt
python -m pytest
python evaluate.py       # trains the classifier and prints results
python demo.py
python coach_live.py     # live webcam, downloads the ~6 MB pose model the first time
```

## To do

- Record real sessions and test on those
- A side camera would see slouching better (neck angle)
- Desktop notifications instead of the terminal bell

Pose estimation uses Google's [MediaPipe](https://developers.google.com/mediapipe) Pose Landmarker.
