# Head Motion Lab

A webcam experiment in distinguishing a nod, a shake and a glance to the side using two Hidden Markov Models.

![Sample shake with the yaw trace and the two model scores](sample.png)

The most useful test is **One-way turn**. The shake model scores higher than the nod model, but the interface still shows **No reversal**. A person looking at a second screen should be able to turn their head without the app counting a shake.

[Watch the 26-second demo on LinkedIn](https://www.linkedin.com/posts/anas-ali-tayyab_computervision-python-hiddenmarkovmodels-ugcPost-7543848438539444224-JxUn/)

## Run locally

Use Python 3.10 or newer and a recent Chrome or Edge browser. The Python code uses the standard library. The face tracker and its WebAssembly files are included for offline use. Leave `mediapipe.zip` next to `start.py`. The server reads the camera assets directly from that archive.

```bash
python start.py
```

On Windows, you can also double-click `RUN_WINDOWS.bat`. Keep the terminal open. If the browser doesn't launch, open the loopback address printed in the terminal. Press Ctrl+C when finished.

- **Without a camera** — Click Nod, Shake, One-way turn or Still. The illustrated head and the plot follow the same synthetic angles that go to the Python classifier. Sample tests leave the live counters unchanged.
- **With a camera** — Click Start camera. Allow access and look forward for a moment. Make one clear gesture, return to centre and pause between gestures. Recenter if the camera moves. The tracker pauses when it loses the face or sees multiple faces.
- **Optional training** — Record three nods and three shakes. The app checks the movement before accepting each trial. Train & save adds the trials to the starter sequences and retrains both models. Use fresh gestures for testing.

## From an angle to a decision

1. MediaPipe estimates a face rotation matrix in the browser. The app measures pitch and yaw relative to a neutral pose.
2. Python resamples the angle sequence at 15 Hz, smooths it and assigns one of six symbols to each change in direction.
3. Separate three-state models for nod and shake learn from starter trajectories using Baum–Welch. The scaled forward algorithm returns an average log-likelihood for each model. Higher is a better fit.
4. A reversal check, a minimum score and a separation threshold filter weak or ambiguous motion. Live detection uses a short cooldown to reduce double counts.

The nod and shake labels describe motion. A motion alone cannot tell us what someone means. Rapid camera motion, poor lighting, extreme angles and partial occlusion can reduce reliability. Synthetic test results do not measure accuracy on people.

## Local data

Frames stay in the browser. Only timing and angles go to a Python server bound to 127.0.0.1. The session timeline is held in memory. Personal training saves numeric trials to `~/HeadGesturesHMM-data/motions.csv`. Delete samples removes the saved file and restores the starter models. Exported copies stay wherever you saved them.

## Checks

```bash
python start.py --check
python -m unittest discover -v
```

Tests cover likelihoods, training, changes in speed, ambiguous motion, sample gestures and CSV persistence. See [third-party notices](THIRD_PARTY.md) for the bundled MediaPipe components.

Anas Ali Tayyab · Digital Image Processing · The Islamia University of Bahawalpur
