# Cube Solve Reconstruct

A machine-learning and cube-tracking project for **reconstructing Rubik's Cube (CFOP) solves from video**.

You record a solve, type the scramble and the moves you did, and the app does the tedious part. It
tracks the cube through the video and **auto-times every turn**, finding the frame where each move
happens. From that it gives you a timed reconstruction with splits, TPS and a 3D replay.

> **A reconstruction tool, not an auto-reconstructor.** The app does not yet reliably work out *which*
> moves you did from the video alone. You supply the move list; the models handle tracking and timing,
> and the app flags the turns it is least sure about so you can check them.

Status: **on hold** (personal project). Built for one person, one camera angle and one cube; it is not a
general-purpose product.

## What it does

1. **Cube tracking.** A YOLO11n box detector, fine-tuned on hand-drawn boxes, finds the cube in every
   frame. A smoothed track gives a steady, cube-centred crop.
2. **Turn model.** It is trained on hand-labelled turns. It scores each frame for "is a turn happening"
   and "which move is it".
   - Inputs: frozen ImageNet ResNet-18 features of the colour crop, plus a grid of optical flow
     (Farneback) inside the crop.
   - A small temporal network looks at a 9-frame window.
   - Training adds mirror and time-reversal augmentation.
3. **Auto-timing.** Given your typed move list, the app splits the video into segments, one per move in
   order with pauses allowed in between. A Viterbi search picks the split that best matches the turn
   model's frame scores. Since the order is known, the model doesn't have to recognise each move perfectly.
4. **Reconstruction.** The timed moves are replayed on a virtual cube from the scramble. This gives splits
   (cross / F2L / OLL / PLL), TPS and an animated 3D replay (cubing.js).
5. **Labelling tools.** These cover:
   - a box labeller;
   - a turn labeller with a "re-time" mode (press a key as each turn starts);
   - a visual test page for the box detector;
   - undo and "least sure" highlighting after auto-timing.

## Results so far (7 labelled solves, 585 timed turns)

| Component | Result |
| --- | --- |
| Box detector | cube found in 99.4–100% of frames; box overlap (IoU) 0.81–0.88 with hand-drawn boxes on unseen solves |
| Auto-timing | **79%** of turns within 4 frames of the hand-labelled frame (60% within 2) on held-out solves |
| Move recognition (no move list) | ~60% of detected turns classified correctly on held-out solves: not good enough to reconstruct alone |

Recognition is clearly limited by the amount of data: accuracy kept climbing with each solve added.

One finding along the way: iPhone videos have a **variable frame rate**. Frame numbers based on browser
playback time drifted by up to 22 frames from OpenCV's decoded frame indices. Converting through each
frame's timestamp fixed this, and the move accuracy on unseen solves roughly doubled (31% → 60%).

## Stack

- **Backend:** Python 3.12, FastAPI, OpenCV, Ultralytics YOLO, PyTorch / torchvision (`backend/`)
- **Frontend:** plain HTML/JS served by the backend, cubing.js for the 3D cube (`frontend/`)
- **Not in this repo:** videos, labels, caches (`data/`) and trained weights (`models/`). These are personal
  data or large files; the models are retrained locally from your own labels.

## Run (Windows)

```powershell
.\run.ps1      # first run creates backend\.venv (Python 3.12) and installs requirements
```

Open http://localhost:8000. `run.ps1` listens on all interfaces so a phone on the same Wi-Fi can reach it.
Change `--host` to `127.0.0.1` to keep it local.

Tests: `cd backend; .\.venv\Scripts\python -m pytest -q`

## Workflow

1. **Record:** 1080p at 50+ fps, under 200 MB.
   - On iPhone: Camera → Formats → **Most Compatible** (H.264).
   - Fixed first-person angle, even lighting.
2. **Upload** the video with its scramble.
3. **Train the box detector.** Draw boxes on some frames (the **Label** page), then train from the
   **Model** page. Check it on the **Test model** page.
4. **Label turns.** On the **Label turns** page, type the move list (it must end solved), then click
   **Auto-time turns**. Check the turns ringed in orange first.
5. **Retrain the turn model** as labelled solves pile up:

   ```powershell
   cd backend
   .\.venv\Scripts\python build_turncache.py
   .\.venv\Scripts\python train_turns_feat.py --all --offset 2 --jitter 0   # -> models/turns_feat.pt
   ```

   `train_turns_feat.py --test` / `--cv` evaluate on held-out solves; `autotime_eval.py` measures timing
   accuracy; `turn_learning_curve.py` shows accuracy against the number of training solves.

## Repository layout

```
backend/
  app/
    main.py        FastAPI routes
    video.py       frame decoding
    detect.py      box detector
    turndata.py    crops, flow, frame timestamps
    turnmodel.py   auto-timing
    cube.py, turns.py, ...
  train.py               box detector training
  train_turns*.py        turn model variants (feat = best)
  build_turncache.py, autotime_eval.py, turn_learning_curve.py
  tests/
frontend/
  index.html, style.css
  js/              solves, box labeller, turn labeller, model test page
run.ps1
```

## Ideas not built yet

- **Move proposals.** The model suggests the whole move list, and you only correct it.
- **Cube-logic repair.** The solve must end solved, and the last layer must be a real OLL/PLL case.
  Snapping to known algorithms would clean up misread moves.
- More labelled solves, then measuring whether move recognition gets good enough to skip typing.
