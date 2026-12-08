"""Detections for every labelled clip VIDEO, for the full Dynamic Scene Graph.

The 948 training CSVs only hold our six players and the ball, so the first DSG
model could not use opponents, boxes (jumps) or possession by reach. This pass
runs the same detectors as the website (YOLO11m-pose + BoT-SORT, the volleyball
ball model, imgsz 1280) on every clip in fyp/dataset/:

  fyp/dataset/<Class>/<video>_clip_<n>.mp4          971 labelled clips (30 frames, 30 fps)
  fyp/dataset/ACTIONS_videos/<Class>/<vpN>_clip_<n>.mp4   3 extra clips (41 frames, 25 fps)

Output: DSG/results/clip_detections.pkl = {clip_key: dict(video, label, fps, W, H,
frames=[{people, balls}])}. Resumable: clips already in the file are skipped.

  python DSG/code/extract_clips.py
"""
from __future__ import annotations

import logging
import pickle
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DSG = HERE.parent
ROOT = DSG.parent
DATA = ROOT / "fyp" / "dataset"
OUT = DSG / "results" / "clip_detections.pkl"
CLASSES = ["Coordinated_Attack", "Coordinated_Defense", "Delayed_Support", "Spacing_Breakdown"]
VP_ALIAS = {"vp7": "videoplayback (7)", "vp8": "videoplayback (8)", "vp9": "videoplayback (9)"}


def list_clips():
    out = []
    for c in CLASSES:
        for p in sorted((DATA / c).glob("*.mp4")):
            out.append((f"{c}/{p.name}", p, c, re.sub(r"_clip_?\d+$", "", p.stem)))
        for p in sorted((DATA / "ACTIONS_videos" / c).glob("*.mp4")) if (DATA / "ACTIONS_videos" / c).exists() else []:
            v = re.sub(r"_clip_?\d+$", "", p.stem)
            out.append((f"ACTIONS/{c}/{p.name}", p, c, VP_ALIAS.get(v, v)))
    return out


def main():
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel(logging.ERROR)
    pose = YOLO(str(ROOT / "OUTPUTS" / "yolo11m-pose.pt"))
    ballm = YOLO(str(ROOT / "fyp" / "volleyball_best.pt"))
    ball_id = next(i for i, n in ballm.names.items() if "ball" in n.lower())
    done = pickle.loads(OUT.read_bytes()) if OUT.exists() else {}
    clips = list_clips()
    todo = [c for c in clips if c[0] not in done]
    print(f"{len(clips)} clips, {len(todo)} to do", flush=True)
    t0 = time.time()
    for k, (key, path, label, video) in enumerate(todo, 1):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W, H = int(cap.get(3)), int(cap.get(4))
        frames = []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # a new tracker for every clip (persist=False on the first frame)
            r = pose.track(frame, persist=i > 0, tracker="botsort.yaml", imgsz=1280, conf=0.25,
                           classes=[0], verbose=False)[0]
            people = []
            if r.boxes is not None and len(r.boxes):
                ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else -np.ones(len(r.boxes), int)
                xyxy, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
                for j in range(len(xyxy)):
                    people.append(dict(id=int(ids[j]), box=xyxy[j].astype(np.float32), conf=float(conf[j]),
                                       kp=kp[j].astype(np.float32) if kp is not None else None))
            b = ballm.predict(frame, imgsz=1280, conf=0.10, classes=[ball_id], verbose=False)[0]
            balls = [(float((x[0] + x[2]) / 2), float((x[1] + x[3]) / 2), float(x[2] - x[0]), float(c))
                     for x, c in zip(b.boxes.xyxy.cpu().numpy(), b.boxes.conf.cpu().numpy())] if len(b.boxes) else []
            frames.append(dict(people=people, balls=balls))
            i += 1
        cap.release()
        done[key] = dict(video=video, label=label, fps=fps, W=W, H=H, frames=frames)
        if k % 25 == 0 or k == len(todo):
            OUT.write_bytes(pickle.dumps(done))
            el = time.time() - t0
            print(f"  {k}/{len(todo)} clips  {el / 60:.1f} min  ~{el / k * (len(todo) - k) / 60:.0f} min left",
                  flush=True)
    OUT.write_bytes(pickle.dumps(done))
    print(f"saved {len(done)} clips -> {OUT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
