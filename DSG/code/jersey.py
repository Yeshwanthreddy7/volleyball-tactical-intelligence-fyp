"""Jersey numbers -> persistent player identity for the DSG.

1. Read: every `step` frames, each tracked player OF OUR TEAM (near side) whose
   shoulders and hips are visible gets a torso crop (shoulders to hips, from the
   pose keypoints), upscaled 4x and read by EasyOCR restricted to digits. A
   reading is kept when it is a number 1-99 without a leading zero and the OCR
   confidence is >= 0.4. Our team shows its back to the camera, so the numbers
   are large. The opponent is not read: it is not the team being coached.
2. Split tracks: the tracker sometimes hands one track ID from one player to
   another when they cross. A track is cut where two readings in a row (within
   3 s) agree on a different number than the one it carried so far.
3. Roster: per team, numbers that were read on enough frames (>= MIN_SUPPORT
   readings and from at least one track piece with 2+ agreeing readings) form
   the roster (<= 8 per team: six on court plus libero / substitutes). Other
   readings are OCR noise and are dropped.
4. Fill: a track piece with no reading of its own takes the number of the
   piece it was stitched to (same player re-acquired after an occlusion,
   player_analytics.stitch), unless that number is on another visible
   track at the same time.

Result: {(frame, track_id): jersey number}. The DSG uses the jersey as the
node's identity ("#19"); a player whose number was never read keeps a
"T<track id>" label and is shown in grey.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

MIN_CONF = 0.4
MIN_SUPPORT = 4
MIN_SHARE = 0.03
SWITCH_GAP_S = 3.0
MAX_ROSTER = 8


def torso_crop(img, kp, pad=0.12):
    if kp is None or not all(kp[i, 2] > 0.5 for i in (5, 6, 11, 12)):
        return None
    pts = kp[[5, 6, 11, 12], :2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    if w < 14 or h < 20:
        return None
    x0, x1 = int(max(0, x0 - pad * w)), int(min(img.shape[1], x1 + pad * w))
    y0, y1 = int(max(0, y0 - pad * h)), int(min(img.shape[0], y1 + 0.05 * h))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def read_numbers(video, start, frames, players, step, log=print, teams=None):
    """OCR pass. Returns list of (frame, track_id, team, number, conf).
    `teams`: only read players of these teams (None = all)."""
    import easyocr
    import torch
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    team_of = {}
    for fi, plist in enumerate(players):
        for q in plist:
            if q["id"] >= 0 and (teams is None or q["team"] in teams):
                team_of[(fi, q["id"])] = q["team"]
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    n = len(frames)
    for fi in range(n):
        ok = cap.grab()
        if not ok:
            break
        if fi % step:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        for p in frames[fi]["people"]:
            team = team_of.get((fi, p["id"]))
            if team is None:
                continue
            crop = torso_crop(img, p["kp"])
            if crop is None:
                continue
            for _, txt, conf in reader.readtext(crop, allowlist="0123456789", detail=1):
                if 1 <= len(txt) <= 2 and not txt.startswith("0") and conf >= MIN_CONF:
                    out.append((fi, int(p["id"]), int(team), int(txt), float(conf)))
        if fi % (step * 300) == 0:
            log(f"  jersey OCR {fi}/{n}  readings {len(out)}")
    cap.release()
    return out


def read_targets(video, start, frames, targets, team, log=print):
    """Targeted OCR: read only the given (frame, track_id) players, every frame.
    Used for actors of actions whose number the sparse pass did not read."""
    if not targets:
        return []
    import easyocr
    import torch
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    by_frame = defaultdict(set)
    for fi, tid in targets:
        by_frame[fi].add(tid)
    cap = cv2.VideoCapture(str(video))
    out = []
    for fi in sorted(by_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + fi)
        ok, img = cap.read()
        if not ok:
            continue
        for p in frames[fi]["people"]:
            if p["id"] not in by_frame[fi]:
                continue
            crop = torso_crop(img, p["kp"])
            if crop is None:
                continue
            for _, txt, conf in reader.readtext(crop, allowlist="0123456789", detail=1):
                if 1 <= len(txt) <= 2 and not txt.startswith("0") and conf >= MIN_CONF:
                    out.append((fi, int(p["id"]), int(team), int(txt), float(conf)))
    cap.release()
    log(f"  targeted jersey OCR: {len(by_frame)} frames, {len(out)} readings")
    return out


def split_tracks(readings, fps):
    """Cut tracks where the number changes. Returns pieces:
    list of dict(track, team, a, b, number, support) with a/b frame bounds of the
    readings that define the piece (the piece is later extended to the track)."""
    by_track = defaultdict(list)
    for fi, tid, team, num, conf in readings:
        by_track[tid].append((fi, num, conf, team))
    pieces = []
    gap = SWITCH_GAP_S * fps
    for tid, rs in by_track.items():
        rs.sort()
        team = Counter(r[3] for r in rs).most_common(1)[0][0]
        cur = [rs[0]]
        for k in range(1, len(rs)):
            r = rs[k]
            cur_num = Counter(x[1] for x in cur).most_common(1)[0][0]
            nxt = rs[k + 1] if k + 1 < len(rs) else None
            switch = (r[1] != cur_num and nxt is not None and nxt[1] == r[1]
                      and nxt[0] - r[0] <= gap and sum(x[1] == cur_num for x in cur) >= 2)
            if switch:
                pieces.append(_piece(tid, team, cur))
                cur = [r]
            else:
                cur.append(r)
        pieces.append(_piece(tid, team, cur))
    return pieces


def _piece(tid, team, rs):
    c = Counter(x[1] for x in rs)
    num, sup = c.most_common(1)[0]
    w = sum(x[2] for x in rs if x[1] == num)
    return dict(track=tid, team=team, a=rs[0][0], b=rs[-1][0], number=num, support=sup,
                weight=w, agree=sup / len(rs))


def roster(pieces):
    """Per team: the numbers that are real players."""
    out = {}
    for team in {p["team"] for p in pieces}:
        tot = Counter()
        solid = set()
        for p in pieces:
            if p["team"] == team:
                tot[p["number"]] += p["support"]
                if p["support"] >= 2 and p["agree"] >= 0.6:
                    solid.add(p["number"])
        # a real player is read often: at least MIN_SHARE of the team's readings
        floor = max(MIN_SUPPORT, MIN_SHARE * sum(tot.values()))
        keep = [n for n, s in tot.most_common() if s >= floor and n in solid][:MAX_ROSTER]
        out[team] = sorted(keep)
    return out


def assign(players, pieces, rost, alias, fps):
    """{(frame, track_id): number}. `alias` maps track id -> stitched player id."""
    track_frames = defaultdict(list)
    for fi, plist in enumerate(players):
        for q in plist:
            if q["id"] >= 0:
                track_frames[q["id"]].append(fi)
    # per track: pieces in time order, boundaries at the midpoint between pieces
    by_track = defaultdict(list)
    for p in pieces:
        if p["number"] in rost.get(p["team"], []):
            by_track[p["track"]].append(p)
    label = {}
    for tid, fr in track_frames.items():
        ps = sorted(by_track.get(tid, []), key=lambda p: p["a"])
        if not ps:
            continue
        cuts = [(ps[k]["b"] + ps[k + 1]["a"]) / 2 for k in range(len(ps) - 1)]
        for fi in fr:
            k = int(np.searchsorted(cuts, fi))
            label[(fi, tid)] = ps[k]["number"]
    # fill unread tracks through the stitched chain (same player after an occlusion)
    chain_num = defaultdict(Counter)
    for (fi, tid), num in label.items():
        if tid in alias:
            chain_num[alias[tid]][num] += 1
    for tid, fr in track_frames.items():
        if tid in by_track or tid not in alias or not chain_num[alias[tid]]:
            continue
        num = chain_num[alias[tid]].most_common(1)[0][0]
        for fi in fr:
            label[(fi, tid)] = num
    # one number per frame per team: on a clash keep the track with more support
    support = Counter()
    for p in pieces:
        support[p["track"]] += p["support"]
    per_frame = defaultdict(list)
    team_of = {}
    for fi, plist in enumerate(players):
        for q in plist:
            team_of[(fi, q["id"])] = q["team"]
    for (fi, tid), num in label.items():
        per_frame[(fi, team_of.get((fi, tid)), num)].append(tid)
    for (fi, team, num), tids in per_frame.items():
        if len(tids) > 1:
            keep = max(tids, key=lambda t: support[t])
            for t in tids:
                if t != keep:
                    label.pop((fi, t), None)
    return label


def save(path, readings, pieces, rost, label):
    Path(path).write_text(json.dumps(dict(
        n_readings=len(readings), roster={str(k): v for k, v in rost.items()},
        pieces=pieces, labels=[[int(f), int(t), int(n)] for (f, t), n in sorted(label.items())],
        readings=[list(r) for r in readings]), indent=0))


def load_readings(path):
    """Raw OCR readings saved by `save` (identity is rebuilt from them, so rule
    changes do not need a new OCR pass)."""
    return [tuple(r) for r in json.loads(Path(path).read_text())["readings"]]
