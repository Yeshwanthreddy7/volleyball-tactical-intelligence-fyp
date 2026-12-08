"""Full Dynamic Scene Graph embedding: our team + opponents + ball + net.

The base embedding (dsg_core.embed_sequence, 32 numbers per frame) only uses
our six players and the ball, because that is all the training CSVs hold. When
the detections themselves are available (the clip videos re-detected by
extract_clips.py, or a whole video in dsg_video.py), the graph also has the
opponents, player boxes (so jumps can be seen) and possession by reach. This
module adds those as EXTRA features, built exactly the same way for training
clips and for videos:

  opp_n, opp_cx, opp_cy, opp_spread_x   opponent formation
  n_mark                                MARK edges (attacker vs blocker across the net)
  n_at_net_us, n_at_net_opp             AT_NET edges per team
  n_jump_us, n_jump_opp                 JUMP_AT_NET edges per team
  possession                            +1 our player has the ball, -1 opponent, 0 nobody
  min_cross_net_m                       closest pair of opponents across the net
  ev_possession_flip                    possession changed team (event)
  ev_mark_birth                         new MARK edges this frame (event)
"""
from __future__ import annotations

import numpy as np

import bicausal_render as bc
import dsg_core as dc

US, OPP = bc.NEAR, bc.FAR
EXTRA = ["opp_n", "opp_cx", "opp_cy", "opp_spread_x", "n_mark", "n_at_net_us", "n_at_net_opp",
         "n_jump_us", "n_jump_opp", "possession", "min_cross_net_m", "ev_possession_flip", "ev_mark_birth"]
FEATURES = dc.FEATURES + EXTRA
N_FULL = len(FEATURES)


def _team(plist, team, in_half):
    return [q for q in plist if q["team"] == team and in_half(q, team)][:6]


def full_sequence(players, ball, W, H, fps, air, in_half):
    """players: per-frame bc player lists (teams set, clamp_over_net applied)
    ball: (T, 2) pixel ball positions (NaN = none); air: {(frame, track)} airborne.
    Returns (T, N_FULL) float32."""
    T = len(players)
    P = np.full((T, 6, 2), np.nan)
    feet = np.full((T, 6, 2), np.nan)
    for fi, plist in enumerate(players):
        tq = sorted((q for q in plist if q["team"] == US), key=lambda q: q["id"])[:6]
        for k, q in enumerate(tq):
            P[fi, k] = q["court"]
            feet[fi, k] = np.asarray(q["feet"]) / np.array([W, H])
    base = dc.embed_sequence(P, np.asarray(ball, float) / np.array([W, H]), feet, fps)
    X = np.zeros((T, len(EXTRA)), np.float32)
    prev_pos, prev_marks = 0, set()
    for fi, plist in enumerate(players):
        us, op = _team(plist, US, in_half), _team(plist, OPP, in_half)
        x = X[fi]
        if op:
            Q = np.array([q["court"] for q in op], float)
            x[0], x[1], x[2], x[3] = len(op) / 6.0, Q[:, 0].mean() / 9.0, (9 - Q[:, 1].mean()) / 9.0, Q[:, 0].std()
        U = np.array([q["court"] for q in us], float).reshape(-1, 2)
        O = np.array([q["court"] for q in op], float).reshape(-1, 2)
        marks = {(us[i]["id"], op[j]["id"]) for i, j, *_ in dc.mark_edges(U, O)}
        x[4] = len(marks)
        x[5] = sum(dc.at_net(q["court"]) for q in us)
        x[6] = sum(dc.at_net(q["court"]) for q in op)
        x[7] = sum(dc.at_net(q["court"]) and (fi, q["id"]) in air for q in us)
        x[8] = sum(dc.at_net(q["court"]) and (fi, q["id"]) in air for q in op)
        pos = 0
        b = ball[fi]
        if not np.isnan(b[0]):
            best = bc.nearest_player(us + op, *b)
            if best is not None:
                pos = 1 if best[1]["team"] == US else -1
        x[9] = pos
        if len(U) and len(O):
            x[10] = float(np.min(np.linalg.norm(U[:, None] - O[None], axis=-1)))
        x[11] = float(pos != 0 and prev_pos != 0 and pos != prev_pos)
        x[12] = len(marks - prev_marks)
        if pos:
            prev_pos = pos
        prev_marks = marks
    return np.concatenate([base, X], 1).astype(np.float32)
