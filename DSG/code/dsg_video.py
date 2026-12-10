"""Dynamic Scene Graph for a whole analysed video: analysis, player-action report, render.

Stage 1 (analyse, cached in DSG/outputs/<slug>/<slug>_dsg_state.pkl):
  * players, ball, ball touches and touch actions (SERVE / RECEPTION / SET /
    SPIKE / BLOCK / DIG / PASS / FREE BALL) from OUTPUTS/bicausal_render
  * jersey numbers -> persistent node identity (jersey.py)
  * per frame the DSG: nodes (our players, opponents, ball, net) in court metres,
    typed edges by rule (dsg_core.EDGE_RULES)
  * JUMP_AT_NET from the feet leaving the floor next to the net
  * team tactic per frame from the DSG temporal model trained by
    train_dsg_lovo.py, with its temperature-calibrated probability
Stage 2 (outputs next to the state):
  * <slug>_player_actions.csv  time, jersey, team, action (who did what, when)
  * <slug>_dsg_report.txt      roster, per-player timeline, DSG statistics
  * <slug>_dsg_summary.json    the same for the website
  * <slug>_dsg_frames.jsonl.gz the graph of every frame (nodes + typed edges)
Stage 3 (--render): <slug>_dsg.mp4, every frame annotated with the graph and a
  side panel (top-down DSG in metres, tactic probabilities, action ticker).

Usage:
  python DSG/code/dsg_video.py --cache PAPER_OUTPUT/cache/cache_vp2.pkl --render
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import pickle
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DSG = HERE.parent
ROOT = DSG.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "OUTPUTS"))
sys.path.insert(0, str(ROOT / "NEW_OUTPUTS" / "code"))

import bicausal_render as bc                            # noqa: E402
import new_render as nr                                 # noqa: E402
import player_analytics as pa                           # noqa: E402
import dsg_core as dc                                   # noqa: E402
import jersey as jy                                     # noqa: E402

US, OPP = bc.NEAR, bc.FAR
TEAM_LABEL = {US: "us", OPP: "opponent"}
CLASSES = ["Coordinated Attack", "Coordinated Defense", "Delayed Support", "Spacing Breakdown"]
TACTIC_BGR = {"Coordinated Attack": (40, 110, 235), "Coordinated Defense": (150, 120, 20),
              "Delayed Support": (150, 60, 140), "Spacing Breakdown": (60, 60, 215)}
JUMP_LIFT = 0.12            # feet raised by this share of the body height = airborne
JUMP_WIN_S = 0.4


def fmt_t(s):
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


SERVE_ZONE_M = 3.5          # the server stands up to this far behind the end line


SIDE_MARGIN_M = 1.5         # players outside the sidelines still belong to the formation
NET_OVERSHOOT_M = 7.0     # a jumping player's feet project up to this far over the net


def _cut_off(q, W, H, m=3):
    """Someone cut by the image border outside the court lines (camera crew, bench)."""
    x0, y0, x1, y1 = q["box"]
    X, Y = q["court"]
    edge = x0 <= m or x1 >= W - m or y1 >= H - m
    return bool(edge and (Y > 18.0 or Y < 0.0 or X < 0.0 or X > 9.0))


def clamp_over_net(players):
    """A player in the air at the net projects past the net (the floor homography
    reads raised feet as 'further away'): a spiker's feet land at Y = 5.6 m in
    vp2. Nobody crosses the net, so a player who projects onto the other side is
    put back on the net line of their own side, by at most NET_OVERSHOOT_M."""
    for plist in players:
        for q in plist:
            X, Y = float(q["court"][0]), float(q["court"][1])
            if q["team"] == US and 9.0 - NET_OVERSHOOT_M <= Y < 9.0:
                q["court"] = np.array([X, 9.0], np.float32)
            elif q["team"] == OPP and 9.0 < Y <= 9.0 + NET_OVERSHOOT_M:
                q["court"] = np.array([X, 9.0], np.float32)


def in_half(q, team, m=nr.COURT_MARGIN_M):
    X, Y = q["court"]
    # players chase the ball past the sidelines; line judges stand at the corners, so the wider
    # side margin applies only between the attack line and 1 m before the end lines
    side = SIDE_MARGIN_M if (1.0 <= Y <= 17.0) else m
    if not (-side <= X <= 9 + side):
        return False
    return ((9 - NET_OVERSHOOT_M <= Y <= 18 + SERVE_ZONE_M) if team == US
            else (-SERVE_ZONE_M <= Y <= 9 + NET_OVERSHOOT_M))


# ---------------------------------------------------------------- analysis
def airborne_flags(players, fps, live):
    """{(frame, track)} where the player is in the air: in live play, the feet AND
    the head rise above their level just before and just after. Requiring the head
    too rejects the common false jump where the net or a team-mate hides the feet
    and the box bottom moves up."""
    series = defaultdict(dict)
    for fi, plist in enumerate(players):
        for q in plist:
            if q["id"] >= 0:
                x0, y0, x1, y1 = q["box"]
                series[q["id"]][fi] = (float(q["feet"][1]), float(q["head"][1]), float(y1 - y0))
    w = max(2, int(JUMP_WIN_S * fps))
    out = set()
    for tid, s in series.items():
        fr = sorted(s)
        idx = {f: k for k, f in enumerate(fr)}
        arr = np.array([s[f] for f in fr])
        for k, f in enumerate(fr):
            if not live[f]:
                continue
            past = [idx[g] for g in range(f - w, f) if g in idx]
            fut = [idx[g] for g in range(f + 1, f + w + 1) if g in idx]
            if len(past) < w // 2 or len(fut) < w // 2:
                continue
            h = arr[k, 2]
            lift = [min(arr[past, c].max(), arr[fut, c].max()) - arr[k, c] for c in (0, 1)]
            if lift[0] > JUMP_LIFT * h and lift[1] > 0.6 * JUMP_LIFT * h:
                out.add((f, tid))
    return out


def stitch_alias(players, cam_ok, fps):
    alias = {}
    for team in (US, OPP):
        trk = defaultdict(dict)
        for f, plist in enumerate(players):
            if not cam_ok[f]:
                continue
            for q in plist:
                if q["team"] == team and q["id"] >= 0 and in_half(q, team):
                    trk[q["id"]][f] = np.asarray(q["court"], np.float64)
        _, a = pa.stitch(trk, fps)
        alias.update(a)
    return alias


def dsg_tactic(players, ball, size, fps, live, log=print, air=frozenset()):
    """Per-frame tactic + calibrated probabilities from the deployed DSG model."""
    sys.path.insert(0, str(HERE))
    import train_dsg_lovo as tr
    n = len(players)
    meta_p = DSG / "models" / "dsg_model_meta.json"
    if not meta_p.exists():
        log("  no DSG model yet (run train_dsg_lovo.py) - tactic panel left empty")
        return np.full(n, -1), np.zeros((n, 4)), None
    meta = json.loads(meta_p.read_text())
    w, h = size
    T = n
    span = int(round(29 * fps / 30.0))
    stride = max(1, int(round(fps / 3)))
    starts = np.arange(0, n - span + 1, stride)
    seqs = []
    if meta.get("feature_set") == "full":
        # full graph (opponents, net, jumps, possession), built once over the video at its
        # own frame rate, then sampled like the training clips
        import dsg_full as df
        F = df.full_sequence(players, ball, w, h, fps, air, in_half)
        for s in starts:
            seqs.append(F[np.round(np.linspace(s, s + span - 1, 29)).astype(int)])
        X = np.stack(seqs) if seqs else np.zeros((0, 29, df.N_FULL))
    else:
        P = np.full((T, 6, 2), np.nan)
        feet = np.full((T, 6, 2), np.nan)
        for fi, plist in enumerate(players):
            tq = sorted((q for q in plist if q["team"] == US), key=lambda q: q["id"])[:6]
            for k, q in enumerate(tq):
                P[fi, k] = q["court"]
                feet[fi, k] = q["feet"] / np.array([w, h])
        bn = ball / np.array([w, h])
        for s in starts:
            idx = np.round(np.linspace(s, s + span - 1, 29)).astype(int)
            seqs.append(dc.embed_sequence(P[idx], bn[idx], feet[idx], 30.0))
        X = np.stack(seqs) if seqs else np.zeros((0, 29, dc.N_FEAT))
    arm = meta["arm"]
    if arm.endswith("_hgb"):
        import joblib
        b = joblib.load(DSG / "models" / "dsg_model.joblib")
        F = tr.pool_events(X) if arm == "events_hgb" else tr.pool_mean(X)
        logits = np.log(np.clip(b["model"].predict_proba(F), 1e-6, 1))
    else:
        import torch
        b = torch.load(DSG / "models" / "dsg_model.pt", weights_only=False)
        Xs = (X - b["mu"]) / b["sd"]
        ls = []
        for st in b["states"]:
            net = tr.make_net(arm, b["n_in"])
            net.load_state_dict(st)
            net.eval()
            ls.append(tr.net_logits(net, Xs))
        logits = np.mean(ls, 0)
    Pw = dc.softmax(logits, meta["temperature"])
    acc, cnt = np.zeros((n, 4)), np.zeros(n)
    for s, p in zip(starts, Pw):
        acc[s:s + span] += p
        cnt[s:s + span] += 1
    prob = np.where(cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], 0.0)
    sig = max(1.0, 0.25 * fps)
    k = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2)
    k /= k.sum()
    prob = np.stack([np.convolve(prob[:, c], k, "same") for c in range(4)], 1)
    lab = np.where(live & (cnt > 0), prob.argmax(1), -1)
    # minimum dwell 0.8 s: short runs take the stronger neighbour
    import team_tactics as tt
    min_len = int(0.8 * fps)
    changed = True
    while changed:
        changed = False
        runs = tt._runs(lab)
        for i, (a, b_, v) in enumerate(runs):
            if v >= 0 and b_ - a + 1 < min_len:
                nb = [runs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(runs) and runs[j][2] >= 0]
                lab[a:b_ + 1] = max(nb, key=lambda c: prob[a:b_ + 1, c].sum()) if nb else -1
                changed = True
                break
    return lab, prob, meta


def analyse(cache, out_dir, step=None, log=print):
    t0 = time.time()
    with open(cache, "rb") as f:
        data = pickle.load(f)
    frames, fps, start, video = data["frames"], data["fps"], data["start"], data["video"]
    n = len(frames)
    name = Path(video).name
    bc.set_court(name)
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(3)), int(cap.get(4))
    cap.release()
    bc.MAIN_W, bc.MAIN_H = W, H
    log(f"[{name}] {n} frames @ {fps:.2f} fps, {W}x{H}")
    players = bc.build_players(frames)
    clamp_over_net(players)
    ball, segs, _ = bc.build_ball(frames, players)
    touches = bc.find_touches(ball, segs, players)
    events = bc.label_touches(touches, fps)
    log(f"  touches {len(touches)}  actions {Counter(e['label'] for e in events).most_common()}")
    cam_ok = nr.camera_ok_mask(video, start, n)
    cam_ok = nr._fill_runs(nr._fill_runs(cam_ok, False, int(0.5 * fps)), True, int(0.5 * fps))
    live = nr.live_mask(n, fps, touches, ball, players, cam_ok)

    jpath = out_dir / f"{out_dir.name}_jersey.json"
    alias = stitch_alias(players, cam_ok, fps)
    if jpath.exists():
        readings = jy.load_readings(jpath)
        log(f"  jersey readings from {jpath.name}")
    else:
        # readings per second: 5 on a GPU; the CPU cloud server sets VTA_JERSEY_READS_PER_S lower
        rate = float(os.environ.get("VTA_JERSEY_READS_PER_S", "5"))
        step = step or max(1, int(round(fps / rate)))
        readings = jy.read_numbers(video, start, frames, players, step, log, teams=(US,))
    readings = [r for r in readings if r[2] == US]          # jersey identity: our team only
    pieces = jy.split_tracks(readings, fps)
    rost = jy.roster(pieces)
    label = jy.assign(players, pieces, rost, alias, fps)
    # every action of ours should carry a shirt number: read the unread actors densely
    # (every frame within 1 s of the touch) and rebuild the identity with those readings
    read_frames = {(r[0], r[1]) for r in readings}
    targets = set()
    for e in events:
        if e["team"] != US or e["actor_id"] < 0 or label.get((e["f"], e["actor_id"])) is not None:
            continue
        for f in range(max(0, e["f"] - int(fps)), min(n, e["f"] + int(fps) + 1)):
            if (f, e["actor_id"]) not in read_frames and any(q["id"] == e["actor_id"] for q in players[f]):
                targets.add((f, e["actor_id"]))
    extra = jy.read_targets(video, start, frames, targets, US, log)
    if extra:
        readings = readings + extra
        pieces = jy.split_tracks(readings, fps)
        rost = jy.roster(pieces)
        label = jy.assign(players, pieces, rost, alias, fps)
    jy.save(jpath, readings, pieces, rost, label)
    log(f"  roster {rost}  ({time.time() - t0:.0f}s)")
    del data, frames

    air = airborne_flags(players, fps, live)
    lab, prob, meta = dsg_tactic(players, ball, (W, H), fps, live, log, air)
    ball_draw = nr.continuous_ball(nr.ball_over_court(ball), cam_ok, int(nr.BALL_MAX_GAP_S * fps))

    # ---- per-frame graphs
    flows = []                       # BALL_FLOW: (from frame, to frame, actor a, actor b)
    by_rally = []
    for e in events:
        if by_rally and e["f"] - by_rally[-1]["f"] <= 4.0 * fps:
            flows.append((by_rally[-1]["f"], e["f"], by_rally[-1], e))
        by_rally.append(e)
    graphs = []
    edge_tot = Counter()
    jump_runs = defaultdict(list)
    for fi in range(n):
        g = dict(nodes=[], edges=[])
        if cam_ok[fi]:
            nodes = []
            for team in (US, OPP):
                tq = [q for q in players[fi] if q["team"] == team and in_half(q, team)
                      and not _cut_off(q, W, H)][:6]
                for k_, q in enumerate(tq):
                    num = label.get((fi, q["id"])) if team == US else None
                    node_id = (f"#{num}" if num is not None else f"T{q['id']}") if team == US else f"OPP{k_ + 1}"
                    nodes.append(dict(q=q, team=team, num=num, name=node_id, air=(fi, q["id"]) in air))
            g["nodes"] = nodes
            for team in (US, OPP):
                ids = [k for k, nd in enumerate(nodes) if nd["team"] == team]
                Q = np.array([nodes[k]["q"]["court"] for k in ids]).reshape(-1, 2)
                for i, j, typ, d in dc.team_edges(Q):
                    g["edges"].append((typ, ids[i], ids[j]))
            us = [k for k, nd in enumerate(nodes) if nd["team"] == US]
            op = [k for k, nd in enumerate(nodes) if nd["team"] == OPP]
            for i, j, typ, d in dc.mark_edges(np.array([nodes[k]["q"]["court"] for k in us]).reshape(-1, 2),
                                               np.array([nodes[k]["q"]["court"] for k in op]).reshape(-1, 2)):
                g["edges"].append((typ, us[i], op[j]))
            for k, nd in enumerate(nodes):
                if dc.at_net(nd["q"]["court"]):
                    typ = "JUMP_AT_NET" if nd["air"] else "AT_NET"
                    g["edges"].append((typ, k, "net"))
                    if nd["air"]:
                        jump_runs[(nd["team"], nd["q"]["id"])].append(fi)
            b = ball[fi]
            if not np.isnan(b[0]):
                best = bc.nearest_player([nd["q"] for nd in nodes], *b)
                if best is not None:
                    k = next(k for k, nd in enumerate(nodes) if nd["q"] is best[1])
                    g["edges"].append(("POSSESSION", "ball", k))
            for fa, fb, ea, eb in flows:
                if fa <= fi <= fb:
                    ka = _node_of(nodes, ea["actor_id"])
                    kb = _node_of(nodes, eb["actor_id"])
                    if ka is not None and kb is not None and ka != kb:
                        g["edges"].append(("BALL_FLOW", ka, kb))
            edge_tot.update(t for t, *_ in g["edges"])
        graphs.append(g)

    # ---- player actions (who, what, when)
    def who(fi, tid, team):
        num = label.get((fi, tid))
        # the actor's number at the touch; else the same track's number nearest in time (<= 2 s)
        for d in range(1, int(2 * fps) + 1):
            if num is not None:
                break
            num = label.get((fi - d, tid), label.get((fi + d, tid)))
        return (f"#{num}" if num is not None else (f"T{tid}" if tid >= 0 else "?")), num
    actions = []
    for e in events:
        if e["team"] != US:
            continue                                  # the timeline is about our players
        nm, num = who(e["f"], e["actor_id"], e["team"])
        actions.append(dict(frame=start + e["f"], f=e["f"], t=(start + e["f"]) / fps, team=e["team"],
                            player=nm, jersey=num, track_id=int(e["actor_id"]), action=e["label"],
                            source="ball touch + touch order"))
    touch_frames = defaultdict(list)
    for e in events:
        touch_frames[(e["team"], e["actor_id"])].append(e["f"])
    for (team, tid), fs in jump_runs.items():
        if team != US:
            continue
        fs.sort()
        runs, a = [], fs[0]
        for p, c in zip(fs, fs[1:] + [None]):
            if c is None or c - p > int(1.0 * fps):        # one jump = one action
                if p - a + 1 >= 3:
                    runs.append((a, p))
                a = c
        for a, b_ in runs:
            if any(abs(f - a) <= 0.6 * fps for f in touch_frames[(team, tid)]):
                continue                           # already reported as SPIKE / BLOCK / SET
            nm, num = who(a, tid, team)
            actions.append(dict(frame=start + a, f=a, t=(start + a) / fps, team=team, player=nm, jersey=num,
                                track_id=int(tid), action="JUMP AT NET", source="DSG edge JUMP_AT_NET"))
    actions.sort(key=lambda r: r["f"])

    expl, pstats, best, track_to_player = player_analysis(players, lab, fps, start, cam_ok, label)
    for a in actions:                      # the player's own ID next to the jersey
        pid = track_to_player.get(a["track_id"])
        a["player_id"] = pid
        a["player"] = f"Player #{pid}" if pid is not None else f"Track {a['track_id']}"
        a["text"] = action_sentence(a)
    state = dict(video=video, name=name, fps=fps, start=start, n=n, W=W, H=H, cam_ok=cam_ok, live=live,
                 ball=ball_draw, graphs=graphs, actions=actions, lab=lab, prob=prob, meta=meta,
                 roster=rost, edge_tot=edge_tot, events=events,
                 explanations=expl, player_stats=pstats, best_frames=best)
    log(f"  analysis done ({time.time() - t0:.0f}s)")
    return state


ACTION_VERB = {"SERVE": "served", "RECEPTION": "received the serve", "SET": "set the ball",
               "SPIKE": "spiked", "BLOCK": "blocked", "DIG": "dug the ball", "PASS": "passed the ball",
               "FREE BALL": "played a free ball", "JUMP AT NET": "jumped at the net"}


def action_sentence(a):
    """'Player with jersey #14 spiked (SPIKE) at 01:23.4'."""
    who = (f"Player with jersey #{a['jersey']}" if a["jersey"] is not None
           else f"{a['player']} (jersey number not read)")
    return f"{who} {ACTION_VERB.get(a['action'], a['action'].lower())} ({a['action']}) at {fmt_t(a['t'])}"


def player_analysis(players, lab, fps, start, cam_ok, label):
    """player_analytics (who made each tactic moment happen + per-player stats).

    Players keep their own player ID (the stitched tracker identity, "Player #7").
    The shirt number is a separate field: each player gets the jersey read most
    often on their tracks (None when never read), and the explanations name both
    ("Player #7 (jersey #19)").
    Returns (segment explanations, player stats, {id: (frame, box)}, {track id: player id})."""
    expl, stats, best = pa.analyse(players, lab, fps, start, US, cam_ok)
    votes = defaultdict(Counter)
    for (fi, tid), num in label.items():
        votes[tid][num] += 1
    jersey, track_to_player = {}, {}
    for st in stats:
        c = Counter()
        for tid in st["track_ids"]:
            c.update(votes.get(tid, {}))
            track_to_player[int(tid)] = int(st["id"])
        jersey[st["id"]] = int(c.most_common(1)[0][0]) if c else None
        st["jersey"] = jersey[st["id"]]
        st["label"] = f"#{st['id']}"

    def name(pid):
        j = jersey.get(pid)
        return f"#{pid} (jersey #{j})" if j is not None else f"#{pid}"
    import re
    for s in expl:
        s["why"] = re.sub(r"#(\d+)", lambda mt: name(int(mt.group(1))), s["why"])
    return expl, stats, best, track_to_player


def _node_of(nodes, tid):
    for k, nd in enumerate(nodes):
        if nd["q"]["id"] == tid:
            return k
    return None


# ---------------------------------------------------------------- outputs
def write_outputs(st, out_dir):
    slug = out_dir.name
    fps, start = st["fps"], st["start"]
    with open(out_dir / f"{slug}_player_actions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "seconds", "frame", "jersey", "player_id", "action", "description", "source"])
        for a in st["actions"]:
            w.writerow([fmt_t(a["t"]), f"{a['t']:.2f}", a["frame"], a["jersey"] if a["jersey"] is not None else "",
                        a.get("player_id") if a.get("player_id") is not None else "", a["action"],
                        a.get("text", ""), a["source"]])
    # tactic segments
    import team_tactics as tt
    segs = []
    for a, b, v in tt._runs(st["lab"]):
        if v >= 0:
            segs.append(dict(start_s=round((start + a) / fps, 2), end_s=round((start + b + 1) / fps, 2),
                             tactic=CLASSES[v], calibrated_probability=round(float(st["prob"][a:b + 1, v].mean()), 3)))
    per_player = defaultdict(lambda: dict(team=None, actions=Counter(), timeline=[]))
    for a in st["actions"]:
        key = f"Jersey #{a['jersey']}" if a["jersey"] is not None else f"{a['player']} (jersey not read)"
        p = per_player[(a["team"], key)]
        p["team"] = TEAM_LABEL[a["team"]]
        p["actions"][a["action"]] += 1
        p["timeline"].append([round(a["t"], 2), a["action"]])
    summary = dict(video=st["name"], fps=fps, analysed_s=[round(start / fps, 2), round((start + st["n"]) / fps, 2)],
                   roster={TEAM_LABEL[k]: v for k, v in st["roster"].items()},
                   edge_rules=dc.EDGE_RULES, edge_frames={k: int(v) for k, v in st["edge_tot"].items()},
                   tactic_model=st["meta"], tactic_segments=segs,
                   players=[dict(player=k[1], team=v["team"], actions=dict(v["actions"]), timeline=v["timeline"])
                            for k, v in sorted(per_player.items(), key=lambda kv: (kv[0][0] != US, kv[0][1]))])
    (out_dir / f"{slug}_dsg_summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / f"{slug}_dsg_report.txt").write_text(report_txt(st, summary), encoding="utf-8", newline="")
    with gzip.open(out_dir / f"{slug}_dsg_frames.jsonl.gz", "wt") as f:
        for fi, g in enumerate(st["graphs"]):
            f.write(json.dumps(dict(
                frame=start + fi, t=round((start + fi) / fps, 3),
                nodes=[dict(id=nd["name"], team=TEAM_LABEL[nd["team"]], x=round(float(nd["q"]["court"][0]), 2),
                            y=round(float(nd["q"]["court"][1]), 2), airborne=bool(nd["air"])) for nd in g["nodes"]]
                + ([dict(id="net", x=4.5, y=9.0)] if g["nodes"] else []),
                edges=[[t, _nid(g, a), _nid(g, b)] for t, a, b in g["edges"]],
                tactic=CLASSES[st["lab"][fi]] if st["lab"][fi] >= 0 else None)) + "\n")
    return summary


def _nid(g, k):
    return k if isinstance(k, str) else g["nodes"][k]["name"]


def report_txt(st, s):
    R, L_ = "=" * 78, "-" * 78
    out = [R, "OUR PLAYERS - WHO DID WHAT, AND WHEN (BY JERSEY NUMBER)".center(78), R,
           f"Video      : {s['video']}",
           f"Analysed   : {fmt_t(s['analysed_s'][0])} - {fmt_t(s['analysed_s'][1])} ({st['fps']:.2f} fps)",
           f"Our team   : near side (blue).  Jersey numbers read: {', '.join('#%d' % n for n in s['roster'].get('us', [])) or '-'}",
           "", "OUR PLAYER ACTION TIMELINE  (time = position in the original video)", L_,
           f"  {'TIME':<9}{'JERSEY':<8}{'ACTION':<13}WHAT HAPPENED", L_]
    for a in st["actions"]:
        j = f"#{a['jersey']}" if a["jersey"] is not None else "-"
        out.append(f"  {fmt_t(a['t']):<9}{j:<8}{a['action']:<13}{a.get('text', '')}")
    if not st["actions"]:
        out.append("  No player action was detected.")
    out += ["", "ACTIONS PER PLAYER", L_]
    for p in s["players"]:
        acts = ", ".join(f"{k} x{v}" for k, v in sorted(p["actions"].items(), key=lambda kv: -kv[1]))
        out.append(f"  {p['player']:<30} {acts}")
    out += ["", "TEAM TACTIC (DSG temporal model, calibrated probability)", L_]
    for g in s["tactic_segments"]:
        out.append(f"  {fmt_t(g['start_s'])} - {fmt_t(g['end_s'])}  {g['tactic']:<21} {g['calibrated_probability'] * 100:4.0f}%")
    if not s["tactic_segments"]:
        out.append("  (no DSG model or no live play)")
    out += ["", "GRAPH EDGES (frames in which each edge type appeared, summed over edges)", L_]
    for t in dc.EDGE_TYPES:
        out.append(f"  {t:<12}{s['edge_frames'].get(t, 0):>9}   {dc.EDGE_RULES[t]}")
    m = s["tactic_model"]
    out += ["", L_, "Notes",
            "  * Only our team (near side) is listed. JERSEY is the shirt number read from the",
            "    player's back (EasyOCR on the torso) at the moment of the action; Player #N is the",
            "    player's own ID in this analysis (the same as on the website's Players tab).",
            "    '-' in JERSEY = the number was not readable at that moment.",
            "  * Ball-touch actions come from sharp changes in the ball path next to a player plus",
            "    the volleyball touch order; JUMP AT NET comes from the DSG (feet off the floor at the net).",
            ]
    if m:
        out += [f"  * Tactic model: {m['arm']} over per-frame DSG embeddings, leave-one-video-out accuracy",
                f"    {m['lovo_accuracy'] * 100:.1f}% / macro-F1 {m['lovo_macro_f1']:.2f} on the training clips;",
                f"    probabilities temperature-scaled (T = {m['temperature']:.2f}, ECE {m['lovo_ece_calibrated']:.3f})."]
    out.append(R)
    return "\r\n".join(out) + "\r\n"


# ---------------------------------------------------------------- render
PANEL_W = 440
OUT_H = 720


def render(st, out_path, max_frames=0, log=print, pic_dir=None, style="clean"):
    """Annotated video. With `pic_dir`, also saves one picture per player
    (player_<id>.jpg, the frame where the player's box is largest).

    style "clean" (default, the website video): our team only, drawn on every
    frame of the normal camera view at the source resolution - the court box,
    a node at each of our players' feet, links between all our players, the
    ball with a line to each of our players, and a caption at the bottom with
    our team's tactic and the latest action of ours ("Player with jersey #14:
    SPIKE"). Nothing is drawn for the opponent.
    style "panel": the research view (both teams, typed edges, jersey tags,
    side panel with the top-down graph), 720 px high."""
    fps, start, W, H = st["fps"], st["start"], st["W"], st["H"]
    bc.set_court(st["name"])           # a state loaded from disk must not use the default court
    bc.MAIN_W, bc.MAIN_H = W, H
    clean = style == "clean"
    s = 1.0 if clean else OUT_H / H
    OW = int(round(W * s))
    OH = H if clean else OUT_H
    n = st["n"] if not max_frames else min(st["n"], max_frames)
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(out_path), (OW + (0 if clean else PANEL_W), OH), fps=fps, codec="libx264",
                                         quality=None, pix_fmt_out="yuv420p",
                                         output_params=["-crf", "20", "-preset", "veryfast"], macro_block_size=8)
    writer.send(None)
    cap = cv2.VideoCapture(st["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    net_l = bc.to_img(np.array([[0, 9.0], [9, 9.0], [4.5, 9.0]])) * s
    act_by_f = defaultdict(list)
    for a in st["actions"]:
        act_by_f[a["f"]].append(a)
    popups = []
    clean_view = CleanView(st) if clean else None
    shots = defaultdict(list)
    if pic_dir is not None:
        Path(pic_dir).mkdir(parents=True, exist_ok=True)
        for pid, (f, box) in st.get("best_frames", {}).items():
            shots[f].append((pid, box))
    t0 = time.time()
    for fi in range(n):
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame {start + fi}")
        if pic_dir is not None:
            for pid, (x0, y0, x1, y1) in shots.get(fi, ()):
                pad = 0.15 * (y1 - y0)
                crop = img[max(0, int(y0 - pad)):int(y1 + pad), max(0, int(x0 - pad)):int(x1 + pad)]
                if crop.size:
                    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * 220 / crop.shape[0])), 220))
                    cv2.imwrite(str(Path(pic_dir) / f"player_{pid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if s != 1:
            img = cv2.resize(img, (OW, OUT_H), interpolation=cv2.INTER_AREA)
        g = st["graphs"][fi]
        popups = [p for p in popups if fi - p["f"] <= int(1.5 * fps)] + act_by_f.get(fi, [])
        if clean:
            frame = clean_view.draw(img, fi, popups) if clean_view else img
        else:
            if st["cam_ok"][fi] and g["nodes"]:
                draw_graph(img, g, st["ball"][fi] * s, net_l, s, popups, fi)
            frame = np.hstack([img, draw_panel(st, fi, g)])
        writer.send(np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if fi % 1000 == 0:
            log(f"  render {fi}/{n} ({time.time() - t0:.0f}s)")
    writer.close()
    cap.release()
    chk = cv2.VideoCapture(str(out_path))
    got = int(chk.get(cv2.CAP_PROP_FRAME_COUNT))
    chk.release()
    if abs(got - n) > 2:
        raise RuntimeError(f"output has {got} frames, expected {n}")
    log(f"video -> {out_path} ({got} frames)")


CLEAN_BOX = (90, 200, 90)          # BGR: court box
CLEAN_NODE = (60, 200, 60)
CLEAN_LINK = (215, 150, 50)
CLEAN_BALL = (0, 215, 255)
NET_HEIGHT_M = 2.43
HOLD_S = 0.6                       # a player missed by the detector keeps the last position this long


class CleanView:
    """The website's video overlay: our team only, continuous through live play."""

    def __init__(self, st):
        self.st, self.fps = st, st["fps"]
        W, H = st["W"], st["H"]
        far = bc.to_img(np.array([[0, 0.0], [9, 0.0]]))
        near = bc.to_img(np.array([[0, 18.0], [9, 18.0]]))
        net = bc.to_img(np.array([[0, 9.0], [9, 9.0]]))
        px_per_m = abs(net[1, 0] - net[0, 0]) / 9.0          # court width at the net
        net_top = float(min(net[:, 1]) - NET_HEIGHT_M * px_per_m)
        xs = np.concatenate([far[:, 0], near[:, 0], net[:, 0]])
        self.box = (int(np.clip(xs.min(), 2, W - 3)), int(np.clip(min(net_top, far[:, 1].min()), 2, H - 3)),
                    int(np.clip(xs.max(), 2, W - 3)), int(np.clip(near[:, 1].max(), 2, H - 3)))
        self.held, self.prev = {}, {}
        self.scale = max(1.0, H / 720)

    def our_nodes(self, fi):
        """Our players' feet this frame; players missed for < HOLD_S keep their last place."""
        g = self.st["graphs"][fi]
        cur = {}
        for nd in g["nodes"]:
            if nd["team"] == US:
                cur[nd["q"]["id"]] = np.asarray(nd["q"]["feet"], float)
        # the broadcast camera pans and zooms: move held points with the image, by the median
        # shift of the players seen in this frame and the last one; no shared player = drop them
        prev = self.prev
        common = [t for t in cur if t in prev]
        steady = False
        if len(common) >= 3:
            d = np.array([cur[t] - prev[t] for t in common])
            shift = np.median(d, axis=0)
            # a zoom moves players apart: the spread of their motion gives it away
            steady = np.linalg.norm(shift) <= 6 * self.scale and np.median(
                np.linalg.norm(d - shift, axis=1)) <= 3 * self.scale
        if steady:
            self.held = {t: (f0, p + shift) for t, (f0, p) in self.held.items()}
        elif prev:
            self.held = {}
        self.prev = dict(cur)
        for tid, p in cur.items():
            self.held[tid] = (fi, p)
        hold = int(HOLD_S * self.fps)
        self.held = {t: v for t, v in self.held.items() if fi - v[0] <= hold}
        pts = list(cur.values())
        for tid, (f0, p) in sorted(self.held.items(), key=lambda kv: -kv[1][0]):
            if len(pts) >= 6:
                break
            if tid not in cur and all(np.linalg.norm(p - q) > 25 * self.scale for q in pts):
                pts.append(p)
        return pts[:6]

    def draw(self, img, fi, popups):
        st, k = self.st, self.scale
        if not st["cam_ok"][fi]:                      # replay / close-up: different geometry, plain frame
            self.held, self.prev = {}, {}
            return img
        x0, y0, x1, y1 = self.box
        cv2.rectangle(img, (x0, y0), (x1, y1), CLEAN_BOX, max(2, int(2 * k)), cv2.LINE_AA)
        pts = self.our_nodes(fi)
        lw = max(1, int(round(1.5 * k)))
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                cv2.line(img, _pt(pts[i]), _pt(pts[j]), CLEAN_LINK, lw, cv2.LINE_AA)
        b = st["ball"][fi]
        if not np.isnan(b[0]):
            for p in pts:
                cv2.line(img, _pt(b), _pt(p), CLEAN_BALL, lw, cv2.LINE_AA)
        r = int(7 * k)
        for p in pts:
            cv2.circle(img, _pt(p), r + 2, (20, 40, 20), -1, cv2.LINE_AA)
            cv2.circle(img, _pt(p), r, CLEAN_NODE, -1, cv2.LINE_AA)
        if not np.isnan(b[0]):
            cv2.circle(img, _pt(b), int(11 * k), (30, 30, 30), max(2, int(2 * k)), cv2.LINE_AA)
            cv2.circle(img, _pt(b), int(9 * k), CLEAN_BALL, -1, cv2.LINE_AA)
        lines = []
        if popups:
            a = popups[-1]
            who = f"Player with jersey #{a['jersey']}" if a["jersey"] is not None else f"Player {a['player']}"
            lines.append(f"{who}: {a['action']}")
        lab = st["lab"][fi]
        if lab >= 0:
            lines.append(f"Near-side team: {CLASSES[lab]}")
        if lines:
            _caption(img, lines, k)
        return img


def _caption(img, lines, k):
    """Dark box at the bottom left with white text, newest line last."""
    H = img.shape[0]
    font, sc, th = cv2.FONT_HERSHEY_DUPLEX, 0.9 * k, max(1, int(round(1.6 * k)))
    sizes = [cv2.getTextSize(t, font, sc, th)[0] for t in lines]
    pad, gap = int(12 * k), int(10 * k)
    w = max(s[0] for s in sizes) + 2 * pad
    h = sum(s[1] for s in sizes) + gap * (len(lines) - 1) + 2 * pad
    x0, y1 = int(0.02 * img.shape[1]), H - int(0.03 * H)
    y0 = y1 - h
    roi = img[max(0, y0):y1, x0:x0 + w]
    roi[:] = (roi * 0.25).astype(np.uint8)
    y = y0 + pad
    for t, (tw, tht) in zip(lines, sizes):
        y += tht
        cv2.putText(img, t, (x0 + pad, y), font, sc, (255, 255, 255), th, cv2.LINE_AA)
        y += gap


def _node_col(nd):
    """Opponent red; our player blue, or grey while the jersey number is unknown."""
    if nd["team"] != US or nd["num"] is not None:
        return bc.TEAM_BGR[nd["team"]]
    return (140, 140, 140)


def _pt(p):
    return int(p[0]), int(p[1])


def _dashed(img, a, b, col, th=1, dash=8):
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    if L < 1:
        return
    for k in range(0, int(L), 2 * dash):
        p = a + (b - a) * k / L
        q = a + (b - a) * min(L, k + dash) / L
        cv2.line(img, _pt(p), _pt(q), col, th, cv2.LINE_AA)


def _tag(img, text, org, bg, scale=0.5, fg=(255, 255, 255)):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    x, y = int(org[0] - tw / 2), int(org[1])
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + base), bg, -1)
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + base), (255, 255, 255), 1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, fg, 1, cv2.LINE_AA)


def draw_graph(img, g, ball, net_l, s, popups, fi):
    nodes = g["nodes"]
    pos = [nd["q"]["node"] * s for nd in nodes]
    netp = net_l[2]
    _dashed(img, net_l[0], net_l[1], (255, 255, 255), 2, 12)
    for typ, a, b in g["edges"]:
        col = dc.EDGE_BGR[typ]
        if typ in ("SUPPORT", "CROWD"):
            cv2.line(img, _pt(pos[a]), _pt(pos[b]), col, 1 if typ == "SUPPORT" else 3, cv2.LINE_AA)
        elif typ == "MARK":
            _dashed(img, pos[a], pos[b], col, 1)
        elif typ in ("AT_NET", "JUMP_AT_NET"):
            X = nodes[a]["q"]["court"][0]
            tgt = bc.to_img(np.array([[X, 9.0]]))[0] * s
            cv2.line(img, _pt(pos[a]), _pt(tgt), col, 1 if typ == "AT_NET" else 3, cv2.LINE_AA)
        elif typ == "POSSESSION" and not np.isnan(ball[0]):
            cv2.line(img, _pt(ball), _pt(pos[b]), col, 2, cv2.LINE_AA)
        elif typ == "BALL_FLOW":
            cv2.arrowedLine(img, _pt(pos[a]), _pt(pos[b]), col, 2, cv2.LINE_AA, tipLength=0.04)
    cv2.drawMarker(img, _pt(netp), (255, 255, 255), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
    for nd, p in zip(nodes, pos):
        col = _node_col(nd)
        cv2.circle(img, _pt(p), 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(p), 6, col, -1, cv2.LINE_AA)
        if nd["team"] == US:                         # jersey tags: our players only
            head = nd["q"]["head"] * s
            _tag(img, nd["name"] + (" ^" if nd["air"] else ""), (head[0], head[1] - 10), col, 0.45)
    if not np.isnan(ball[0]):
        cv2.circle(img, _pt(ball), 9, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(img, _pt(ball), 7, bc.BALL_BGR, 2, cv2.LINE_AA)
    for a in popups:
        k = _node_of(nodes, a["track_id"])
        if k is None:
            continue
        head = nodes[k]["q"]["head"] * s
        _tag(img, f"{a['player']} {a['action']}", (head[0], head[1] - 34), (30, 30, 30), 0.6, (0, 230, 255))


MAP_S = 20                       # pixels per metre in the panel minimap
MAP_X0, MAP_Y0 = 24, 60


def _map(p):
    return int(MAP_X0 + p[0] * MAP_S), int(MAP_Y0 + p[1] * MAP_S)


def draw_panel(st, fi, g):
    P = np.full((OUT_H, PANEL_W, 3), 24, np.uint8)
    fps = st["fps"]
    t = (st["start"] + fi) / fps
    cv2.putText(P, "DYNAMIC SCENE GRAPH", (16, 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(P, fmt_t(t), (340, 28), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(P, "top view, metres", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
    # court
    cv2.rectangle(P, _map((0, 0)), _map((9, 18)), (60, 110, 60), -1)
    cv2.rectangle(P, _map((0, 0)), _map((9, 18)), (230, 230, 230), 1)
    for y in (6, 12):
        cv2.line(P, _map((0, y)), _map((9, y)), (200, 200, 200), 1)
    cv2.line(P, _map((-0.4, 9)), _map((9.4, 9)), (255, 255, 255), 3)
    if g["nodes"]:
        pts = [np.clip(nd["q"]["court"], [-0.4, -0.4], [9.4, 18.4]) for nd in g["nodes"]]
        for typ, a, b in g["edges"]:
            col = dc.EDGE_BGR[typ]
            if typ in ("SUPPORT", "CROWD", "MARK", "BALL_FLOW"):
                (cv2.arrowedLine if typ == "BALL_FLOW" else cv2.line)(
                    P, _map(pts[a]), _map(pts[b]), col, 1 if typ in ("SUPPORT", "MARK") else 2, cv2.LINE_AA)
            elif typ in ("AT_NET", "JUMP_AT_NET"):
                cv2.line(P, _map(pts[a]), _map((pts[a][0], 9)), col, 1 if typ == "AT_NET" else 3, cv2.LINE_AA)
            elif typ == "POSSESSION":
                cv2.circle(P, _map(pts[b]), 13, dc.EDGE_BGR["POSSESSION"], 2, cv2.LINE_AA)
        for nd, p in zip(g["nodes"], pts):
            col = _node_col(nd)
            c = _map(p)
            cv2.circle(P, c, 10 if nd["team"] == US else 7, col, -1, cv2.LINE_AA)
            cv2.circle(P, c, 10 if nd["team"] == US else 7, (255, 255, 255), 1, cv2.LINE_AA)
            if nd["team"] != US:
                continue
            txt = str(nd["num"]) if nd["num"] is not None else "?"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(P, txt, (c[0] - tw // 2, c[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(P, _map((4.5, 9)), (255, 255, 255), cv2.MARKER_DIAMOND, 10, 2)
    # legend
    x0, y = 240, 72
    cv2.putText(P, "EDGES", (x0, y), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    counts = Counter(t_ for t_, *_ in g["edges"])
    for typ in dc.EDGE_TYPES:
        y += 22
        cv2.line(P, (x0, y - 4), (x0 + 22, y - 4), dc.EDGE_BGR[typ], 3)
        cv2.putText(P, f"{typ.replace('_', ' ').lower()}  {counts.get(typ, 0)}", (x0 + 30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    y += 30
    for team, nm in ((US, "us (near)"), (OPP, "opponent")):
        cv2.circle(P, (x0 + 10, y - 4), 7, bc.TEAM_BGR[team], -1)
        cv2.putText(P, nm, (x0 + 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        y += 20
    cv2.circle(P, (x0 + 10, y - 4), 7, (140, 140, 140), -1)
    cv2.putText(P, "our number not read", (x0 + 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    # tactic bars
    y = 445
    cv2.putText(P, "OUR TACTIC (calibrated)", (16, y), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    lab = st["lab"][fi]
    for c, name in enumerate(CLASSES):
        y += 22
        p = float(st["prob"][fi, c]) if st["meta"] else 0.0
        on = lab == c
        cv2.rectangle(P, (170, y - 12), (170 + int(200 * p), y + 2), TACTIC_BGR[name], -1)
        cv2.rectangle(P, (170, y - 12), (370, y + 2), (90, 90, 90), 1)
        cv2.putText(P, name, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255) if on else (150, 150, 150), 2 if on else 1, cv2.LINE_AA)
        cv2.putText(P, f"{p * 100:3.0f}%" if lab >= 0 else "  -", (378, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    # action ticker
    y += 34
    cv2.putText(P, "OUR PLAYER ACTIONS", (16, y), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    recent = [a for a in st["actions"] if a["f"] <= fi][-6:][::-1]
    for k, a in enumerate(recent):
        y += 20
        col = bc.TEAM_BGR[a["team"]]
        fresh = fi - a["f"] < fps * 1.5
        cv2.circle(P, (22, y - 4), 5, col, -1)
        cv2.putText(P, f"{fmt_t(a['t'])}  {a['player']:<5} {a['action']}", (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 230, 255) if fresh else (200, 200, 200), 1, cv2.LINE_AA)
    return P


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--slug", default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--reanalyse", action="store_true")
    ap.add_argument("--style", choices=["clean", "panel"], default="clean",
                    help="clean = website video (our team only); panel = research view with side panel")
    args = ap.parse_args()
    slug = args.slug or Path(args.cache).stem.replace("cache_", "")
    out_dir = DSG / "outputs" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / f"{slug}_dsg_state.pkl"
    if sp.exists() and not args.reanalyse:
        st = pickle.loads(sp.read_bytes())
        print(f"state from {sp.name}")
    else:
        st = analyse(args.cache, out_dir)
        sp.write_bytes(pickle.dumps(st))
    summ = write_outputs(st, out_dir)
    print(f"roster {summ['roster']}  actions {len(st['actions'])}  tactic segments {len(summ['tactic_segments'])}")
    if args.render:
        render(st, out_dir / f"{slug}_dsg.mp4", args.max_frames, style=args.style)


if __name__ == "__main__":
    main()
