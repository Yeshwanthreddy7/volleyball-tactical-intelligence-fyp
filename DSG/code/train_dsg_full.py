"""LOVO training of the FULL Dynamic Scene Graph model on the re-detected clip videos.

Input : DSG/results/clip_detections.pkl (extract_clips.py: 971 labelled clips of
        8 videos + extra clips), run through the same graph construction as the
        website (bicausal_render players/ball, clamp_over_net, airborne flags,
        dsg_full.full_sequence): 32 base + 13 opponent/net/possession features.
Arms  : events_hgb_base / gru_base  - our team + ball only (same as the CSV model)
        events_hgb_full / gru_full / transformer_full - full graph
Protocol: leave-one-video-out over the 8 labelled videos (extra clips from other
        videos are only ever used for training); temperature calibration as in
        train_dsg_lovo.py. The best FULL arm is deployed when its LOVO macro-F1
        beats the deployed CSV-trained model (DSG/models/dsg_model_meta.json).

  python DSG/code/train_dsg_full.py
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np

HERE = Path(__file__).resolve().parent
DSG = HERE.parent
ROOT = DSG.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "OUTPUTS"))
sys.path.insert(0, str(ROOT / "NEW_OUTPUTS" / "code"))
sys.path.insert(0, str(ROOT / "fyp"))

import bicausal_render as bc                     # noqa: E402
import dsg_core as dc                            # noqa: E402
import dsg_full as df                            # noqa: E402
import dsg_video as dv                           # noqa: E402
import train_dsg_lovo as tr                      # noqa: E402

CLASSES = tr.CLASSES
LOVO_VIDEOS = ["usa", "videoplayback", "videoplayback (1)", "videoplayback (2)", "videoplayback (3)",
               "videoplayback (4)", "videoplayback (5)", "videoplayback (6)"]
EVENT_IDX = [dc.FEATURES.index(f) for f in dc.FEATURES if f.startswith("ev_")] + \
            [df.FEATURES.index(f) for f in df.EXTRA if f.startswith("ev_")]


def clip_features(c):
    name = f"{c['video']}.mp4"
    if name not in bc.COURTS or len(c["frames"]) < 10:       # no court model / unreadable clip
        return None
    bc.set_court(name)
    bc.MAIN_W, bc.MAIN_H = c["W"], c["H"]
    frames, fps = c["frames"], c["fps"]
    players = bc.build_players(frames)
    dv.clamp_over_net(players)
    ball, _, _ = bc.build_ball(frames, players)
    air = dv.airborne_flags(players, fps, np.ones(len(frames), bool))
    F = df.full_sequence(players, ball, c["W"], c["H"], fps, air, dv.in_half)
    span = min(len(F), int(round(29 * fps / 30.0)))
    idx = np.round(np.linspace(0, span - 1, 29)).astype(int)
    return F[idx]


def pool(X):
    T = X.shape[1]
    a, b = T // 3, 2 * T // 3
    t = np.linspace(-1, 1, T)
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    ev = X[:, :, [i for i in EVENT_IDX if i < X.shape[2]]]      # base set has only the base events
    return np.concatenate([X.mean(1), X.std(1), X[:, :a].mean(1), X[:, b:].mean(1), slope, ev.sum(1)], 1)


def main():
    t0 = time.time()
    res = DSG / "results"
    det = pickle.loads((res / "clip_detections.pkl").read_bytes())
    X, y, g, names = [], [], [], []
    skipped = []
    for key, c in sorted(det.items()):
        F = clip_features(c)
        if F is None:
            skipped.append(key)
            continue
        X.append(F); y.append(CLASSES.index(c["label"].replace("_", " "))); g.append(c["video"]); names.append(key)
    X, y, g = np.stack(X), np.array(y), np.array(g)
    print(f"{len(y)} clips ({len(skipped)} skipped, no court: {skipped}), features {X.shape[2]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(res / "clip_full_embeddings.npz", X=X, y=y, g=g, names=np.array(names))
    nb = dc.N_FEAT
    sets = {"events_hgb_base": pool(X[:, :, :nb]), "events_hgb_full": pool(X)}
    seq = {"gru_base": X[:, :, :nb], "gru_full": X, "transformer_full": X}
    arms = list(sets) + list(seq)
    oof = {a: {"logits": np.zeros((len(y), 4)), "T": {}} for a in arms}
    test_mask = np.isin(g, LOVO_VIDEOS)
    for v in LOVO_VIDEOS:
        te = g == v
        for a in arms:
            if a in sets:
                lt, T = tr.run_hgb_fold(sets[a][~te], y[~te], g[~te], sets[a][te])
            else:
                lt, T = tr.run_net_fold(a.split("_")[0], seq[a][~te], y[~te], g[~te], seq[a][te], [0, 1, 2])
            oof[a]["logits"][te] = lt
            oof[a]["T"][v] = T
            print(f"  [{v:>18}] {a:<17} acc {(lt.argmax(1) == y[te]).mean():.3f}  T {T:.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    yt, gt = y[test_mask], g[test_mask]
    results = {}
    for a in arms:
        L = oof[a]["logits"][test_mask]
        pc = np.stack([dc.softmax(L[i:i + 1], oof[a]["T"][gt[i]])[0] for i in range(len(yt))])
        oof[a]["prob_cal"] = pc
        m = tr.metrics(L, 1.0, yt)
        oh = np.eye(4)[yt]
        m["calibrated"] = dict(nll=float(-np.mean(np.log(pc[np.arange(len(yt)), yt] + 1e-12))),
                               brier=float(np.mean(((pc - oh) ** 2).sum(1))), ece=dc.ece(pc, yt))
        m["per_video_accuracy"] = {v: float((L[gt == v].argmax(1) == yt[gt == v]).mean()) for v in LOVO_VIDEOS}
        results[a] = m
        print(f"{a:<17} acc {m['accuracy']:.3f}  macroF1 {m['macro_f1']:.3f}  F1 "
              f"{[round(v, 2) for v in m['per_class_f1'].values()]}  ECE {m['raw']['ece']:.3f} -> "
              f"{m['calibrated']['ece']:.3f}", flush=True)
        oof[a]["logits_test"] = L
    tr.reliability_plot(results, {a: {"logits": oof[a]["logits_test"], "prob_cal": oof[a]["prob_cal"]}
                                  for a in arms}, yt, res / "figures" / "reliability_full.png")
    (res / "lovo_full_results.json").write_text(json.dumps(dict(
        n_clips_test=int(test_mask.sum()), n_clips_train_only=int((~test_mask).sum()), skipped=skipped,
        features=df.FEATURES, arms=results, minutes=round((time.time() - t0) / 60, 1),
        source="re-detected clip videos (fyp/dataset), YOLO11m-pose + BoT-SORT + volleyball ball model"), indent=1))

    full = [a for a in arms if a.endswith("_full") and not a.startswith("events")]
    best = max(full, key=lambda a: results[a]["macro_f1"])
    cur = json.loads((DSG / "models" / "dsg_model_meta.json").read_text())
    print(f"best full arm {best} macro-F1 {results[best]['macro_f1']:.3f} vs deployed {cur['lovo_macro_f1']:.3f}",
          flush=True)
    if results[best]["macro_f1"] <= cur["lovo_macro_f1"]:
        print("not deployed: the deployed model stays", flush=True)
        return
    import torch
    kind = best.split("_")[0]
    Tall = dc.fit_temperature(oof[best]["logits_test"], yt)
    (Xa,), (mu, sd) = tr.standardise(X)
    vids, counts = np.unique(gt, return_counts=True)
    va = g == vids[np.argmax(counts)]
    states = []
    for s in (0, 1, 2):
        net = tr.train_net(kind, Xa[~va], y[~va], Xa[va], y[va], s)
        states.append({k: v.cpu() for k, v in net.state_dict().items()})
    for f in ("dsg_model.pt", "dsg_model_meta.json"):
        src = DSG / "models" / f
        if src.exists() and not (DSG / "models" / f.replace("dsg_model", "dsg_model_csv")).exists():
            shutil.copyfile(src, DSG / "models" / f.replace("dsg_model", "dsg_model_csv"))
    meta = dict(arm=kind, feature_set="full", temperature=Tall, classes=CLASSES, features=df.FEATURES,
                lovo_accuracy=results[best]["accuracy"], lovo_macro_f1=results[best]["macro_f1"],
                lovo_ece_calibrated=results[best]["calibrated"]["ece"],
                trained_on="re-detected clip videos (fyp/dataset)")
    torch.save(dict(states=states, mu=mu, sd=sd, n_in=X.shape[2], **meta), DSG / "models" / "dsg_model.pt")
    (DSG / "models" / "dsg_model_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"deployed {best}, T {Tall:.2f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
