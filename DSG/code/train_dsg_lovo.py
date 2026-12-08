"""Leave-one-video-out (LOVO) evaluation of DSG temporal models on the 948 clips.

Input  : training_csv_v5_full/<Class>__<video>_clip_<n>.csv  (29 rows each:
         ball + six near-team feet, in the `--court-coords linear` plane
         1800 x 900 = screen position scaled).
Graph  : every row becomes one DSG frame (dsg_core.embed_sequence): the six
         players are mapped through the video's court homography into metres,
         typed edges (SUPPORT / CROWD / AT_NET / POSSESSION) are built by rule,
         and the frame is summarised as a 32-number graph embedding that
         includes event features (edge births/deaths, possession change).
Arms   :
  meanpool_hgb    HGB on the mean of the per-frame embeddings (the order-free
                  baseline the DSG proposal asks to replace)
  events_hgb      HGB on ordered statistics: mean / std / first-third /
                  last-third / slope of every feature + event counts
  gru             bidirectional GRU over the 29 frame embeddings
  transformer     2-layer Transformer encoder over the 29 frame embeddings
  v6_hgb          reference: the deployed model's own 132 features, same folds
  v6_plus_dsg     v6 features + events_hgb features
Every arm is calibrated with temperature scaling. The temperature is fitted
on data the test video never touches (inner leave-one-video-out predictions
for the HGB arms, a held-out training video for the neural arms), and the
report gives NLL, Brier and ECE before and after.

Run:  python DSG/code/train_dsg_lovo.py            (about 10-20 min, GPU optional)
Out:  DSG/results/lovo_results.json, lovo_per_clip.csv, figures/*.png,
      DSG/models/dsg_<best>.{joblib|pt} + temperature for the renderer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np

HERE = Path(__file__).resolve().parent
DSG = HERE.parent
ROOT = DSG.parent                                       # finalyearproject/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "OUTPUTS"))
sys.path.insert(0, str(ROOT / "fyp"))

import dsg_core as dc                                   # noqa: E402

CLASSES = ["Coordinated Attack", "Coordinated Defense", "Delayed Support", "Spacing Breakdown"]
CLIP_DIR = ROOT / "training_csv_v5_full"
VIDEO_DIR = ROOT / "fyp" / "Datasets"
CLIP_FPS = 30.0
NAME_RE = re.compile(r"^(Coordinated_Attack|Coordinated_Defense|Delayed_Support|Spacing_Breakdown)__(.+)_clip_(\d+)\.csv$")


# ---------------------------------------------------------------- data
def video_size(video):
    import cv2
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{video}.mp4"))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    if not w:
        raise FileNotFoundError(VIDEO_DIR / f"{video}.mp4")
    return w, h


def clip_graph(rows, video, size):
    """rows: (29, 14) [ball_x, ball_y, p1..p6] in the 1800 x 900 plane, 0 = missing."""
    import bicausal_render as bc
    bc.set_court(f"{video}.mp4")
    w, h = size
    T = len(rows)
    ball = rows[:, 0:2].copy()
    ball[(ball[:, 0] == 0) & (ball[:, 1] == 0)] = np.nan
    ball = ball / np.array([1800.0, 900.0])
    feet = rows[:, 2:14].reshape(T, 6, 2).copy()
    miss = (feet[..., 0] == 0) & (feet[..., 1] == 0)
    feet[miss] = np.nan
    feet_n = feet / np.array([1800.0, 900.0])
    px = feet_n * np.array([w, h])
    P = np.full((T, 6, 2), np.nan)
    ok = ~np.isnan(px[..., 0])
    if ok.any():
        P[ok] = bc.to_court(px[ok])
    # players far off the court are detector noise (spectators / officials)
    bad = (P[..., 0] < -3) | (P[..., 0] > 12) | (P[..., 1] < -3) | (P[..., 1] > 24)
    P[bad] = np.nan
    feet_n[bad] = np.nan
    return dc.embed_sequence(P, ball, feet_n, CLIP_FPS)


def load_clips():
    sizes, X, y, g, names, raw = {}, [], [], [], [], []
    for p in sorted(CLIP_DIR.glob("*.csv")):
        m = NAME_RE.match(p.name)
        if not m:
            continue
        cls, video = m.group(1).replace("_", " "), m.group(2)
        if video not in sizes:
            sizes[video] = video_size(video)
        arr = np.genfromtxt(p, delimiter=",", skip_header=1, usecols=range(1, 15))
        arr = np.nan_to_num(np.atleast_2d(arr), nan=0.0)
        X.append(clip_graph(arr, video, sizes[video]))
        raw.append(arr)
        y.append(CLASSES.index(cls))
        g.append(video)
        names.append(p.name)
    return np.stack(X), np.array(y), np.array(g), names, raw


def pool_mean(X):
    return X.mean(1)


def pool_events(X):
    """Order-aware summary: thirds, slope and event counts (not just the mean)."""
    T = X.shape[1]
    a, b = T // 3, 2 * T // 3
    t = np.linspace(-1, 1, T)
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    ev = X[:, :, -6:]
    first_ev = np.argmax(ev > 0, axis=1) / T                     # when the first event of each kind happens
    first_ev[(ev > 0).sum(1) == 0] = 1.0
    return np.concatenate([X.mean(1), X.std(1), X[:, :a].mean(1), X[:, b:].mean(1), slope,
                           ev.sum(1), first_ev], 1)


def v6_features(raw):
    from features import build_model_sequence
    import ml_classifier
    out = []
    for r in raw:
        seq = build_model_sequence(r, target_len=29)
        out.append(ml_classifier.features_from_model_sequence(seq, "invariant"))
    return np.nan_to_num(np.asarray(out, np.float64), nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- models
def hgb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def hgb_logits(model, X):
    return np.log(np.clip(model.predict_proba(X), 1e-6, 1.0))


def run_hgb_fold(Xtr, ytr, gtr, Xte):
    """Fit on the training videos; temperature from inner LOVO predictions."""
    model = hgb().fit(Xtr, ytr)
    inner = np.zeros((len(ytr), 4))
    for v in np.unique(gtr):
        m = gtr == v
        inner[m] = hgb_logits(hgb().fit(Xtr[~m], ytr[~m]), Xtr[m])
    T = dc.fit_temperature(inner, ytr)
    return hgb_logits(model, Xte), T


def make_net(kind, n_in):
    import torch.nn as nn
    import torch

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(n_in)
            self.gru = nn.GRU(n_in, 48, num_layers=1, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(96 * 2, 4)

        def forward(self, x):
            h, _ = self.gru(self.norm(x))
            z = torch.cat([h.mean(1), h[:, -1]], 1)
            return self.head(self.drop(z))

    class TransNet(nn.Module):
        def __init__(self, d=64, T=29):
            super().__init__()
            self.inp = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, d))
            self.pos = nn.Parameter(torch.zeros(1, T, d))
            layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.2, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(d, 4)

        def forward(self, x):
            h = self.enc(self.inp(x) + self.pos[:, :x.shape[1]])
            return self.head(self.drop(h.mean(1)))

    return GRUNet() if kind == "gru" else TransNet()


def train_net(kind, Xtr, ytr, Xva, yva, seed, epochs=60):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = make_net(kind, Xtr.shape[2]).to(dev)
    w = len(ytr) / (4 * np.bincount(ytr, minlength=4).clip(1))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    Xv = torch.tensor(Xva, dtype=torch.float32, device=dev)
    best, best_state = None, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            xb = Xt[b] + 0.02 * torch.randn_like(Xt[b])
            opt.zero_grad()
            lossf(net(xb), yt[b]).backward()
            opt.step()
        sched.step()
        if ep >= 10:
            net.eval()
            with torch.no_grad():
                lv = net(Xv).cpu().numpy()
            p = dc.softmax(lv)
            score = -np.mean(np.log(p[np.arange(len(yva)), yva] + 1e-9))
            if best is None or score < best:
                best = score
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net


def net_logits(net, X):
    import torch
    dev = next(net.parameters()).device
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32, device=dev)).cpu().numpy()


def standardise(Xtr, *others):
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    return [(x - mu) / sd for x in (Xtr,) + others], (mu, sd)


def run_net_fold(kind, Xtr, ytr, gtr, Xte, seeds):
    """Hold out one training video (the one with most clips) for early stopping and the temperature."""
    vids, counts = np.unique(gtr, return_counts=True)
    val_v = vids[np.argmax(counts)]
    va = gtr == val_v
    (Xa, Xv, Xt), _ = standardise(Xtr[~va], Xtr[va], Xte)
    lte, lva = [], []
    for s in seeds:
        net = train_net(kind, Xa, ytr[~va], Xv, ytr[va], s)
        lte.append(net_logits(net, Xt))
        lva.append(net_logits(net, Xv))
    lte, lva = np.mean(lte, 0), np.mean(lva, 0)
    return lte, dc.fit_temperature(lva, ytr[va])


# ---------------------------------------------------------------- metrics
def metrics(logits, T, y):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    out = {}
    for tag, t in (("raw", 1.0), ("calibrated", T)):
        p = dc.softmax(logits, t)
        oh = np.eye(4)[y]
        out[tag] = dict(nll=float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))),
                        brier=float(np.mean(((p - oh) ** 2).sum(1))), ece=dc.ece(p, y))
    pred = logits.argmax(1)
    out.update(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
               macro_f1=float(f1_score(y, pred, average="macro")),
               per_class_f1={c: float(v) for c, v in zip(CLASSES, f1_score(y, pred, average=None, labels=range(4)))})
    return out


def reliability_plot(results, oof, y, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = list(oof)
    fig, axes = plt.subplots(1, len(arms), figsize=(3.2 * len(arms), 3.3), sharey=True)
    for ax, a in zip(np.atleast_1d(axes), arms):
        for tag, col in (("raw", "#c0504d"), ("calibrated", "#1f77b4")):
            p = dc.softmax(oof[a]["logits"], 1.0) if tag == "raw" else oof[a]["prob_cal"]
            conf, pred = p.max(1), p.argmax(1)
            edges = np.linspace(0, 1, 11)
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.sum() >= 5:
                    xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean())
            ax.plot(xs, ys, "o-", color=col, label=f"{tag} ECE {results[a][tag]['ece']:.3f}")
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set_title(f"{a}\nacc {results[a]['accuracy']:.3f}", fontsize=9)
        ax.set_xlabel("confidence")
        ax.legend(fontsize=7, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--arms", default="meanpool_hgb,events_hgb,gru,transformer,v6_hgb,v6_plus_dsg")
    args = ap.parse_args()
    t0 = time.time()
    res_dir = DSG / "results"
    fig_dir = res_dir / "figures"
    model_dir = DSG / "models"
    for d in (res_dir, fig_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("building DSG embeddings for the clips ...", flush=True)
    X, y, g, names, raw = load_clips()
    print(f"  {len(y)} clips, {X.shape[1]} frames, {X.shape[2]} features, videos {sorted(set(g))}", flush=True)
    np.savez_compressed(res_dir / "clip_dsg_embeddings.npz", X=X, y=y, g=g, names=np.array(names))
    feats = {"meanpool_hgb": pool_mean(X), "events_hgb": pool_events(X)}
    arms = args.arms.split(",")
    if any(a.startswith("v6") for a in arms):
        V6 = v6_features(raw)
        feats["v6_hgb"] = V6
        feats["v6_plus_dsg"] = np.concatenate([V6, feats["events_hgb"]], 1)

    seeds = list(range(args.seeds))
    videos = sorted(set(g))
    oof = {a: {"logits": np.zeros((len(y), 4)), "T": {}} for a in arms}
    for v in videos:
        te = g == v
        for a in arms:
            if a in feats:
                lt, T = run_hgb_fold(feats[a][~te], y[~te], g[~te], feats[a][te])
            else:
                lt, T = run_net_fold(a, X[~te], y[~te], g[~te], X[te], seeds)
            oof[a]["logits"][te] = lt
            oof[a]["T"][v] = T
            acc = (lt.argmax(1) == y[te]).mean()
            print(f"  [{v:>18}] {a:<13} acc {acc:.3f}  T {T:.2f}  ({time.time() - t0:.0f}s)", flush=True)

    results = {}
    for a in arms:
        L = oof[a]["logits"]
        Tv = np.array([oof[a]["T"][v] for v in g])
        pc = np.stack([dc.softmax(L[i:i + 1], Tv[i])[0] for i in range(len(y))])
        oof[a]["prob_cal"] = pc
        m = metrics(L, 1.0, y)
        oh = np.eye(4)[y]
        m["calibrated"] = dict(nll=float(-np.mean(np.log(pc[np.arange(len(y)), y] + 1e-12))),
                               brier=float(np.mean(((pc - oh) ** 2).sum(1))), ece=dc.ece(pc, y))
        m["per_video_accuracy"] = {v: float((L[g == v].argmax(1) == y[g == v]).mean()) for v in videos}
        m["temperature_per_fold"] = {v: round(float(t), 3) for v, t in oof[a]["T"].items()}
        results[a] = m
        print(f"{a:<13} acc {m['accuracy']:.3f}  macroF1 {m['macro_f1']:.3f}  "
              f"ECE {m['raw']['ece']:.3f} -> {m['calibrated']['ece']:.3f}  "
              f"NLL {m['raw']['nll']:.3f} -> {m['calibrated']['nll']:.3f}", flush=True)

    majority = float(np.mean(y == np.bincount(y).argmax()))
    summary = dict(n_clips=int(len(y)), videos=videos, protocol="leave-one-video-out",
                   majority_baseline=majority, feature_names=dc.FEATURES, arms=results,
                   seeds=seeds, minutes=round((time.time() - t0) / 60, 1),
                   note=("DSG features use our six players, the ball and the net only: the clip CSVs carry no "
                         "opponent positions and no boxes, so MARK / JUMP_AT_NET / BALL_FLOW edges are "
                         "video-only and not model inputs."))
    (res_dir / "lovo_results.json").write_text(json.dumps(summary, indent=1))
    import csv
    with open(res_dir / "lovo_per_clip.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "video", "true"] + [f"{a}_pred" for a in arms] + [f"{a}_conf_cal" for a in arms])
        for i in range(len(y)):
            w.writerow([names[i], g[i], CLASSES[y[i]]] + [CLASSES[int(oof[a]["prob_cal"][i].argmax())] for a in arms]
                       + [f"{oof[a]['prob_cal'][i].max():.3f}" for a in arms])
    reliability_plot(results, oof, y, fig_dir / "reliability.png")

    # deployable DSG-only model: the best DSG arm (v6 arms are references only)
    dsg_arms = [a for a in arms if not a.startswith("v6")]
    best = max(dsg_arms, key=lambda a: results[a]["macro_f1"])
    T_all = dc.fit_temperature(oof[best]["logits"], y)
    print(f"deploying {best} (macro-F1 {results[best]['macro_f1']:.3f}), temperature {T_all:.2f}", flush=True)
    meta = dict(arm=best, temperature=T_all, classes=CLASSES, features=dc.FEATURES,
                lovo_accuracy=results[best]["accuracy"], lovo_macro_f1=results[best]["macro_f1"],
                lovo_ece_calibrated=results[best]["calibrated"]["ece"])
    if best in feats:
        import joblib
        joblib.dump(dict(model=hgb().fit(feats[best], y), **meta), model_dir / "dsg_model.joblib")
    else:
        import torch
        (Xa,), (mu, sd) = standardise(X)
        vids, counts = np.unique(g, return_counts=True)
        va = g == vids[np.argmax(counts)]
        states = []
        for s in seeds:
            net = train_net(best, Xa[~va], y[~va], Xa[va], y[va], s)
            states.append({k: v.cpu() for k, v in net.state_dict().items()})
        torch.save(dict(states=states, mu=mu, sd=sd, n_in=X.shape[2], **meta), model_dir / "dsg_model.pt")
    (model_dir / "dsg_model_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
