"""Dynamic Scene Graph (DSG) core: nodes, typed edges, per-frame graph embedding.

One frame of the DSG has these nodes:
  * our players   (near team, up to 6)  - position in court metres
  * opponents     (far team,  up to 6)  - position in court metres (video only)
  * the ball                             - image position (it is in the air, so
                                          the floor homography does not apply)
  * the net                              - fixed at court (4.5, 9.0)

Court metres: X across the court 0..9, Y from the far end line (0) to the near
end line (18); the net is at Y = 9, our half is Y > 9. Positions come from the
feet through the per-video court homography (OUTPUTS/bicausal_render.COURTS,
which uses BASEFRAMES/corner_court_detection/labels for the videos it does not
hard-code).

Edges are typed with explicit rules (EDGE_RULES below) so every edge in the
video and in the report can be explained in one sentence.

The same embedding is computed for the 948 training clips (ball + our six
players only, no opponents, no boxes) and for full videos, so a temporal model
trained on the clips can be run on the video. Features that need the opponent
or a bounding box are video-only and are NOT part of the model input.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

NET_Y = 9.0
NET_NODE = np.array([4.5, NET_Y])

# ---------------------------------------------------------------- edge rules
SUPPORT_M = 3.0         # team-mates within this distance cover each other
CROWD_M = 1.0           # team-mates closer than this crowd each other
ISOLATED_M = 4.0        # nearest team-mate further than this = a hole
AT_NET_M = 1.5          # within this distance of the net line = at the net
MARK_DX_M = 1.5         # opponents facing each other across the net (lateral gap)
FRONT_ZONE_M = 3.0      # attack line is 3 m from the net
MAX_SPEED_MS = 9.0      # faster than a sprint = tracking glitch

EDGE_TYPES = ("SUPPORT", "CROWD", "MARK", "AT_NET", "JUMP_AT_NET", "POSSESSION", "BALL_FLOW")
EDGE_RULES = {
    "SUPPORT": f"two team-mates within {SUPPORT_M:g} m of each other (and not crowding)",
    "CROWD": f"two team-mates closer than {CROWD_M:g} m",
    "MARK": f"an attacker and a blocker facing each other across the net: both within "
            f"{FRONT_ZONE_M:g} m of the net and less than {MARK_DX_M:g} m apart sideways",
    "AT_NET": f"a player within {AT_NET_M:g} m of the net",
    "JUMP_AT_NET": "a player at the net whose feet leave the floor (attack or block jump)",
    "POSSESSION": "the ball is within reach of this player (the ball-nearest player)",
    "BALL_FLOW": "the ball went from this player's touch to the next player's touch",
}
EDGE_BGR = {
    "SUPPORT": (235, 160, 40), "CROWD": (40, 40, 230), "MARK": (200, 200, 200),
    "AT_NET": (60, 200, 255), "JUMP_AT_NET": (0, 140, 255), "POSSESSION": (0, 225, 255),
    "BALL_FLOW": (120, 230, 120),
}


def team_edges(P):
    """Same-team edges for one frame. P: (k, 2) metres (no NaN). Returns
    list of (i, j, type, dist)."""
    out = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            d = float(np.linalg.norm(P[i] - P[j]))
            if d < CROWD_M:
                out.append((i, j, "CROWD", d))
            elif d <= SUPPORT_M:
                out.append((i, j, "SUPPORT", d))
    return out


def mark_edges(P_us, P_opp):
    """Cross-net marking edges: both players in their front zone, lateral gap small."""
    out = []
    for i, a in enumerate(P_us):
        if not (NET_Y <= a[1] <= NET_Y + FRONT_ZONE_M):
            continue
        for j, b in enumerate(P_opp):
            if NET_Y - FRONT_ZONE_M <= b[1] <= NET_Y and abs(a[0] - b[0]) <= MARK_DX_M:
                out.append((i, j, "MARK", float(np.linalg.norm(a - b))))
    return out


def at_net(p):
    return abs(float(p[1]) - NET_Y) <= AT_NET_M


# ---------------------------------------------------------------- embedding
FEATURES = [
    "n_visible", "centroid_x", "centroid_y", "spread_x", "spread_y", "hull_area",
    "mean_pair_m", "min_pair_m", "max_nn_m",
    "n_support", "n_crowd", "n_isolated", "n_at_net", "n_front", "n_back",
    "ball_visible", "ball_x", "ball_y", "ball_gap", "ball_owner_depth", "ball_speed",
    "mean_speed", "top2_speed", "bottom4_speed", "mean_vy", "coherence",
    # events (edge births / deaths, possession change, ball turn)
    "ev_support_birth", "ev_support_death", "ev_crowd_birth", "ev_at_net_birth",
    "ev_possession_change", "ev_ball_turn",
]
N_FEAT = len(FEATURES)


def _hull_area(P):
    if len(P) < 3:
        return 0.0
    import cv2
    h = cv2.convexHull(P.astype(np.float32))
    return float(cv2.contourArea(h))


def smooth_positions(P, k=5):
    """Centered moving average over time per slot, NaN-aware. P: (T, S, 2)."""
    T = len(P)
    out = np.full_like(P, np.nan)
    r = k // 2
    for t in range(T):
        win = P[max(0, t - r):t + r + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN slot = absent player
            m = np.nanmean(win, axis=0)
        out[t] = np.where(np.isnan(P[t]), np.nan, m)
    return out


def embed_sequence(P, ball, feet_px, fps):
    """Per-frame DSG embedding for one team.

    P       : (T, S, 2) court metres of our players by slot (NaN = absent)
    ball    : (T, 2) ball image position normalised to 0..1 (NaN = absent)
    feet_px : (T, S, 2) the same players' feet, image position normalised 0..1
    fps     : sampling rate of the rows
    Returns (T, N_FEAT) float32 and per-frame edge sets for event detection.
    """
    T, S = P.shape[:2]
    Ps = smooth_positions(P)
    F = np.zeros((T, N_FEAT), np.float32)
    prev_sup, prev_crowd, prev_net, prev_owner = set(), set(), set(), None
    prev_bv = None
    for t in range(T):
        vis = ~np.isnan(P[t, :, 0])
        idx = np.where(vis)[0]
        Q = P[t, idx]
        f = F[t]
        f[0] = len(idx) / 6.0
        sup, crowd, net = set(), set(), set()
        if len(idx):
            c = Q.mean(0)
            f[1], f[2] = c[0] / 9.0, (c[1] - NET_Y) / 9.0
            f[3], f[4] = Q[:, 0].std(), Q[:, 1].std()
            f[5] = _hull_area(Q) / 81.0
            if len(idx) >= 2:
                D = np.linalg.norm(Q[:, None] - Q[None], axis=-1)
                iu = np.triu_indices(len(idx), 1)
                f[6], f[7] = D[iu].mean(), D[iu].min()
                np.fill_diagonal(D, np.inf)
                nn = D.min(1)
                f[8] = nn.max()
                f[11] = float((nn > ISOLATED_M).sum())
                for i, j, typ, _ in team_edges(Q):
                    (sup if typ == "SUPPORT" else crowd).add((int(idx[i]), int(idx[j])))
            f[9], f[10] = len(sup) / 15.0, float(len(crowd))
            for k_, q in zip(idx, Q):
                if at_net(q):
                    net.add(int(k_))
            f[12] = float(len(net))
            f[13] = float((Q[:, 1] < NET_Y + FRONT_ZONE_M).sum())
            f[14] = float((Q[:, 1] >= 15.0).sum())
        # ball
        b = ball[t]
        owner = None
        if not np.isnan(b[0]):
            f[15], f[16], f[17] = 1.0, b[0], b[1]
            fp = feet_px[t]
            ok = ~np.isnan(fp[:, 0])
            if ok.any():
                # the ball is held above the feet: horizontal image gap decides
                gaps = np.where(ok, np.abs(fp[:, 0] - b[0]), np.inf)
                owner = int(np.argmin(gaps))
                f[18] = float(gaps[owner])
                if not np.isnan(P[t, owner, 1]):
                    f[19] = (P[t, owner, 1] - NET_Y) / 9.0
                if f[18] > 0.06:            # nobody within reach
                    owner = None
            if t > 0 and not np.isnan(ball[t - 1, 0]):
                bv = (b - ball[t - 1]) * fps
                f[20] = float(np.linalg.norm(bv))
                if prev_bv is not None and np.dot(bv, prev_bv) < 0 and np.linalg.norm(prev_bv) > 0.05:
                    f[31] = 1.0
                prev_bv = bv
        else:
            prev_bv = None
        # motion (smoothed positions)
        if t > 0:
            v = (Ps[t] - Ps[t - 1]) * fps
            sp = np.linalg.norm(v, axis=1)
            good = ~np.isnan(sp) & (sp <= MAX_SPEED_MS)
            if good.any():
                s = np.sort(sp[good])[::-1]
                f[21] = s.mean()
                f[22] = s[:2].mean()
                f[23] = s[2:].mean() if len(s) > 2 else 0.0
                f[24] = float(np.nanmean(v[good, 1]))
                mv = v[good].mean(0)
                f[25] = float(np.linalg.norm(mv) / (sp[good].mean() + 1e-6))
        # events
        if t > 0:
            f[26] = len(sup - prev_sup)
            f[27] = len(prev_sup - sup)
            f[28] = len(crowd - prev_crowd)
            f[29] = len(net - prev_net)
            f[30] = float(owner is not None and prev_owner is not None and owner != prev_owner)
        prev_sup, prev_crowd, prev_net = sup, crowd, net
        if owner is not None:
            prev_owner = owner
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- calibration
def ece(prob, y, bins=15):
    """Expected calibration error of the top-class probability."""
    conf = prob.max(1)
    pred = prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def softmax(z, T=1.0):
    z = np.asarray(z, np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    """Temperature that minimises NLL (grid + golden refine, no torch needed)."""
    logits = np.asarray(logits, np.float64)
    y = np.asarray(y)

    def nll(T):
        p = softmax(logits, T)
        return -float(np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    grid = np.exp(np.linspace(math.log(0.05), math.log(20), 200))
    T0 = grid[int(np.argmin([nll(T) for T in grid]))]
    lo, hi = T0 / 1.2, T0 * 1.2
    g = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
    return float((lo + hi) / 2)
