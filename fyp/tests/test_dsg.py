"""Unit tests for the Dynamic Scene Graph core and the jersey identity logic."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "DSG" / "code"))

import dsg_core as dc  # noqa: E402
import jersey as jy  # noqa: E402


def test_team_edges_types():
    P = np.array([[1.0, 12.0], [1.5, 12.0], [4.0, 12.0], [8.5, 17.0]])
    types = {(i, j): t for i, j, t, _ in dc.team_edges(P)}
    assert types[(0, 1)] == "CROWD"            # 0.5 m apart
    assert types[(1, 2)] == "SUPPORT"          # 2.5 m apart
    assert (0, 3) not in types                 # too far


def test_mark_edges_need_front_zone_and_lateral_match():
    us = np.array([[3.0, 10.0], [3.0, 16.0]])
    opp = np.array([[3.5, 8.0], [8.0, 8.0]])
    marks = [(i, j) for i, j, *_ in dc.mark_edges(us, opp)]
    assert marks == [(0, 0)]


def test_embed_sequence_shape_and_events():
    T = 10
    P = np.full((T, 6, 2), np.nan)
    P[:, 0] = [2.0, 12.0]
    P[:, 1] = [6.0, 12.0]
    P[5:, 1] = [3.0, 12.0]                      # moves into support range at frame 5
    ball = np.full((T, 2), np.nan)
    feet = np.full((T, 6, 2), np.nan)
    F = dc.embed_sequence(P, ball, feet, 30.0)
    assert F.shape == (T, dc.N_FEAT)
    births = F[:, dc.FEATURES.index("ev_support_birth")]
    assert births[5] == 1 and births.sum() == 1


def test_temperature_and_ece():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    logits = np.eye(4)[y] * 6 + rng.normal(0, 3, (400, 4))   # over-confident
    T = dc.fit_temperature(logits, y)
    assert T > 1
    assert dc.ece(dc.softmax(logits, T), y) <= dc.ece(dc.softmax(logits), y) + 1e-9


def test_jersey_split_on_id_switch():
    fps = 30
    # track 7 reads #3 twice, then the tracker hands it to #19
    readings = [(0, 7, 1, 3, 0.9), (30, 7, 1, 3, 0.9), (60, 7, 1, 3, 0.8),
                (90, 7, 1, 19, 0.9), (100, 7, 1, 19, 0.9), (120, 7, 1, 19, 0.9)]
    pieces = jy.split_tracks(readings, fps)
    assert [p["number"] for p in sorted(pieces, key=lambda p: p["a"])] == [3, 19]


def test_action_sentence_names_the_jersey():
    import dsg_video as dv
    a = dict(jersey=14, player="Player #3", action="SPIKE", t=83.4)
    assert dv.action_sentence(a) == "Player with jersey #14 spiked (SPIKE) at 01:23.4"
    a["jersey"] = None
    assert dv.action_sentence(a).startswith("Player #3 (jersey number not read) spiked")
