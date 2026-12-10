# DSG: Dynamic Scene Graph, jersey identity and player action timeline

This folder adds three things to the project:

1. **Persistent player identity from jersey numbers.** A graph node is "#19", not a slot or a tracker number.
2. **A Dynamic Scene Graph for every frame** of the analysed video. It has typed edges between our players, the opponents, the ball and the net, with positions in court metres.
3. **A "who did what, when" timeline.** Each row has the jersey number, the time and the action. The timeline goes into the reports and the website.

The DSG also feeds a **temporal tactic model** (GRU over per-frame graph embeddings). This model replaces mean pooling. It was validated leave-one-video-out on the 945 labelled clips, and its probability is temperature-calibrated before it is shown.

## Pipeline

```
PAPER_OUTPUT/cache/cache_<slug>.pkl   (YOLO11m-pose + BoT-SORT + ball detections)
   |  OUTPUTS/bicausal_render.py       players, court homography, ball track, ball touches,
   |                                   touch-order actions (SERVE/RECEPTION/SET/SPIKE/BLOCK/DIG/PASS/FREE BALL)
   |  code/jersey.py                   EasyOCR on torso crops -> track splitting -> roster -> #number per (frame, track)
   |  code/dsg_core.py                 nodes in metres, rule-typed edges, 32-d graph embedding + event features
   |  code/dsg_video.py                per-frame DSG, JUMP AT NET, tactic (calibrated GRU), reports, render
   v
DSG/outputs/<slug>/
   <slug>_dsg.mp4              every frame annotated + side panel (top-down DSG, edge legend, tactic bars, action ticker)
   <slug>_player_actions.csv   time, team, player (#jersey), action, source
   <slug>_dsg_report.txt       roster, action timeline, actions per player, tactic segments, edge statistics
   <slug>_dsg_summary.json     the same, for the website
   <slug>_dsg_frames.jsonl.gz  the graph of every frame: nodes (id, team, x, y, airborne) + typed edges
   <slug>_jersey.json          raw OCR readings, track pieces, roster, labels
```

Run one video, or all cached videos one at a time (8 GB RAM, so no parallel jobs):

```
python DSG/code/dsg_video.py --cache PAPER_OUTPUT/cache/cache_vp2.pkl --render
python DSG/code/run_all.py                 # analysis + render, skips videos already rendered
python DSG/code/train_dsg_lovo.py          # LOVO evaluation + deployed model (~50 min)
python -m pytest fyp/tests/test_dsg.py
```

## The website video (clean style)

The video the website returns (`dsg_video.render(..., style="clean")`) shows only our team, on every frame of the normal camera view and at the source resolution:
- the court box
- a green node at each of our players' feet, with links between all of them
- the ball, with a yellow line to each of our players
- a caption at the bottom: our team's tactic ("Near-side team: Coordinated Attack") and, for 1.5 s after each action, who did it ("Player with jersey #3: SPIKE")

Nothing is drawn for the opponent. A player the detector misses for a few frames keeps their last place for 0.6 s, so the mapping stays continuous. Held places move with the camera when it pans, and are dropped while it zooms. The research view, with both teams, typed edges, jersey tags and the side panel, is `--style panel`.

**Player IDs and jerseys.** Every player keeps their own ID in the analysis ("Player #7", the stitched tracker identity, as on the website's Players tab). The shirt number is a separate field. Reports name the jersey of whoever made each action: "Player with jersey #14 spiked (SPIKE) at 01:23.4".

## Identity: jersey numbers (our team only)

Only our team (near side, the team being coached) is read. Opponents are nodes in the graph without numbers (`OPP1`–`OPP6`) and are not part of the action timeline; their serves, spikes and blocks are in the separate opponent report. Each action in the timeline carries the jersey of the player who made it, read at that moment. If that frame has no reading, the same track's reading nearest in time is used, at most 2 s away.

- **Read.** Every ~0.2 s, each of our tracked players with shoulders and hips visible gets a torso crop. The crop is upscaled 4x and read by EasyOCR, digits only. A reading is kept if it is 1–99, has no leading zero and has confidence ≥ 0.4.
- **Split tracks.** BoT-SORT sometimes passes one track ID from one player to another. A track is cut when two readings in a row agree on a new number. Example: track 1025 in vp2 read "3" and then "19".
- **Roster.** Per team, a number is kept if it makes up at least 3% of the team's readings and comes from a track piece with 2 or more agreeing readings. At most 8 numbers per team (six on court plus libero and substitutes).
- **Fill.** A track with no readings of its own takes the number of the track it was stitched to (same player re-acquired after an occlusion). If two tracks get the same number in one frame, the track with more support keeps it.
- **Unread players.** A player whose number was never read is shown grey as `T<track>`.

Our team shows its back to the camera, so its numbers are read often: in vp2, #2, #3, #5, #6, #14, #19 and #20 each have 400–1,000 readings.

**Jumps at the net.** The floor homography reads raised feet as "further away". At the top of a spike, the vp2 spiker's feet project to Y = 5.6 m, past the net. A player who projects onto the other side is therefore put back on the net line of their own side (at most 5 m). This keeps attackers and blockers in the graph and gives them their JUMP_AT_NET edge.

## Graph

Nodes:
- our players and the opponents: feet mapped through the court homography, metres, X 0..9, Y 0..18
- the ball (image position)
- the net: (4.5, 9)

| edge | rule |
|---|---|
| SUPPORT | two team-mates within 3 m (and not crowding) |
| CROWD | two team-mates closer than 1 m |
| MARK | attacker and blocker across the net: both within 3 m of the net, < 1.5 m apart sideways |
| AT_NET | player within 1.5 m of the net |
| JUMP_AT_NET | at the net and airborne: feet **and** head rise above their level 0.4 s before and after, in live play |
| POSSESSION | ball within reach of the player (ball-nearest player, wrist/head distance) |
| BALL_FLOW | the ball went from one touch's player to the next touch's player |

Per frame, the graph is summarised as a 32-number embedding:
- formation: centroid, spread, hull area, pairwise and nearest-neighbour distances
- edge counts and players at the net, in the front zone and in the back zone
- ball state and the depth of the nearest player
- speeds and movement coherence
- **events**: SUPPORT births and deaths, CROWD births, AT_NET births, possession change, ball turn

## Temporal model and validation

Protocol:
- Leave-one-video-out over 8 videos, 945 clips. Majority baseline: 39.0%.
- Each arm is calibrated by temperature scaling. The temperature is fitted without the test video: inner LOVO for the HGB arms, a held-out training video for the neural arms.

| arm | accuracy | macro-F1 | F1 CA / CD / DS / SB | ECE raw → calibrated |
|---|---|---|---|---|
| mean-pooled DSG + HGB (order-free baseline) | 71.0% | 0.508 | 0.90 / 0.78 / 0.18 / 0.17 | 0.162 → 0.049 |
| DSG event statistics + HGB | 72.5% | 0.540 | 0.89 / 0.82 / 0.23 / 0.22 | 0.145 → 0.049 |
| **DSG + GRU (deployed)** | 70.2% | **0.583** | 0.88 / 0.80 / **0.36 / 0.30** | 0.098 → 0.066 |
| DSG + Transformer | 70.2% | 0.577 | 0.90 / 0.76 / 0.34 / 0.31 | 0.122 → 0.077 |
| reference: v6 HGB features (deployed site model), same folds | 66.5% | 0.518 | 0.78 / 0.76 / 0.19 / 0.35 | 0.170 → 0.055 |
| v6 features + DSG events, HGB | 73.8% | 0.561 | 0.89 / 0.83 / 0.28 / 0.25 | 0.134 → 0.052 |

Reading the results:
- The DSG features beat the v6 features on the same folds.
- Keeping the time order (GRU or Transformer) gives the best macro-F1. Most of the gain is on the two rare classes, where Delayed Support F1 roughly doubles against mean pooling.
- Mean pooling gives slightly higher plain accuracy, because it favours the two frequent classes.
- The deployed model is the GRU (3 seeds averaged) at T = 1.46. Its probability is what the video panel and the report show.

Outputs:
- `results/lovo_results.json`: all metrics, per-video accuracy and the temperature for each fold
- `results/lovo_per_clip.csv`: every clip's prediction
- `results/figures/reliability.png`: calibration curves before and after
- `models/dsg_model.pt` and `models/dsg_model_meta.json`: the deployed model

## Full graph: trained on the clip videos themselves (deployed)

The CSV clips hold only our six players and the ball. To give the model the whole graph, every labelled clip video in `fyp/dataset/` was re-detected with the website's own detectors (`code/extract_clips.py`): YOLO11m-pose + BoT-SORT and the volleyball ball model at 1280 px, 974 clips, 50 min on the RTX 3050. Each frame then got the full embedding (`code/dsg_full.py`): the 32 base numbers plus 13 more:
- opponent formation
- MARK edges
- AT_NET and JUMP_AT_NET per team
- possession by reach (us / them / nobody)
- the closest cross-net pair
- possession-flip and mark-birth events

`code/train_dsg_full.py` runs leave-one-video-out over the 8 labelled videos.

Clips used: 946.
- 26 vp2 clips (rows 343–369 of `labels.csv`, 22:14–29:04) are lost: `videoplayback (2).mp4` itself is corrupt from 22:14 on ("Invalid NAL unit size"), so they cannot be cut again. This is also why the CSV set has 945 clips.
- 2 clips come from "vp10", which has no court model. The 1 vp7 clip is used for training only.

| arm (946 re-detected clips) | accuracy | macro-F1 | F1 CA / CD / DS / SB | ECE raw → calibrated |
|---|---|---|---|---|
| event statistics + HGB, our team only | 74.2% | 0.565 | 0.89 / 0.82 / 0.37 / 0.18 | 0.142 → 0.031 |
| event statistics + HGB, full graph | 75.3% | 0.603 | 0.88 / 0.83 / 0.41 / 0.29 | 0.123 → 0.034 |
| GRU, our team only | 70.9% | 0.587 | 0.89 / 0.77 / 0.43 / 0.26 | 0.082 → 0.061 |
| **GRU, full graph (deployed)** | 72.8% | **0.623** | 0.87 / 0.81 / **0.48 / 0.33** | 0.085 → **0.042** |
| Transformer, full graph | 69.8% | 0.578 | 0.87 / 0.76 / 0.36 / 0.32 | 0.144 → 0.049 |

Findings:
- Adding the opponents, the net, jumps and possession raises macro-F1 by 0.036 (GRU) and 0.038 (HGB) over the our-team-only graph built from the same detections.
- Delayed Support F1 is 0.48, against 0.19 for the old HGB.
- The deployed model is `models/dsg_model.pt`, with `feature_set: "full"` and T = 1.45. The CSV-trained model is kept as `models/dsg_model_csv.pt`.
- Results: `results/lovo_full_results.json`, `results/figures/reliability_full.png`.

## Limits
- Ball-touch actions are rule-based (ball path and touch order), not learned. JUMP AT NET is a DSG rule.
- Jersey OCR fails on far-side players who face away, during occlusions and on motion blur. Those players stay `T<track>`.
- The videos cover the cached 300 s of each match. A full match needs a new detection pass (`OUTPUTS/bicausal_extract.py`).
