<div align="center">

# 🏐 Volleyball Tactical Intelligence

**Team tactics, player actions and jersey identity from a single broadcast camera**

Detect and track every player and the ball, build a **Dynamic Scene Graph** of the court for every frame, recognise the team's tactic each second, and report **which player (by shirt number) did what, and when**.

[![tests](https://github.com/Yeshwanthreddy7/volleyball-tactical-intelligence-fyp/actions/workflows/tests.yml/badge.svg)](https://github.com/Yeshwanthreddy7/volleyball-tactical-intelligence-fyp/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-0b23a9.svg)](https://docs.ultralytics.com/)
[![FastAPI + React](https://img.shields.io/badge/FastAPI-React%2018-009688.svg)](webapp/)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen.svg)](https://volleyballanalyzer.dpdns.org)

[**Live website**](https://volleyballanalyzer.dpdns.org) ·
[**Dynamic Scene Graph**](DSG/README.md) ·
[**Installation**](docs/INSTALLATION.md) ·
[**Usage**](docs/USAGE.md) ·
[**Architecture**](docs/ARCHITECTURE.md) ·
[**Full report**](docs/PROJECT_DOCUMENTATION.md) ·
[**Changelog**](CHANGELOG.md)

<img src="docs/assets/dsg_demo.gif" width="760" alt="Annotated rally: our team's scene graph, the ball linked to every player, and the caption 'Player with jersey #3: SPIKE / Near-side team: Coordinated Attack'">

<sub>Unseen match, website output. Only our team is drawn: a node at each player's feet, links between all of them, the ball linked to every player, and a caption with the player action and the team tactic.</sub>

</div>

---

## Contents

- [What it does](#what-it-does)
- [What you get from one video](#what-you-get-from-one-video)
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Web application](#web-application)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Limitations](#limitations)
- [Team](#team) · [Citation](#citation) · [License](#license) · [References](#references)

---

## What it does

Coaches need fast, objective feedback on how their team plays together. Manual video notation is slow and subjective, and most sports-analytics tools describe single actions or the ball path, not the **collective** behaviour of six players.

This project turns a broadcast match video into a second-by-second tactical reading of **your team** (the near side of the net):

| Team tactic | What it means |
|---|---|
| 🟧 **Coordinated Attack** | Front-court attackers approach fast while base players hold near the net |
| 🟩 **Coordinated Defense** | The team shifts as one rigid unit |
| 🟪 **Delayed Support** | The nearest player reacts late after ball contact |
| 🟦 **Spacing Breakdown** | The formation is too spread out or too clustered |

It also reports every **player action** of your team: SERVE, RECEPTION, SET, SPIKE, BLOCK, DIG, PASS, FREE BALL and JUMP AT NET. Each action carries its time and the **shirt number** of the player who made it. The opponent's serves, spikes and blocks are reported separately.

**Why it is hard.**
- The ball is only 15–20 px wide in 720p video.
- At the net, both teams stand within a metre of each other.
- Broadcasts cut to replays and close-ups.
- Tracker IDs swap during occlusions.
- There is one uncalibrated camera, and it is different in every match.

---

## What you get from one video

<p align="center">
  <img src="docs/assets/dsg_frame_paris.jpg" width="760" alt="Paris 2024 match: our team's scene graph with the caption 'Player with jersey #20: SPIKE / Near-side team: Delayed Support'">
</p>

| Output | Content |
|---|---|
| **Annotated video** | Our team only, on every frame of the normal camera view. It shows the court box, a node at each player's feet, links between all players, and the ball with a line to each player. A caption gives the team tactic and the latest action ("Player with jersey #3: SPIKE"). Players briefly missed by the detector are held, and held positions follow camera pans, so the mapping stays continuous. |
| **Player actions report** (`player_actions.txt/.csv`) | Every action of our players, written as a sentence: "*Player with jersey #14 spiked (SPIKE) at 01:23.4*". Includes the time, jersey, player ID and a per-player summary. |
| **Tactical report** | Tactic timeline with **calibrated** confidence: a call shown at 70% was right about 70% of the time on unseen matches. Each moment has a measured reason: "*Player #6 (jersey #19) was the least in step, 1.8 m from the team's movement*". |
| **Player report** | Per player: own ID, jersey, photo, time on court, distance, top speed, attacks driven, late reactions, spacing errors and impact. |
| **Opponent report** | The opponent's SERVE, SPIKE and BLOCK with times. |
| **Scene-graph export** (`*_dsg_frames.jsonl.gz`) | The graph of every frame: nodes in court metres and typed edges. |
| **Coach assistant** | Ask questions such as "*What did jersey #14 do?*" or "*Why did we lose shape at 0:27?*". It uses Claude Opus 5.5 with tools over the analysis, and falls back to rule-based answers when no API key is set. |

---

## Results

All numbers are **leave-one-video-out (LOVO)**: the test match is never seen in training.

**Data:**
- 971 labelled 1-second clip videos from 8 international matches (`fyp/dataset/`, labels in `fyp/labels.csv`).
- 946 of them are usable. 26 come from a part of `videoplayback (2).mp4` that is corrupt in the source file; the remaining unusable ones have no court model.
- Majority-class baseline: 39.0%.

### Deployed model: Dynamic Scene Graph + GRU

Every clip video was re-detected with the website's own detectors. Each frame was turned into a scene graph of our players, the opponents, the ball and the net. A GRU reads the 29-frame sequence of graph embeddings in time order, and its probabilities are temperature-calibrated.

| Model | Accuracy | Macro-F1 | F1 Attack / Defense / Delayed / Spacing | Calibration error (ECE) |
|---|:---:|:---:|:---:|:---:|
| **DSG + GRU, full graph (deployed)** | 72.8% | **0.623** | 0.87 / 0.81 / **0.48** / 0.33 | **0.042** |
| DSG + event features + HGB, full graph | 75.3% | 0.603 | 0.88 / 0.83 / 0.41 / 0.29 | 0.034 |
| DSG + GRU, our team only | 70.9% | 0.587 | 0.89 / 0.77 / 0.43 / 0.26 | 0.061 |
| DSG + Transformer, full graph | 69.8% | 0.578 | 0.87 / 0.76 / 0.36 / 0.32 | 0.049 |
| HistGradientBoosting on v6 features (previous website model) | 66.5% | 0.518 | 0.78 / 0.76 / 0.19 / 0.35 | 0.055 |

- Adding the opponents, the net, jumps and possession to the graph raises macro-F1 by **+0.036**, compared with a graph of our team only built from the same detections.
- Delayed Support, the hardest class, improves from F1 0.19 to **0.48**.

Details, ablations and reliability plots: [DSG/README.md](DSG/README.md), `DSG/results/`.

### Earlier models (feature CSVs, 948 clips)

| Model | Type | Accuracy | Macro-F1 |
|---|---|:---:|:---:|
| HistGradientBoosting | ML | 67.0% | 0.510 |
| LightGBM | ML | 67.0% | 0.507 |
| XGBoost | ML | 66.7% | 0.519 |
| CatBoost | ML | 64.7% | 0.520 |
| InceptionTime | DL | 61.9% | 0.515 |
| TCN | DL | 51.2% | 0.441 |
| Mamba SSM | DL | 46.1% | 0.390 |
| *Majority class* | baseline | 39.0% | 0.140 |

A 2-class **Attack vs Defense** variant (723 clips) reaches **89.5%** LOVO accuracy with InceptionTime ([BINARY_ATTACK_DEFENSE](BINARY_ATTACK_DEFENSE/README.md)). Full model comparison: [FINALE_OUTPUTS](FINALE_OUTPUTS/README.md).

### Other measured parts

| Part | Result |
|---|---|
| Court calibration | Fit error 0.5–2.4 px on all 11 matches |
| Ball detection | The fine-tuned detector raises ball recall from 16% to 67% |
| Jersey numbers (our team) | 7 shirt numbers read per match on most videos. In vp2, all 48 actions of our players carry a jersey |

---

## How it works

```mermaid
flowchart LR
    V[Broadcast video] --> C[Court calibration<br/>empty-court frame + homography]
    V --> D[Detection + tracking<br/>YOLO11m-pose, BoT-SORT,<br/>volleyball ball model]
    C --> G
    D --> J[Jersey OCR<br/>our team's shirt numbers]
    D --> A[Ball touches<br/>touch order + pose]
    D --> G[Dynamic Scene Graph<br/>per frame, court metres]
    G --> M[GRU over 29 frames<br/>+ temperature calibration]
    J --> R[Reports<br/>who did what, when]
    A --> R
    M --> R
    G --> O[Annotated video]
    M --> O
```

| Stage | Module | Key idea |
|---|---|---|
| Court | `BASEFRAMES/` | An empty-court base frame per match. Court lines are found and fitted to a homography, and the fit is checked against the painted lines. |
| Detection + tracking | `OUTPUTS/bicausal_extract.py` | YOLO11m-pose (17 keypoints) with BoT-SORT for people. A fine-tuned YOLO finds the ball at 1280 px. |
| Teams | `OUTPUTS/bicausal_render.py` | Feet are mapped into court metres. Teams are split by court side, and referees, bench and line judges are dropped. |
| Jersey identity | `DSG/code/jersey.py` | EasyOCR reads the torso crops of our players. A track is split when the number it reads changes, and a roster is voted per match. The player behind each action gets a targeted re-read. |
| Actions | `OUTPUTS/bicausal_render.py`, `DSG/code/dsg_video.py` | Sharp ball-path changes next to a player, plus volleyball touch order and pose, become SERVE / SET / SPIKE / … JUMP AT NET comes from the graph. |
| Dynamic Scene Graph | `DSG/code/dsg_core.py`, `dsg_full.py` | Nodes: our players, opponents, ball and net. Seven rule-typed edges: support, crowd, mark, at net, jump at net, possession, ball flow. Event features: edge births and possession changes. |
| Tactic model | `DSG/code/train_dsg_full.py` | A GRU over 29-frame graph sequences, validated with LOVO and temperature-calibrated before it is shown. |
| Player analysis | `NEW_OUTPUTS/code/player_analytics.py` | Who made each tactic moment happen, and per-player statistics. |
| Website engine | `webapp/backend/app/engine.py` | Runs everything above on an upload and encodes the outputs. |

More detail: [DSG/README.md](DSG/README.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## Quick start

> Full instructions, GPU setup and troubleshooting: **[docs/INSTALLATION.md](docs/INSTALLATION.md)**

**1. Install**

```bash
git clone https://github.com/Yeshwanthreddy7/volleyball-tactical-intelligence-fyp.git
cd volleyball-tactical-intelligence-fyp
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install easyocr==1.7.2 "shapely<2.1"   # jersey numbers (keeps numpy 1.26)
```

**2. Check the install** (no GPU or video needed)

```bash
python -m pytest fyp/tests -q      # expected: 282 passed
```

**3. Analyse a match with the Dynamic Scene Graph**

```bash
# a) detect players and the ball once (GPU recommended) -> cache
python OUTPUTS/bicausal_extract.py "match.mp4" --start 0 --seconds 300 --out cache_match.pkl

# b) scene graph, jersey numbers, tactics, reports and the annotated video
python DSG/code/dsg_video.py --cache cache_match.pkl --render
#    -> DSG/outputs/match/  match_dsg.mp4, match_player_actions.csv, match_dsg_report.txt, ...
#    --style panel  gives the research view (both teams, typed edges, side panel)
```

The match needs a court model: a known venue in `BASEFRAMES/corner_court_detection/labels/`, or run `BASEFRAMES/detect_court_corners.py --video match.mp4`. The website does this automatically.

**4. Retrain and evaluate the scene-graph model**

```bash
python DSG/code/extract_clips.py      # re-detect every labelled clip video (~50 min on an RTX 3050)
python DSG/code/train_dsg_full.py     # LOVO for 5 models; deploys the best if it beats the current one
```

More recipes, including the classic feature pipeline (`fyp/pipeline.py`) and its 13 models: **[docs/USAGE.md](docs/USAGE.md)**.

---

## Web application

`webapp/` runs the full pipeline as a service. Upload a match, follow the progress live, then watch and download the annotated video, the reports and the per-tactic clips, and ask the coach assistant.

**Try it:** [volleyballanalyzer.dpdns.org](https://volleyballanalyzer.dpdns.org) (uploads are analysed on an Azure server).

| Part | Technology |
|---|---|
| Frontend | React 18 + Vite, installable PWA |
| API | FastAPI + Uvicorn, chunked uploads up to 1 GB, upload validation (court and players must be visible) |
| Database | MongoDB 7, with an automatic JSON-file fallback |
| Engine | Court calibration → detection → Dynamic Scene Graph + jersey OCR + calibrated GRU → clean annotated video → reports |
| Outputs | Annotated MP4 (original / 720p / 480p / 360p with the original audio), tactical, player-actions, player and opponent reports (TXT / CSV / JSON), per-tactic clips |
| Coach assistant | Claude Opus 5.5 (`claude-opus-5-5`) through the Anthropic SDK tool runner, with tools over the analysis and a coaching knowledge base. Rule-based answers when no `ANTHROPIC_API_KEY` is set |
| Delivery | Local site with the GPU, Windows desktop app and installer, Docker, Azure VM with Caddy HTTPS, static portal on Vercel |

```bash
pip install -r webapp/backend/requirements.txt
webapp\run_website.bat            # Windows -> http://volleyballtactics.localhost
# or: cd webapp/backend && uvicorn app.main:app --port 8000
```

Deploying: [webapp/DEPLOY.md](webapp/DEPLOY.md) and `webapp/azure/deploy_azure.ps1`. That script builds the image with `docker build --network=host` on a `python:3.12-slim-bookworm` base: the newer Debian image's TLS handshake to PyPI times out from the VM.

---

## Project structure

```text
volleyball-tactical-intelligence-fyp/
├── DSG/                      Dynamic Scene Graph (deployed)
│   ├── code/                 graph core, jersey OCR, video analysis + renderer,
│   │                         clip re-detection, LOVO training, batch runner
│   ├── models/               dsg_model.pt (full-graph GRU) + metadata
│   ├── results/              LOVO results, per-clip predictions, reliability plots
│   └── outputs/<match>/      reports, player actions, graph exports, jersey reads
├── webapp/                   FastAPI backend, React frontend, coach assistant,
│                             desktop app, installer, Docker / Azure deployment
├── fyp/                      Core library: classic pipeline, court, tracking, teams,
│   │                         features, 13 classifiers, training scripts
│   ├── tests/                282 unit tests
│   ├── labels.csv            Human labels: video, timestamp, tactic
│   └── volleyball_best.pt    Fine-tuned YOLO ball detector
├── OUTPUTS/                  Detection extractor, player/ball/touch/action rules
├── NEW_OUTPUTS/code/         Player analytics, live-play mask, ball continuity
├── BASEFRAMES/               Empty-court base frames + automatic court detection
├── training_csv_v5_full/     Per-clip feature CSVs (classic models)
├── ml_models_v6/ mamba_v4_*.pt ALL_13_MODELS/   Classic ML + deep models
├── BINARY_ATTACK_DEFENSE/    2-class Attack/Defense models
├── FINALE_OUTPUTS/ v7_tactical/   13-model comparison, full-match run
├── docs/                     Installation, usage, architecture, methodology, report
├── reproduce.py              Regenerates the classic metrics and figures
└── CHANGELOG.md · CONTRIBUTING.md · CITATION.cff · LICENSE · .github/
```

**Not in the repository** (GitHub size limits):
- The source match videos and the rendered annotated videos (`*.mp4`).
- Detection caches and state pickles; they can be rebuilt with the commands above.
- Stock YOLO weights, which Ultralytics downloads automatically.
- The `extra_trees.joblib` models (over 100 MB). They are attached to the [v1.0.0 release](https://github.com/Yeshwanthreddy7/volleyball-tactical-intelligence-fyp/releases/tag/v1.0.0).

---

## Documentation

| Document | Purpose |
|---|---|
| [DSG/README.md](DSG/README.md) | Dynamic Scene Graph, jersey identity, website video, LOVO results |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | Install for the pipeline, web app and Docker, with checks and troubleshooting |
| [docs/USAGE.md](docs/USAGE.md) | Analysing videos, reading outputs, switching models, Python API, training |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Stages, modules, data contracts, REST API, design decisions |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Formal specification of every stage |
| [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) | Full project report |
| [docs/Technical_Review_and_QA.md](docs/Technical_Review_and_QA.md) | Every bug, root cause, evidence and fix |
| [CHANGELOG.md](CHANGELOG.md) | What changed, release by release |

---

## Testing and reproducibility

```bash
python -m pytest fyp/tests -q      # 282 tests, CPU only, ~30 s
python reproduce.py                # classic metrics/figures; non-zero exit if a claim fails
python DSG/code/train_dsg_full.py  # scene-graph LOVO results (DSG/results/lovo_full_results.json)
```

- The test suite runs on every push through [GitHub Actions](.github/workflows/tests.yml).
- Many tests replay real failures: half-court homography, ID switches across jersey numbers, slot starvation, detector blindness.
- Each model is validated with LOVO only. Calibration temperatures are fitted without the test match.
- Every model stores the extraction settings it was trained with, and they are checked at inference.

---

## Limitations

| Limitation | Notes |
|---|---|
| Labels come from one annotator | The true ceiling is unknown. A second-annotator pass (`fyp/annotate.py`) would measure agreement. |
| Delayed Support and Spacing Breakdown are rare (~110 clips each) | They are the weakest classes (F1 0.48 / 0.33) and are marked "less reliable" in the reports. |
| 8 labelled matches | Cross-camera drift is the main error source. More broadcasters and camera angles would help most. |
| Jersey numbers need the player's back toward the camera | Our team usually faces away and is read well. Steep or cut-off camera views (e.g. vp1) leave about half of the actions without a number. |
| Player actions are rule-based | Touches come from the ball path and touch order, not from a trained action model. |
| Camera zooms | The court box and held positions assume the main broadcast view. While the camera zooms, only freshly detected players are drawn. |

---

## Team

**Final Year Project — Group 56**, Department of Computer Science and Engineering

| Member | Roll number |
|---|---|
| Keshavramprakash D | CB.SC.U4CSE23425 |
| K. Surya Sekhar | CB.SC.U4CSE23420 |
| G. Bharath Chandra | CB.SC.U4CSE23415 |
| V. Punith Sai | CB.SC.U4CSE23768 |
| U. Yeshwanth Kumar Reddy | CB.SC.U4CS23453 |

**Guide:** Dr. Divya Singh, Assistant Professor, Department of CSE

---

## Citation

If you use this work, please cite it (GitHub also offers **"Cite this repository"** from [CITATION.cff](CITATION.cff)):

```bibtex
@software{volleyball_tactical_intelligence_2026,
  title   = {Volleyball Tactical Intelligence: Team Tactics, Player Actions and Jersey Identity from Broadcast Video},
  author  = {D, Keshavramprakash and K., Surya Sekhar and G., Bharath Chandra and V., Punith Sai and U., Yeshwanth Kumar Reddy},
  year    = {2026},
  url     = {https://github.com/Yeshwanthreddy7/volleyball-tactical-intelligence-fyp}
}
```

## License

Released under the [MIT License](LICENSE). The project depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0). The fine-tuned ball detector `fyp/volleyball_best.pt` is derived from it and follows that licence. Jersey reading uses [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, commit style and the pull-request checklist.

## References

- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation* (GRU). EMNLP
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks* (temperature scaling). ICML
- Ji, J., Krishna, R., Fei-Fei, L. & Niebles, J. C. (2020). *Action Genome: Actions as Compositions of Spatio-temporal Scene Graphs.* CVPR
- Aharon, N. et al. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.* arXiv:2206.14651
- Ismail Fawaz, H. et al. (2020). *InceptionTime: Finding AlexNet for Time Series Classification.* Data Mining and Knowledge Discovery
- Gu, A. & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752
- Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS Datasets and Benchmarks
- Jocher, G. et al. *Ultralytics YOLO.* https://docs.ultralytics.com
