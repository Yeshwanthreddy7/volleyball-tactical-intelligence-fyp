"""Run the DSG analysis (+ render) on every cached video, one at a time.

One job at a time: the PC has 8 GB RAM and the 1080p/50 fps caches are large.
Videos whose <slug>_dsg.mp4 already exists are skipped.

  python DSG/code/run_all.py              analysis + render for all caches
  python DSG/code/run_all.py --no-render  reports only
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLUGS = ["vp2", "vp1", "vp4", "vp7", "vp8", "vp9", "usa", "vp3", "vp5", "vp6", "plain"]

ap = argparse.ArgumentParser()
ap.add_argument("--no-render", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--reanalyse", action="store_true")
args = ap.parse_args()
for slug in (args.only.split(",") if args.only else SLUGS):
    cache = ROOT / "PAPER_OUTPUT" / "cache" / f"cache_{slug}.pkl"
    out = ROOT / "DSG" / "outputs" / slug / f"{slug}_dsg.mp4"
    if not cache.exists() or (out.exists() and not args.no_render):
        continue
    cmd = [sys.executable, "-u", str(HERE / "dsg_video.py"), "--cache", str(cache)]
    if not args.no_render:
        cmd.append("--render")
    if args.reanalyse:
        cmd.append("--reanalyse")      # jersey OCR readings stay cached; only the graph/model are redone
    log = ROOT / "DSG" / "logs" / f"{slug}.log"
    print(f"{slug} ...", flush=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{slug} exit {rc}", flush=True)
