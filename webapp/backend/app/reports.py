"""Plain-text (Notepad-friendly), CSV and JSON reports for one analysis.

One report per video, matching the annotated video exactly:
  * tactical_report  - your team (near side): when it was in Coordinated
                       Attack, Coordinated Defense, Delayed Support or Spacing
                       Breakdown, with timestamps and confidence. These are the
                       moments captioned in the video.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

TACTICS = ["Coordinated Attack", "Coordinated Defense", "Delayed Support", "Spacing Breakdown"]  # = new_render.SHOWN_TACTICS
OPP_ACTIONS = ["SERVE", "SPIKE", "BLOCK"]
TACTIC_MEANING = {
    "Coordinated Attack": "fast approach by front-court attackers, base players held near the net",
    "Coordinated Defense": "the team shifts as a rigid unit",
    "Delayed Support": "the nearest player reacts late after ball impact",
    "Spacing Breakdown": "structural failure - formation too spread or too clustered",
}
RULE = "=" * 78
THIN = "-" * 78


def ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h:d}:{m:02d}:{s:05.2f}" if h else f"{m:02d}:{s:05.2f}"


def summarise(result: dict) -> dict:
    opp = Counter(e["action"] for e in result["events"])
    segs = result["tactics"]["segments"]
    called = sum(s["end"] - s["start"] for s in segs)
    tac = {}
    for t in TACTICS:
        ss = [s for s in segs if s["tactic"] == t]
        dur = sum(s["end"] - s["start"] for s in ss)
        tac[t] = {"segments": len(ss), "seconds": round(dur, 2),
                  "share": round(dur / called, 4) if called else 0.0,
                  "avg_confidence": round(sum(s["confidence"] for s in ss) / len(ss), 4) if ss else 0.0}
    v = result["video"]
    return {
        "opponent_actions": {a: opp[a] for a in OPP_ACTIONS},
        "opponent_total": sum(opp.values()),
        "tactic_segments": len(segs),
        "live_seconds": round(called, 2),
        "analysed_seconds": round(v["analysed_end"] - v["analysed_start"], 2),
        "tactics": tac,
        "dominant_tactic": max(TACTICS, key=lambda t: tac[t]["seconds"]) if segs else None,
    }


def _header(title: str, result: dict, video_name: str) -> list[str]:
    v = result["video"]
    court = result["court"]
    if court["method"] == "auto":
        cal = f"automatic ({', '.join(court['lines'])})"
    elif court["method"] == "known venue":
        cal = f"known venue, verified court lines ({court.get('venue')})"
    else:
        cal = "generic end-court model (court lines not found)"
    return [
        RULE, title.center(78), "Volleyball Tactical Analysis  -  volleyballtacticalanalyze.com".center(78), RULE,
        f"Video            : {video_name}",
        f"Analysed part    : {ts(v['analysed_start'])} - {ts(v['analysed_end'])}"
        f"   ({v['analysed_end'] - v['analysed_start']:.1f} s, {v['fps']:.2f} fps, {v['width']}x{v['height']})",
        "Your team        : near side of the net (bottom of the picture, blue)",
        "Opponent         : far side of the net (top of the picture, red)",
        f"Court calibration: {cal}",
        f"Generated        : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
    ]


def tactical_report_txt(result: dict, video_name: str) -> str:
    s = result["summary"]
    segs = result["tactics"]["segments"]
    L = _header("TEAM TACTICAL REPORT  -  YOUR TEAM (NEAR SIDE)", result, video_name)
    from . import coach
    L += ["COACH SUMMARY", THIN] + [ln for para in coach.rule_summary(result).splitlines()
                                    for ln in _wrap("  " + para, 78, "    ")] + [""]
    L += ["SUMMARY", THIN,
          f"  {'TACTIC':<22}{'SEGMENTS':>9}{'TIME (s)':>11}{'SHARE':>9}{'AVG CONF.':>12}", THIN]
    for name in TACTICS:
        x = s["tactics"][name]
        L.append(f"  {name:<22}{x['segments']:>9}{x['seconds']:>11.1f}{x['share'] * 100:>8.1f}%"
                 f"{x['avg_confidence'] * 100:>11.1f}%")
    L += [THIN,
          f"  Dominant tactic      : {s['dominant_tactic'] or '-'}",
          f"  Tactic time          : {s['live_seconds']:.1f} s of {s['analysed_seconds']:.1f} s analysed",
          "  Same moments as the captions in the annotated video. Nothing is reported between",
          "  rallies, in replays or with fewer than 3 of your players visible; every other",
          "  moment gets the most likely tactic, with its confidence.",
          "",
          "WHAT THE TACTICS MEAN", THIN]
    for name in TACTICS:
        L.append(f"  {name:<20}: {TACTIC_MEANING[name]}")
    L += ["", "TIMELINE  (times are positions in the original video)", THIN,
          f"  {'#':>4}  {'FROM':<10} {'TO':<10} {'LENGTH':>7}  {'TACTIC':<21} {'CONF.':>6}", THIN]
    if not segs:
        L.append("  No clear team tactic was found in this part of the video.")
    for i, g in enumerate(segs, 1):
        star = " *" if g["tactic"] in ("Delayed Support", "Spacing Breakdown") else ""
        L.append(f"  {i:>4}  {ts(g['start']):<10} {ts(g['end']):<10} {g['end'] - g['start']:>6.1f}s"
                 f"  {g['tactic']:<21} {g['confidence'] * 100:>5.0f}%{star}")
        if g.get("why"):
            L += _wrap("        WHY: " + g["why"], 78, "             ")
    L += ["", THIN, "Notes",
          "  * All four tactics are reported, exactly as captioned in the annotated video.",
          "    Click a time to play the video from that moment.",
          "  * Model: a GRU over the full Dynamic Scene Graph (your players and the opponents in",
          "    court metres, the ball, the net, typed edges: support, crowd, mark, at net, jump at",
          "    net, possession) in 29-frame (about 1 s) windows sliding every 1/3 s, smoothed,",
          "    with a minimum length of 0.8 s per call.",
          "  * CONF. is the CALIBRATED probability (temperature scaling): a call shown at 70% was",
          "    right about 70% of the time on videos the model never saw.",
          "  * Leave-one-video-out on 946 re-detected clips: accuracy 72.8%, macro F1 0.62 (F1",
          "    Coordinated Attack 0.87, Coordinated Defense 0.81, Delayed Support 0.48, Spacing",
          "    Breakdown 0.33). Rows marked (*) are less reliable: check them by eye.",
          RULE]
    return "\r\n".join(L) + "\r\n"


def opponent_report_txt(result: dict, video_name: str) -> str:
    s = result["summary"]
    ev = result["events"]
    L = _header("OPPONENT ACTION REPORT  -  SERVE / SPIKE / BLOCK", result, video_name)
    L += ["SUMMARY", THIN] + [f"  {a:<8}: {s['opponent_actions'][a]}" for a in OPP_ACTIONS] + [
        f"  {'TOTAL':<8}: {s['opponent_total']}",
        "  Only the opponent's serves, spikes and blocks are reported; their other touches are ignored.",
        "", "TIMELINE  (times are positions in the original video)", THIN,
        f"  {'#':>4}  {'TIME':<10} {'ACTION':<8} {'PLAYER':<8}", THIN]
    if not ev:
        L.append("  No opponent serve, spike or block was detected in the analysed part of the video.")
    for i, e in enumerate(ev, 1):
        pid = f"#{e['player_track_id']}" if e["player_track_id"] >= 0 else "-"
        L.append(f"  {i:>4}  {ts(e['time']):<10} {e['action']:<8} {pid:<8}")
    L += ["", THIN, "Notes",
          "  * Actions come from ball-touch events (sharp changes in the ball path next to a player),",
          "    the volleyball touch order and pose (contact above the head).",
          "  * PLAYER is the tracker id of the opponent player (opponents are not marked in the video).",
          RULE]
    return "\r\n".join(L) + "\r\n"


def _wrap(text: str, width: int, indent: str) -> list[str]:
    import textwrap
    return textwrap.wrap(text, width, subsequent_indent=indent) or [""]


def player_report_txt(result: dict, video_name: str) -> str:
    players = sorted(result.get("players", []), key=lambda p: -p["seconds_on_court"])
    L = _header("PLAYER PERFORMANCE REPORT  -  YOUR TEAM (NEAR SIDE)", result, video_name)
    if not players:
        L += ["  No player could be tracked long enough in this part of the video.", RULE]
        return "\r\n".join(L) + "\r\n"
    L += ["PLAYERS", THIN,
          f"  {'PLAYER':<9}{'JERSEY':>7}{'ON COURT':>9}{'DIST.':>8}{'TOP SPD':>10}{'ATTACKS':>9}{'DEFENCES':>10}"
          f"{'LATE':>6}{'GAPS':>6}{'IMPACT':>10}", THIN]
    for p in players:
        jer = f"#{p['jersey']}" if p.get("jersey") is not None else "-"
        L.append(f"  {p.get('label', '#%s' % p['id']):<9}{jer:>7}{p['seconds_on_court']:>8.0f}s{p['distance_m']:>7.0f}m{p['top_speed']:>7.1f}m/s"
                 f"{p['attacks_driven']:>9}{p['defences_in']:>10}{p['late_reactions']:>6}{p['spacing_errors']:>6}"
                 f"{p['impact']:>10}")
    L += [THIN, "", "PLAYER BY PLAYER", THIN]
    segs = result["tactics"]["segments"]
    for p in players[:8]:
        good = [g for g in segs if p["id"] in g.get("credit", []) and g["tactic"] == "Coordinated Attack"]
        bad = [g for g in segs if p["id"] in g.get("fault", [])]
        jer = f", jersey #{p['jersey']}" if p.get("jersey") is not None else ""
        L.append(f"  Player {p.get('label', '#%s' % p['id'])}{jer}  (impact {p['impact']}, {p['impact_score']:+.1f} per minute)")
        if good:
            L += _wrap("    Strength: drove the attack at " + ", ".join(ts(g["start"]) for g in good[:6]), 78, "      ")
        if bad:
            L += _wrap("    Work on: " + "; ".join(f"{ts(g['start'])} {g['tactic']}" for g in bad[:6]), 78, "      ")
        if not good and not bad:
            L.append("    No attack led and no fault recorded in this clip.")
        L.append("")
    L += [THIN, "Notes",
          "  * PLAYER is the player's own ID in this analysis (see the picture on the website);",
          "    JERSEY is the shirt number read from the back of the shirt ('-' = not readable).",
          "  * Attacks: times the player was one of the two fastest towards the net in a",
          "    Coordinated Attack. Late/Gaps: times named in Delayed Support / Spacing Breakdown",
          "    (those two calls are less reliable - check them in the video).",
          "  * Impact: +1 per attack driven, +0.5 per defence, -1 per late reaction or gap,",
          "    -0.5 when out of step in a defence; shown per minute on court.",
          RULE]
    return "\r\n".join(L) + "\r\n"


def player_actions_txt(result: dict, video_name: str) -> str:
    """Who did what, and when: every detected action with the player's jersey number."""
    acts = result.get("player_actions", [])
    dsg = result.get("dsg", {})
    roster = dsg.get("roster", {})
    L = _header("OUR PLAYERS  -  JERSEY NUMBER, TIME, ACTION", result, video_name)
    L += [f"  Our jersey numbers read: {', '.join('#%d' % n for n in roster.get('us', [])) or '-'}",
          "", "TIMELINE  (times are positions in the original video)", THIN,
          f"  {'#':>4}  {'TIME':<10} {'JERSEY':<7} {'ACTION':<12} WHAT HAPPENED", THIN]
    if not acts:
        L.append("  No action by our players was detected in the analysed part of the video.")
    for i, a in enumerate(acts, 1):
        j = f"#{a['jersey']}" if a.get("jersey") is not None else "-"
        text = a.get("text") or f"{a['player']} {a['action']}"
        L += _wrap(f"  {i:>4}  {ts(a['time']):<10} {j:<7} {a['action']:<12} {text}", 78, " " * 37)
    L += ["", "ACTIONS PER PLAYER", THIN]
    for p in dsg.get("players", []):
        L.append(f"  {p['player']:<30} " + ", ".join(
            f"{k} x{v}" for k, v in sorted(p["actions"].items(), key=lambda kv: -kv[1])))
    L += ["", THIN, "Notes",
          "  * Only our team (near side) is listed. JERSEY is the shirt number read from the",
          "    player's back (EasyOCR, digits only) at the moment of the action; '-' = not readable.",
          "    Player #N is the player's own ID in this analysis (as on the Players tab).",
          "  * The opponent's serves, spikes and blocks are in opponent_report.txt.",
          "  * Ball-touch actions (SERVE, RECEPTION, SET, SPIKE, BLOCK, DIG, PASS, FREE BALL) come from",
          "    sharp changes in the ball path next to a player and the volleyball touch order.",
          "  * JUMP AT NET comes from the Dynamic Scene Graph: feet off the floor within 1.5 m of the net.",
          RULE]
    return "\r\n".join(L) + "\r\n"


def write_all(result: dict, out_dir: Path, video_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.get("player_actions") is not None:
        (out_dir / "player_actions.txt").write_text(player_actions_txt(result, video_name), encoding="utf-8")
        with open(out_dir / "player_actions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "seconds", "frame", "team", "player", "jersey", "action", "source"])
            for a in result["player_actions"]:
                w.writerow([ts(a["time"]), f"{a['time']:.2f}", a["frame"], a["team"], a["player"],
                            a["jersey"] if a["jersey"] is not None else "", a["action"], a["source"]])
    (out_dir / "tactical_report.txt").write_text(tactical_report_txt(result, video_name), encoding="utf-8")
    (out_dir / "player_report.txt").write_text(player_report_txt(result, video_name), encoding="utf-8")
    (out_dir / "opponent_report.txt").write_text(opponent_report_txt(result, video_name), encoding="utf-8")
    with open(out_dir / "opponent_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "seconds", "frame", "action", "player_track_id"])
        for e in result["events"]:
            w.writerow([ts(e["time"]), f"{e['time']:.2f}", e["frame"], e["action"], e["player_track_id"]])
    with open(out_dir / "tactical_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["from", "to", "start_seconds", "end_seconds", "tactic", "confidence", "why"])
        for g in result["tactics"]["segments"]:
            w.writerow([ts(g["start"]), ts(g["end"]), f"{g['start']:.2f}", f"{g['end']:.2f}",
                        g["tactic"], f"{g['confidence']:.3f}", g.get("why", "")])
    (out_dir / "tactical_report.json").write_text(json.dumps(
        {"video": video_name, "team": "near side", "model": result["tactics"]["model"],
         "summary": result["summary"]["tactics"], "segments": result["tactics"]["segments"]},
        indent=1), encoding="utf-8")
    (out_dir / "opponent_report.json").write_text(json.dumps(
        {"video": video_name, "team": "far side (opponent)",
         "summary": result["summary"]["opponent_actions"], "events": result["events"]},
        indent=1), encoding="utf-8")
