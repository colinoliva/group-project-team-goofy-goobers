#!/usr/bin/env python3
"""Curated summary of the live-hardware recording sessions, for the testing report.

The raw sessions (`src/implementation/data/`) are git-ignored and are NOT committed. This script reads
the local `meta.json`, `chunk_*.npz` (frame numbers only) and the runner `*.manifest.json` files and
writes a small JSON + Markdown summary that contains only reportable facts: no people names,
serial ports, absolute paths or raw radar points.

    python3 validation/summarize_hardware_sessions.py

Output: validation/results/hardware_evidence_<date>.json and .md
"""
import argparse
import datetime
import glob
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MIN_FPS = 5.0          # same limit run_tracking_ab_test.py uses to invalidate a trial (a sensor below this is unhealthy)
FPS_EXPECTED = 8.0     # run_holdout_collection.py warns below this (healthy is about 9.5 fps)


def frame_gaps(session_dir):
    """Per sensor: frame numbers seen, and frame-counter gaps (numbered by the radar, never recorded)."""
    numbers = {}
    for chunk in sorted(glob.glob(str(session_dir / "chunk_*.npz"))):
        with np.load(chunk, allow_pickle=False) as c:
            for s, f in zip(c["sensor"].tolist(), c["frame"].tolist()):
                numbers.setdefault(int(s), []).append(int(f))
    out = {}
    for s, nums in numbers.items():
        nums = np.sort(np.array(nums, dtype=np.int64))
        gaps = np.diff(nums)
        out[s] = int(np.clip(gaps - 1, 0, None).sum())
    return out


def load_manifests(data_dir):
    """session name -> trial info (runner status, closing, exit code, sensor problems, marks)."""
    info, shakedowns = {}, []
    for path in sorted(glob.glob(str(data_dir / "*.manifest.json"))):
        m = json.loads(Path(path).read_text())
        kind = Path(path).name.split("_")[0]
        for t in m.get("trials", []):
            if not t.get("session_name"):
                continue
            review = t.get("post_hoc_review") or {}
            rec = {"manifest": Path(path).name, "trial": t.get("id"), "runner_status": t.get("status"),
                   "recording_closed": t.get("recording_closed"), "viewer_exit_code": t.get("viewer_exit_code"),
                   "sensor_problems": t.get("sensor_problems", t.get("sensor_warnings", [])),
                   "go_done_marks_recorded": t.get("go_done_recorded"),
                   "post_hoc_status": review.get("post_hoc_status"),
                   "excluded_from_analysis": review.get("excluded_from_ab_analysis")}
            info[t["session_name"]] = rec
            if kind == "shakedown":
                shakedowns.append({**rec, "session": t["session_name"],
                                   "interval_duration_s": (t.get("interval") or {}).get("duration_s"),
                                   "audio_check_heard": (m.get("audio_check") or {}).get("heard"),
                                   "excluded_from_holdout": t.get("excluded_from_holdout")})
    return info, shakedowns


def summarize(data_dir):
    manifests, shakedowns = load_manifests(data_dir)
    rows = []
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta_text = (d / "meta.json").read_text()
        meta = json.loads(meta_text)
        closed = "end_epoch" in meta
        duration = (meta["end_epoch"] - meta["start_epoch"]) if closed else None
        frames = {int(k): v for k, v in (meta.get("frames_by_sensor") or {}).items()}
        gaps = frame_gaps(d)
        fps = {s: (n / duration if duration else None) for s, n in frames.items()}
        dropped_pct = {s: (100.0 * gaps.get(s, 0) / (n + gaps.get(s, 0)) if n else None) for s, n in frames.items()}
        mf = manifests.get(d.name)
        min_fps = min((v for v in fps.values() if v is not None), default=None)
        sensors_live = sorted(s for s, n in frames.items() if n > 0)
        rows.append({
            "session": d.name, "scenario": meta.get("scenario") or "", "start_iso": meta.get("start_time", meta.get("start_iso")),
            "config": meta.get("cfg_file", ""), "git_commit": (meta.get("git_commit") or "")[:7],
            "recording_closed_cleanly": closed, "duration_s": duration, "frame_count": meta.get("frame_count"),
            "sensors_with_frames": len(sensors_live),
            "frames_by_sensor": frames, "fps_by_sensor": fps, "frame_counter_gaps_by_sensor": gaps,
            "frame_gap_percent_by_sensor": dropped_pct,
            "min_sensor_fps": min_fps,
            "sensor_health": ("no data" if min_fps is None else
                              "unhealthy: a sensor below %.0f fps" % MIN_FPS if min_fps < MIN_FPS else
                              "ok (all sensors >= %.0f fps)" % FPS_EXPECTED if min_fps >= FPS_EXPECTED else
                              "marginal (a sensor between %.0f and %.0f fps)" % (MIN_FPS, FPS_EXPECTED)),
            "runner_manifest": mf, "meta_json_sha256_12": hashlib.sha256(meta_text.encode()).hexdigest()[:12]})
    return rows, shakedowns


def git_commit():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True)
    return out.stdout.strip()


def f(v, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f}"


def render_md(doc):
    s, rows = doc["summary"], doc["sessions"]
    L = [f"# Hardware evidence summary, {doc['generated_date']}", ""]
    L.append("**This file is generated from LOCAL, git-ignored raw recording sessions "
             "(`src/implementation/data/`). The raw data is not in the repository, so the numbers below cannot be "
             "re-derived from GitHub alone.** Each session carries the first 12 hex characters of the SHA-256 of "
             "its `meta.json`, so the author can match this summary to the local files.")
    L.append("")
    L.append("Generated by `validation/summarize_hardware_sessions.py` (do not edit by hand). "
             "It contains no people names, serial ports, absolute paths or raw radar points.")
    L.append("")
    L.append("## Summary")
    L.append("")
    L.append(f"- Live hardware sessions available locally: **{s['sessions_total']}** "
             f"({s['sessions_closed_cleanly']} closed cleanly with a recorded end time and frame count)")
    L.append(f"- Sessions in which all 3 radars delivered frames: **{s['sessions_with_3_radars']}** "
             f"(sensor count taken from `frames_by_sensor` in each `meta.json`)")
    L.append(f"- Radar setup: 3 TI IWR6843AOPEVM sensors fused in one world frame, "
             f"config `{', '.join(s['configs'])}`")
    L.append(f"- Total recorded: {s['total_minutes']:.1f} minutes, {s['total_frames']} frames")
    L.append(f"- Per-sensor fps over the {s['healthy_sessions_n']} sessions with every sensor at or above "
             f"{MIN_FPS:.0f} fps: median {f(s['healthy_fps_median'], 2)}, range "
             f"{f(s['healthy_fps_min'], 2)} to {f(s['healthy_fps_max'], 2)}")
    L.append("- Longest sessions: " + "; ".join(
        f"`{r['session']}` ({r['duration_s']:.1f} s)" for r in s['longest_sessions']))
    L.append("")
    L.append("## Sessions")
    L.append("")
    L.append("| Session | Scenario | Duration (s) | Sensors | Frames per sensor | fps per sensor | "
             "Frame gaps per sensor (% of expected) | Closed | Runner status / exit | Sensor health |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        keys = sorted(r["frames_by_sensor"])
        mf = r["runner_manifest"]
        runner = "no manifest (recorded before the runners)" if not mf else (
            f"{mf['runner_status']} / exit {mf['viewer_exit_code']}"
            + (f"; post-hoc review: **{mf['post_hoc_status']}, excluded from analysis**"
               if mf.get("post_hoc_status") else ""))
        L.append(f"| `{r['session']}` | {r['scenario'] or 'n/a'} | {f(r['duration_s'])} | {r['sensors_with_frames']} | "
                 + " / ".join(str(r["frames_by_sensor"][k]) for k in keys) + " | "
                 + " / ".join(f(r["fps_by_sensor"][k], 2) for k in keys) + " | "
                 + " / ".join(f"{r['frame_counter_gaps_by_sensor'].get(k, 0)} ({f(r['frame_gap_percent_by_sensor'][k])}%)"
                              for k in keys) + " | "
                 + ("yes" if r["recording_closed_cleanly"] else "NO") + f" | {runner} | {r['sensor_health']} |")
    L.append("")
    L.append("Sensor order in the lists is sensor index 0, 1, 2 (S1, S2, S3). "
             "\"Frame gaps\" are radar frame numbers that never reached the recorder (counter gaps), "
             "counted the same way as `session_stats.py`.")
    L.append("")
    L.append("## Shakedown verification (collection mechanism only, not detection accuracy)")
    L.append("")
    if not doc["shakedowns"]:
        L.append("- No shakedown manifests found.")
    for sh in doc["shakedowns"]:
        L.append(f"- `{sh['manifest']}` (session `{sh['session']}`): runner status **{sh['runner_status']}**, "
                 f"recording closed: {sh['recording_closed']}, viewer exit code {sh['viewer_exit_code']}, "
                 f"sensor problems: {sh['sensor_problems'] or 'none'}, go/done marks recorded: "
                 f"{sh['go_done_marks_recorded']}, GO-DONE interval {f(sh['interval_duration_s'])} s, "
                 f"spoken-cue audio check heard: {sh['audio_check_heard']}, "
                 f"excluded from the holdout set: {sh['excluded_from_holdout']}")
    L.append("")
    L.append("These shakedown records show that the recording, marks, closing and sensor-health checks worked. "
             "They say nothing about detection or tracking accuracy.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.extend([
        "- Raw sessions are local and git-ignored; this summary is the only committed trace of them.",
        "- A recording that closed cleanly and kept about 9.5 fps shows the acquisition and recording chain worked; "
        "it is not a pass/fail test of human detection.",
        "- Most sessions are one person and one room; this is not a statistical accuracy result.",
        "- `20261202_234454_walk` had a dead sensor (S1 at about 3.4 fps) and is listed above for completeness; "
        "the post-hoc review in its manifest excludes it from analysis.",
        "- Sessions before the A/B runners have no manifest, so their runner status is not available.",
    ])
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(REPO / "src" / "implementation" / "data"))
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"no local sessions at {data_dir} (they are git-ignored; run on the machine that recorded them)")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, shakedowns = summarize(data_dir)
    closed = [r for r in rows if r["recording_closed_cleanly"]]
    healthy = [r for r in closed if r["min_sensor_fps"] is not None and r["min_sensor_fps"] >= MIN_FPS]
    fps_all = [v for r in healthy for v in r["fps_by_sensor"].values() if v is not None]
    summary = {
        "sessions_total": len(rows), "sessions_closed_cleanly": len(closed),
        "sessions_with_3_radars": sum(r["sensors_with_frames"] == 3 for r in rows),
        "configs": sorted({r["config"] for r in rows if r["config"]}),
        "total_minutes": sum(r["duration_s"] or 0 for r in closed) / 60,
        "total_frames": sum(r["frame_count"] or 0 for r in closed),
        "healthy_sessions_n": len(healthy),
        "healthy_fps_median": float(np.median(fps_all)) if fps_all else None,
        "healthy_fps_min": min(fps_all) if fps_all else None, "healthy_fps_max": max(fps_all) if fps_all else None,
        "longest_sessions": sorted(closed, key=lambda r: -(r["duration_s"] or 0))[:2]}
    summary["longest_sessions"] = [{"session": r["session"], "duration_s": r["duration_s"]}
                                   for r in summary["longest_sessions"]]
    date = datetime.date.today().strftime("%Y%m%d")
    doc = {"generated_date": date, "generated_at": datetime.datetime.now().astimezone().isoformat(),
           "generated_from": "local, git-ignored raw sessions (src/implementation/data); raw data not committed",
           "command": "python3 validation/summarize_hardware_sessions.py", "repo_commit": git_commit(),
           "host_python": platform.python_version(), "summary": summary,
           "shakedowns": shakedowns, "sessions": rows}
    stem = out_dir / f"hardware_evidence_{date}"
    Path(str(stem) + ".json").write_text(json.dumps(doc, indent=1, default=str))
    Path(str(stem) + ".md").write_text(render_md(doc))
    print("wrote", str(stem) + ".json", "and .md")


if __name__ == "__main__":
    main()
