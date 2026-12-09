#!/usr/bin/env python3
"""Poster figure: moving points per second for S1, S2, S3 (the dashboard's sensor-health sparkline).

Recorded data only: nothing is smoothed, normalised or generated. Each value is the number of radar
points of one sensor that pass the dashboard's filter (0.3-9 m range, no SNR filter) and have
|Doppler| >= 0.1 m/s, summed over the frames that arrived in one 1 s bin (radar_dash_viewer.timeline_bins).

    python3 validation/make_motion_figure.py            # read the local session, write CSV + figures
    python3 validation/make_motion_figure.py --from-csv  # redraw from the committed CSV only
    # longer variant: 120 s of the long walk (no GO/DONE marks exist for that session, so no shading)
    python3 validation/make_motion_figure.py --session 20261120_205455_walk --start 37 --length 120 \\
        --stem three_sensor_motion_response_long
    # two-people session: whole 300 s, dashed NOMINAL (planned, not recorded) entry marker, evidence files
    python3 validation/make_motion_figure.py --session 20261208_202529_poster_2people_300s --start 0 --length 300 \\
        --nominal-marker 30 "2 people enter" --evidence --stem three_sensor_motion_response_two_people_300s

Needs numpy and matplotlib (matplotlib is a dev-only dependency; not in requirements.txt).
The session (src/implementation/data/) is local and git-ignored, so the first form only works on the
machine that recorded it; the CSV in validation/results/ is what makes the figure reproducible elsewhere.
"""
import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IMPL = REPO / "src" / "implementation"
SESSION = "20261203_004717_shakedown"
WINDOW_START_S, WINDOW_S = 10.0, 60        # seconds after the recording start
VMOVE = 0.1                                # viewer default --vmove
OUT = HERE / "results"
STEM = "three_sensor_motion_response"
NO_MARKS = "recording has no GO/DONE marks"
MARKER_S, MARKER_LABEL = None, ""          # NOMINAL (planned) time marker, never a recorded event; --nominal-marker


def extract():
    sys.path.insert(0, str(IMPL))
    from radar_core import filter_points        # the filter LiveSource.next_frame applies
    d = IMPL / "data" / SESSION
    if not d.is_dir():
        raise SystemExit(f"local session not found: {d} (use --from-csv)")
    meta = json.loads((d / "meta.json").read_text())
    rec = []                                    # (sensor, frame arrival time, moving points kept)
    for chunk in sorted(glob.glob(str(d / "chunk_*.npz"))):
        with np.load(chunk, allow_pickle=False) as z:
            t, sens, counts, pts = z["t"], z["sensor"], z["counts"], z["pts"]
            off = 0
            for i, n in enumerate(counts):
                n = int(n)
                p = pts[off:off + n]
                off += n
                moving = 0
                if n:
                    _, keep = filter_points(p, None, 0.3, 9.0, 0.0)
                    moving = int((np.abs(p[keep, 3].astype(float)) >= VMOVE).sum())
                rec.append((int(sens[i]), float(t[i]), moving))
    rec = np.array(rec)
    a = meta["start_epoch"] + WINDOW_START_S
    series = []
    for k in range(3):
        r = rec[rec[:, 0] == k]
        series.append([int(r[(r[:, 1] >= a + b) & (r[:, 1] < a + b + 1), 2].sum()) for b in range(WINDOW_S)])
    events = {}
    if (d / "events.csv").is_file():
        for line in (d / "events.csv").read_text().splitlines():
            epoch, label = line.split(",", 1)
            events[label.strip()] = float(epoch) - a
    return np.array(series), events.get("go"), events.get("done")


def write_csv(series, go, done):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"# source session {SESSION}, window {WINDOW_START_S:g}-{WINDOW_START_S + WINDOW_S:g} s after recording start",
             "# values = moving points (|Doppler| >= 0.1 m/s, 0.3-9 m) per sensor per 1 s bin; recorded data, not smoothed",
             f"# go_s={go:.2f}" if go is not None else f"# go_s=none ({NO_MARKS})",
             f"# done_s={done:.2f}" if done is not None else "# done_s=none",
             "bin_start_s,S1_moving_pts_per_s,S2_moving_pts_per_s,S3_moving_pts_per_s"]
    if MARKER_S is not None:
        lines.insert(2, f"# nominal_marker_s={MARKER_S:g} label='{MARKER_LABEL}' NOMINAL (planned) time, NOT a recorded "
                        "event (no event mark was recorded)")
    lines += [f"{b},{series[0][b]},{series[1][b]},{series[2][b]}" for b in range(WINDOW_S)]
    (OUT / f"{STEM}.csv").write_text("\n".join(lines) + "\n")


def read_csv():
    global MARKER_S, MARKER_LABEL
    go = done = None
    rows = []
    for line in (OUT / f"{STEM}.csv").read_text().splitlines():
        if line.startswith("# nominal_marker_s="):
            MARKER_S = float(line.split()[1].split("=")[1])
            MARKER_LABEL = line.split("label='")[1].split("'")[0]
        elif line.startswith("# go_s="):
            go = None if line.split("=")[1].startswith("none") else float(line.split("=")[1])
        elif line.startswith("# done_s="):
            done = None if line.split("=")[1].startswith("none") else float(line.split("=")[1])
        elif line and not line.startswith("#") and not line.startswith("bin_start"):
            rows.append([int(x) for x in line.split(",")[1:]])
    return np.array(rows).T, go, done


def plot(series, go, done):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(IMPL))
    from radar_dash_viewer import COL, SENSOR_COLORS      # the dashboard's light-theme colours

    ink, muted = COL["text"], COL["muted"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "pdf.fonttype": 42,
                         "axes.edgecolor": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    n_total = series.shape[1]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.5 if n_total <= 120 else 10.5, 6.4))
    n = series.shape[1]
    x = np.arange(n) + 0.5                                 # each value is the 1 s bin [b, b+1)
    top = int(np.max(series))
    ymax = 48 if top <= 44 else int(np.ceil(top * 1.1 / 10) * 10)   # same scale on all three sensors
    for i, ax in enumerate(axes):
        c = SENSOR_COLORS[i]
        if go is not None and done is not None:
            ax.axvspan(go, done, color="#E6E1D4", lw=0, zorder=0)
        ax.fill_between(x, series[i], 0, color=c, alpha=0.18, lw=0, zorder=2)
        ax.plot(x, series[i], color=c, lw=2.4, solid_joinstyle="round", zorder=3)   # straight segments
        if MARKER_S is not None:                           # planned time, drawn dashed (not a recorded event)
            ax.axvline(MARKER_S, color=ink, lw=1.8, ls=(0, (5, 3)), zorder=4)
        ax.set_xlim(0, n)
        ax.set_ylim(0, ymax)
        ax.set_yticks(range(0, ymax, 20 if ymax <= 60 else 40))
        ax.tick_params(axis="both", labelsize=14, length=4, width=1.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(1.2)
        ax.text(0.8, ymax * 0.93, f"S{i + 1}", color=c, fontsize=20, fontweight="bold", va="top", ha="left", zorder=4)
        if i < 2:
            ax.tick_params(axis="x", length=0)
    if go is not None and done is not None:
        axes[0].text((go + done) / 2, ymax * 1.02, "Walking interval", color=ink, fontsize=15, ha="center", va="bottom")
    if MARKER_S is not None:
        axes[0].text(MARKER_S + n * 0.008, ymax * 1.02, MARKER_LABEL, color=ink, fontsize=15, ha="left", va="bottom")
    axes[-1].set_xticks(range(0, n + 1, 10 if n <= 60 else 20 if n <= 120 else 50))
    axes[-1].set_xlabel("Time (s)", fontsize=16, labelpad=6)
    fig.text(0.035, 0.5, "Moving points/s", rotation=90, ha="center", va="center", fontsize=16, color=ink)
    fig.suptitle("Three-Sensor Motion Response", x=0.5, y=0.985, fontsize=19, fontweight="bold", color=ink)
    note = "Recorded hardware session, 1 s bins; no smoothing. Same y-scale on all sensors."
    if MARKER_S is not None:
        note += f"\nDashed line = planned (nominal) time, {MARKER_S:g} s; no event mark was recorded."
    fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=11, color=muted)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.14 if MARKER_S is None else 0.17, hspace=0.18)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{STEM}.png", dpi=400, facecolor="white")
    fig.savefig(OUT / f"{STEM}.svg", facecolor="white")
    fig.savefig(OUT / f"{STEM}.pdf", facecolor="white")
    plt.close(fig)


def plot_academic(series, caption):
    """Plain Matplotlib look: default fonts and box, thin unfilled lines, same data and y-scale on all panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(IMPL))
    from radar_dash_viewer import SENSOR_COLORS          # same sensor colours as the dashboard

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path", "pdf.fonttype": 42,
                         "axes.linewidth": 0.8, "axes.edgecolor": "black", "axes.grid": False})
    n = series.shape[1]
    ymax = int(np.ceil(int(np.max(series)) * 1.05 / 10) * 10)       # one shared y-range for S1, S2, S3
    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(7, 5.4))
    x = np.arange(n) + 0.5                                 # each value is the 1 s bin [b, b+1)
    for i, ax in enumerate(axes):
        c = SENSOR_COLORS[i]
        ax.plot(x, series[i], color=c, lw=0.9)             # raw 1 s bins, straight segments, no fill
        if MARKER_S is not None:
            ax.axvline(MARKER_S, color="black", lw=0.9, ls="--")
        ax.set_xlim(0, n)
        ax.set_ylim(0, ymax)
        ax.set_yticks(range(0, ymax + 1, 50))
        ax.text(0.01, 0.92, f"S{i + 1}", transform=ax.transAxes, color=c, fontsize=11, fontweight="bold",
                va="top", ha="left")
    if MARKER_S is not None:
        axes[0].text(MARKER_S + n * 0.006, 1.02, MARKER_LABEL, transform=axes[0].get_xaxis_transform(),
                     fontsize=9, ha="left", va="bottom")
    axes[-1].set_xticks(range(0, n + 1, 50))
    axes[-1].set_xlabel("Time (s)")
    fig.supylabel("Moving points/s", fontsize=10)
    fig.suptitle("Three-Sensor Motion Response", fontsize=12)
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8.5, color="#444444")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.14, hspace=0.12)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 400}), ("svg", {}), ("pdf", {})):
        fig.savefig(OUT / f"{STEM}.{ext}", facecolor="white", **kw)
    plt.close(fig)


def window_health(d, meta):
    """Per sensor, inside the analysed window only: frames, fps, longest silence, radar frame-counter gaps."""
    a = meta["start_epoch"] + WINDOW_START_S
    b = a + WINDOW_S
    t_all, s_all, f_all = [], [], []
    for chunk in sorted(glob.glob(str(d / "chunk_*.npz"))):
        with np.load(chunk, allow_pickle=False) as z:
            t_all.append(z["t"]); s_all.append(z["sensor"]); f_all.append(z["frame"])
    t, sens, fnum = np.concatenate(t_all), np.concatenate(s_all), np.concatenate(f_all)
    inside = (t >= a) & (t < b)
    out = {}
    for k in range(3):
        sel = inside & (sens == k)
        tk, fk = np.sort(t[sel]), np.sort(fnum[sel])
        edges = np.concatenate([[a], tk, [b]])              # silence at either end of the window counts too
        per_s = np.bincount(np.clip((tk - a).astype(int), 0, WINDOW_S - 1), minlength=WINDOW_S)
        out[f"S{k + 1}"] = {
            "frames": int(sel.sum()), "fps": round(float(sel.sum()) / WINDOW_S, 2),
            "longest_silence_s": round(float(np.max(np.diff(edges))), 2),
            "seconds_with_fewer_than_5_frames": int((per_s < 5).sum()),
            "radar_frame_counter_gaps": int(np.clip(np.diff(fk) - 1, 0, None).sum())}
    return out


def segment_stats(v):
    v = np.asarray(v)
    return {"mean": round(float(v.mean()), 2), "median": float(np.median(v)), "max": int(v.max()),
            "seconds": int(len(v)), "seconds_with_any_moving_point": int((v > 0).sum()),
            "percent_seconds_with_any_moving_point": round(100.0 * float((v > 0).mean()), 1)}


def write_evidence(series, d, meta, health):
    from summarize_hardware_sessions import MIN_FPS, FPS_EXPECTED
    cut = int(MARKER_S) if MARKER_S is not None else None
    stats = {}
    for i in range(3):
        row = {"whole_window": segment_stats(series[i])}
        if cut:
            row["before_nominal_marker"] = segment_stats(series[i][:cut])
            row["after_nominal_marker"] = segment_stats(series[i][cut:])
        stats[f"S{i + 1}"] = row
    total = series.sum(axis=0)
    stats["all_sensors_summed"] = {"whole_window": segment_stats(total)}
    if cut:
        stats["all_sensors_summed"]["before_nominal_marker"] = segment_stats(total[:cut])
        stats["all_sensors_summed"]["after_nominal_marker"] = segment_stats(total[cut:])
    min_fps = min(h["fps"] for h in health.values())
    verdict = ("unhealthy: a sensor below %.0f fps" % MIN_FPS if min_fps < MIN_FPS else
               "ok (all sensors >= %.0f fps)" % FPS_EXPECTED if min_fps >= FPS_EXPECTED else
               "marginal (a sensor between %.0f and %.0f fps)" % (MIN_FPS, FPS_EXPECTED))
    meta_text = (d / "meta.json").read_text()
    notes = (meta.get("notes") or "")
    doc = {
        "session": SESSION, "meta_json_sha256_12": hashlib.sha256(meta_text.encode()).hexdigest()[:12],
        "config": meta.get("cfg_file"), "scenario": meta.get("scenario"), "people_label": meta.get("people"),
        "recording": {"start_utc": meta.get("start_time"), "full_duration_s": round(meta["end_epoch"] - meta["start_epoch"], 1),
                      "frames_by_sensor_full": {f"S{int(k) + 1}": v for k, v in meta["frames_by_sensor"].items()},
                      "closed_cleanly": "end_epoch" in meta, "event_marks_recorded": (d / "events.csv").is_file(),
                      "rig_note_from_meta": notes},
        "analysis_window": {"start_s": WINDOW_START_S, "length_s": WINDOW_S, "bin_s": 1,
                            "crop": "exactly 0-300 s from recording start; frames after the window are excluded"},
        "moving_point_definition": "radar points kept by the dashboard filter (0.3-9 m, no SNR filter) with |Doppler| >= "
                                   f"{VMOVE:g} m/s, summed over the frames that arrived in each 1 s bin, per sensor, unsmoothed",
        "nominal_marker": ({"time_s": MARKER_S, "label": MARKER_LABEL, "is_recorded_event": False,
                            "statement": "The marker is the PLANNED entry time. No event mark was recorded in this session "
                                         "(no events.csv), so the true entry time is not logged and may differ by seconds."}
                           if MARKER_S is not None else None),
        "moving_points_per_second": stats, "window_health": health, "window_health_verdict": verdict,
        "limitations": [
            "No event mark was recorded; the 30 s marker is nominal, not measured.",
            "Moving points are filtered radar returns, not a count of people and not detections.",
            "There is no ground truth for who was where; the two-person count is the operator's plan, not verified.",
            "Motion before the nominal marker is real recorded data and is left in; its source was not recorded.",
            "One session, one room, one pair of people: a demonstration, not an accuracy result.",
            "Raw session data is local and git-ignored; the CSV here is the committed record of the plotted values."]}
    (OUT / f"{STEM}_evidence.json").write_text(json.dumps(doc, indent=2) + "\n")
    L = [f"# Two-people, 300 s three-radar recording: evidence ({SESSION})", "",
         "**The 30 s `2 people enter` marker is NOMINAL (planned). No event mark was recorded in this session, so "
         "the real entry time is not logged and may differ by several seconds.**", "",
         "Generated by `validation/make_motion_figure.py` from a LOCAL, git-ignored raw session; do not edit by hand. "
         f"Raw data is not in the repository (`meta.json` SHA-256, first 12 hex: `{doc['meta_json_sha256_12']}`). "
         "No people names, serial ports or absolute paths.", "",
         "## Setup", "",
         f"- Config `{doc['config']}`, three IWR6843AOPEVM radars on rig v2 (equilateral triangle, side 2.54 m, height 1.37 m)",
         "- Plan: 0-30 s empty room, then two people walk naturally from the nominal 30 s",
         f"- Full recording {doc['recording']['full_duration_s']} s; analysed window exactly 0-{WINDOW_S} s from the recording "
         "start (later frames excluded); closed cleanly; no `events.csv`", "",
         "## Moving points per second (|Doppler| >= %g m/s, 0.3-9 m, 1 s bins, unsmoothed)" % VMOVE, "",
         "| Sensor | Segment | Mean | Median | Max | Seconds with any moving point |", "|---|---|---|---|---|---|"]
    names = {"whole_window": "0-%d s" % WINDOW_S, "before_nominal_marker": "0-%g s (before marker)" % (MARKER_S or 0),
             "after_nominal_marker": "%g-%d s (after marker)" % (MARKER_S or 0, WINDOW_S)}
    for sensor, segs in stats.items():
        for key, st in segs.items():
            L.append(f"| {sensor.replace('_', ' ')} | {names[key]} | {st['mean']} | {st['median']:g} | {st['max']} | "
                     f"{st['seconds_with_any_moving_point']}/{st['seconds']} ({st['percent_seconds_with_any_moving_point']}%) |")
    L += ["", "## FPS / health inside the 0-%d s window" % WINDOW_S, "",
          "| Sensor | Frames | fps | Longest silence (s) | Seconds with < 5 frames | Radar frame-counter gaps |",
          "|---|---|---|---|---|---|"]
    for sensor, h in health.items():
        L.append(f"| {sensor} | {h['frames']} | {h['fps']} | {h['longest_silence_s']} | "
                 f"{h['seconds_with_fewer_than_5_frames']} | {h['radar_frame_counter_gaps']} |")
    L += ["", f"Verdict (same thresholds as `summarize_hardware_sessions.py`): **{verdict}**.", "",
          "## Limitations", ""] + [f"- {x}" for x in doc["limitations"]]
    (OUT / f"{STEM}_evidence.md").write_text("\n".join(L) + "\n")


def main():
    global SESSION, WINDOW_START_S, WINDOW_S, STEM, MARKER_S, MARKER_LABEL
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", default=SESSION, help="session folder name under src/implementation/data/")
    ap.add_argument("--start", type=float, default=WINDOW_START_S, help="window start, s after recording start")
    ap.add_argument("--length", type=int, default=WINDOW_S, help="window length in whole seconds (1 s bins)")
    ap.add_argument("--stem", default=STEM, help="output file name without extension")
    ap.add_argument("--nominal-marker", nargs=2, metavar=("SECONDS", "LABEL"),
                    help="dashed vertical line at a PLANNED time (not a recorded event), e.g. 30 \"2 people enter\"")
    ap.add_argument("--style", choices=("poster", "academic"), default="poster",
                    help="academic: plain Matplotlib look (thin unfilled lines, default box, small text)")
    ap.add_argument("--caption", default="300 s recorded session; 1 s bins; unsmoothed. Entry time is approximate.",
                    help="footer text for --style academic")
    ap.add_argument("--evidence", action="store_true",
                    help="also write <stem>_evidence.json and .md (stats and fps/health inside the window)")
    ap.add_argument("--from-csv", action="store_true", help="redraw from the committed CSV (no local session needed)")
    args = ap.parse_args()
    SESSION, WINDOW_START_S, WINDOW_S, STEM = args.session, args.start, args.length, args.stem
    if args.from_csv:
        series, go, done = read_csv()
        if args.nominal_marker:                         # redraw-only override of the marker; data untouched
            MARKER_S, MARKER_LABEL = float(args.nominal_marker[0]), args.nominal_marker[1]
    else:
        if args.nominal_marker:
            MARKER_S, MARKER_LABEL = float(args.nominal_marker[0]), args.nominal_marker[1]
        series, go, done = extract()
        go = None if go is None else round(go, 2)       # same precision as the CSV, so both paths draw alike
        done = None if done is None else round(done, 2)
        write_csv(series, go, done)
        if args.evidence:
            d = IMPL / "data" / SESSION
            meta = json.loads((d / "meta.json").read_text())
            write_evidence(series, d, meta, window_health(d, meta))
    if args.style == "academic":
        plot_academic(series, args.caption)
    else:
        plot(series, go, done)
    print(f"wrote {OUT / STEM}.csv .png .svg .pdf{' _evidence.json .md' if args.evidence else ''} | GO {go}, DONE {done} | "
          f"mean {[round(float(s.mean()), 2) for s in series]} max {[int(s.max()) for s in series]}")


if __name__ == "__main__":
    main()
