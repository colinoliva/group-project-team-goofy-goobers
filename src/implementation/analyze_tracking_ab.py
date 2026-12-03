#!/usr/bin/env python3
"""Compare tracking settings on recorded walks (and a marked empty interval). Read-only.

usage: python3 analyze_tracking_ab.py WALK[:LEARN_S] ... [--empty EMPTY[:LEARN_S]]
           [--preset ab|ablation] [--config "label:key=val,key=val" ...] [--poses sensors.json]
       e.g. python3 analyze_tracking_ab.py data/<A1>_walk data/<A2>_walk data/<B1>_walk data/<B2>_walk \\
                --empty data/<E>_empty --preset ablation

Every session goes through eval_detection.prepare() and eval_detection.replay() (the same
pipeline as radar_dash_viewer.py --no-classify); this script only asks replay() for its
per-tick trace (trace=) and computes metrics from it. Each run is cross-checked against the
metrics replay() returns itself and the script stops if they disagree.

Windows. Walks: the go -> done events of events.csv (a walk without both is refused unless
--allow-inferred-window). Empty session: --empty-start / --empty-end event labels (default
clean_empty_start / clean_empty_end, as written by run_tracking_ab_test.py). The background
is learned on the first LEARN_S seconds of each recording (default 30), as in the viewer,
so a window that starts before that is flagged.

Definitions (a tick is 0.1 s, only ticks inside the window count):
  track coverage   ticks with >= 1 confirmed track. A track coasts (stays confirmed) for up
                   to max-misses ticks without a detection, so this includes coasting.
  real detection   ticks where a confirmed track was updated by a detection this tick.
  any detection    ticks with >= 1 detection reaching the tracker (before it decides).
  multi            ticks with >= 2 confirmed tracks at once (duplicates when one person).
  track lifetime   first to last tick a track is confirmed, clipped to the window.
  IDs/min          distinct confirmed track ids in the window / window minutes.
  first track      seconds from the window start to the first confirmed track.
  gaps             zero-coverage runs between two covered stretches.
  spatial          moving points (|Doppler| >= vmove, after the 0.3-9 m range filter) of
                   0.5 s pools (5 ticks, >= 4 points): median nearest-neighbour distance to
                   any point, to a point of another sensor, and between per-sensor centroids.
Pooled numbers add up ticks, ids and minutes over the sessions; they are not means of ratios.
"""
import argparse
import itertools
import subprocess
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

import eval_detection as ed
from load_session import load_session

TICK = ed.TICK_S
POOL_TICKS, POOL_MIN_POINTS = 5, 4          # spatial statistics: 0.5 s pools
DUP_MIN_TICKS = 10                          # two ids count as overlapping after 1 s together


def _cfg(xy, eps, max_misses):
    return {"xy-cluster": xy, "eps": eps, "max-misses": max_misses}


# Fully explicit on purpose: a later change of eval_detection.DEFAULTS must not move these.
IMPROVED = _cfg(1, 0.6, 50)
PRESETS = {
    "ab": [("baseline", _cfg(0, 0.4, 25)), ("improved", IMPROVED)],
    "ablation": [("baseline", _cfg(0, 0.4, 25)), ("xy", _cfg(1, 0.4, 25)),
                 ("eps", _cfg(0, 0.6, 25)), ("persist", _cfg(0, 0.4, 50)),
                 ("xy+eps", _cfg(1, 0.6, 25)), ("xy+persist", _cfg(1, 0.4, 50)),
                 ("eps+persist", _cfg(0, 0.6, 50)), ("xy+eps+persist", IMPROVED)],
}


def parse_config(spec):
    """'label:key=val,key=val' -> (label, overrides of eval_detection.DEFAULTS)."""
    label, _, body = spec.partition(":")
    if not label or not body:
        raise SystemExit(f"bad --config {spec!r}; use label:key=val,key=val")
    out = {}
    for item in body.split(","):
        key, _, val = item.partition("=")
        if key not in ed.DEFAULTS or not val:
            raise SystemExit(f"bad --config key {item!r}; parameters: {', '.join(ed.DEFAULTS)}")
        out[key] = int(val) if key in ed.INT_PARAMS else float(val)
    return label, out


def params(overrides):
    return dict(ed.DEFAULTS, **overrides)


def empty_interval(events, start_label, end_label):
    """(start, end) epochs of the last start_label / end_label marks in events [[t, label]]."""
    found = {}
    for t, label in events:
        if label in (start_label, end_label):
            found[label] = t
    if len(found) < 2:
        raise SystemExit(f"events must contain both {start_label!r} and {end_label!r} marks")
    if found[end_label] <= found[start_label]:
        raise SystemExit(f"{end_label!r} is not after {start_label!r}")
    return found[start_label], found[end_label]


# ---------------------------------------------------------------- raw / spatial (config independent)

def raw_rates(frames, a0, a1, n_sensors):
    """Per sensor, inside [a0, a1): unfiltered frames/fps, points and moving points per frame,
    max |Doppler|, longest silent gap and the share of moving points closer than MIN_RANGE."""
    out = {}
    for s in range(n_sensors):
        fr = [f for f in frames if f["sensor"] == s and a0 <= f["t"] < a1]
        pts = [f["pts"] for f in fr if len(f["pts"])]
        allp = np.vstack(pts) if pts else np.zeros((0, 6))
        mov = allp[np.abs(allp[:, 3]) >= 0.1]
        ts = np.sort([f["t"] for f in fr])
        gap = float(np.diff(np.concatenate([[a0], ts, [a1]])).max()) if len(ts) else a1 - a0
        n = max(len(fr), 1)
        out[s] = {"frames": len(fr), "fps": len(fr) / (a1 - a0), "pts": len(allp) / n,
                  "mov": len(mov) / n, "vmax": float(np.abs(allp[:, 3]).max()) if len(allp) else 0.0,
                  "gap": gap, "near": (float(np.mean(np.linalg.norm(mov[:, :3], axis=1) < ed.MIN_RANGE))
                                       if len(mov) else 0.0)}
    return out


def kept_rates(sess, a0, a1, vmove=0.1):
    """Moving points per frame per sensor that survive the pipeline's range filter."""
    k0 = max(int((a0 - sess["start"]) // TICK), 0)
    k1 = min(int((a1 - sess["start"]) // TICK), len(sess["ticks"]))
    out = {}
    for s in range(sess["n_frames"].shape[1]):
        moving = sum(int(np.sum((np.abs(sess["ticks"][k][1]) >= vmove) & (sess["ticks"][k][2] == s)))
                     for k in range(k0, k1))
        out[s] = moving / max(int(sess["n_frames"][k0:k1, s].sum()), 1)
    return out


def spatial_stats(sess, a0, a1, vmove=0.1):
    """Cross-sensor agreement of the moving points, see the module docstring."""
    k0 = max(int((a0 - sess["start"]) // TICK), 0)
    k1 = min(int((a1 - sess["start"]) // TICK), len(sess["ticks"]))
    nn_any, nn_x, pairs, pools = [], [], defaultdict(list), 0
    for k in range(k0, k1 - POOL_TICKS, POOL_TICKS):
        part = sess["ticks"][k:k + POOL_TICKS]
        xyz = np.concatenate([q[0] for q in part])
        vel = np.concatenate([q[1] for q in part])
        sid = np.concatenate([q[2] for q in part])
        m = np.abs(vel) >= vmove
        pt, s = xyz[m][:, :2], sid[m]
        if len(pt) < POOL_MIN_POINTS:
            continue
        pools += 1
        nn_any += list(cKDTree(pt).query(pt, k=2)[0][:, 1])
        for sensor in np.unique(s):
            other = pt[s != sensor]
            if len(other):
                nn_x += list(cKDTree(other).query(pt[s == sensor])[0])
        cents = {int(x): pt[s == x].mean(0) for x in np.unique(s) if (s == x).sum() >= 2}
        for a, b in itertools.combinations(sorted(cents), 2):
            pairs[(a, b)].append(float(np.linalg.norm(cents[a] - cents[b])))
    allc = [d for v in pairs.values() for d in v]

    def med(v):
        return float(np.median(v)) if len(v) else float("nan")
    return {"pools": pools, "nn_any": med(nn_any), "nn_x": med(nn_x), "centroid": med(allc),
            "pairs": {k: (med(v), len(v)) for k, v in sorted(pairs.items())}}


# ---------------------------------------------------------------- tracking metrics (from replay's trace)

def track_metrics(trace, a0, a1):
    """Metrics over the ticks of trace (eval_detection.replay(trace=...)) with a0 <= t < a1."""
    rows = [r for r in trace if a0 <= r["t"] < a1]
    if not rows:
        raise ValueError("no replayed ticks inside the window")
    n = len(rows)
    present = np.array([len(r["present"]) for r in rows])
    real = np.array([len(r["matched"]) for r in rows])
    ticks_of, detected = defaultdict(list), Counter()
    for i, r in enumerate(rows):
        for tid in r["present"]:
            ticks_of[tid].append(i)
        for tid in r["matched"]:
            detected[tid] += 1
    gaps, run, seen = [], 0, False
    for c in present:
        if c > 0:
            if seen and run:
                gaps.append(run * TICK)
            seen, run = True, 0
        elif seen:
            run += 1
    covered = np.flatnonzero(present > 0)
    return {
        "n": n, "dur": a1 - a0, "n_present": int(np.sum(present >= 1)), "n_real": int(np.sum(real >= 1)),
        "n_any_det": int(sum(r["n_det"] > 0 for r in rows)), "n_multi": int(np.sum(present >= 2)),
        "sum_tracks": int(present.sum()), "max_sim": int(present.max()), "ids": len(ticks_of),
        "life": {tid: (v[-1] - v[0] + 1) * TICK for tid, v in ticks_of.items()},
        "detected_s": {tid: detected[tid] * TICK for tid in ticks_of},
        "first_s": float(rows[covered[0]]["t"] - a0) if len(covered) else None,
        "gaps": gaps, "ended_inside": sum(1 for v in ticks_of.values() if v[-1] < n - 1),
        "overlap_pairs": sum(1 for a, b in itertools.combinations(ticks_of, 2)
                             if len(set(ticks_of[a]) & set(ticks_of[b])) >= DUP_MIN_TICKS),
        "rows": rows}


def pool(ms):
    """Aggregate track_metrics dicts of several sessions (ticks, ids and minutes added up)."""
    n, dur = sum(m["n"] for m in ms), sum(m["dur"] for m in ms)
    lives = [v for m in ms for v in m["life"].values()]
    firsts = [m["first_s"] for m in ms if m["first_s"] is not None]
    return {"sessions": len(ms), "n": n, "real": sum(m["n_real"] for m in ms) / n,
            "cover": sum(m["n_present"] for m in ms) / n, "any_det": sum(m["n_any_det"] for m in ms) / n,
            "multi": sum(m["n_multi"] for m in ms) / n, "per_tick": sum(m["sum_tracks"] for m in ms) / n,
            "ids": sum(m["ids"] for m in ms), "ids_min": sum(m["ids"] for m in ms) / (dur / 60),
            "med_life": float(np.median(lives)) if lives else None,
            "max_life": max(lives) if lives else None, "first": firsts,
            "overlap_pairs": sum(m["overlap_pairs"] for m in ms), "gaps": sum(len(m["gaps"]) for m in ms)}


def replay_metrics(sess, p, a0, a1):
    """Replay sess with p over [a0, a1) via eval_detection.replay and cross-check it."""
    trace = []
    run_sess = dict(sess, active=(a0, a1))
    ref = ed.replay(run_sess, p, trace=trace)
    m = track_metrics(trace, a0, a1)
    if (ref["ticks"] != m["n"] or ref["ids"] != m["ids"] or abs(ref["share"] - m["n_present"] / m["n"]) > 1e-12
            or abs(ref["per_tick"] - m["sum_tracks"] / m["n"]) > 1e-12):
        raise RuntimeError("trace metrics disagree with eval_detection.replay: "
                           f"{ref['ticks']}/{ref['ids']}/{ref['share']} vs {m['n']}/{m['ids']}/{m['n_present'] / m['n']}")
    return m


def false_tracks(m, a0, sensor_names):
    """One line per track of an empty interval: when it appeared, how long, where, which sensors."""
    lines = []
    for tid in sorted(m["life"]):
        sens, pos = Counter(), []
        for r in m["rows"]:
            if tid in r["matched"]:
                sens.update(r["matched"][tid]["sensors"])
            if tid in r["present"]:
                pos.append(r["present"][tid])
        first = next(r["t"] for r in m["rows"] if tid in r["present"])
        c = np.mean(pos, axis=0)
        lines.append(f"    track #{tid}: appears {first - a0:.1f} s into the interval, lives {m['life'][tid]:.1f} s "
                     f"(real detections {m['detected_s'][tid]:.1f} s), at ({c[0]:+.2f},{c[1]:+.2f}) m, detection points by sensor: "
                     + (", ".join(f"{sensor_names.get(s, s)}:{n}" for s, n in sorted(sens.items())) or "none"))
    return lines


# ---------------------------------------------------------------- loading and reporting

def load_window(arg, args, kind):
    path, learn_s = ed.parse_session(arg, args.learn_s)
    meta, frames, events = load_session(path)
    sess = ed.prepare(path, learn_s, args.poses)
    if kind == "walk":
        if sess["how"] != "go/done events" and not args.allow_inferred_window:
            raise SystemExit(f"{path}: no go/done events (window: {sess['how']}); "
                             "pass --allow-inferred-window to use that window anyway")
        a0, a1 = sess["active"]
    else:
        a0, a1 = empty_interval(events, args.empty_start, args.empty_end)
    if a0 < sess["start"] + learn_s:
        print(f"  WARNING {sess['name']}: window starts {a0 - sess['start']:.1f} s in, before the "
              f"{learn_s:g} s of background learning end")
    return {"name": sess["name"], "path": path, "sess": sess, "frames": frames, "a0": a0, "a1": a1}


def fmt(v, spec, none="-"):
    return none if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def git_line():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return f"git {rev or '?'}{' (+ uncommitted changes)' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        return "git ?"


def report_sensors(items, title):
    print(f"\n{title}")
    print(f"{'session':<28}{'sens':<5}{'frames':>7}{'fps':>6}{'pts/fr':>8}{'mov/fr raw':>11}{'mov/fr kept':>12}"
          f"{'<0.3 m':>7}{'max|v|':>7}{'gap s':>6}")
    for it in items:
        sess = it["sess"]
        raw = raw_rates(it["frames"], it["a0"], it["a1"], sess["n_frames"].shape[1])
        kept = kept_rates(sess, it["a0"], it["a1"])
        for s, r in raw.items():
            print(f"{it['name']:<28}{sess['sensor_names'].get(s, s):<5}{r['frames']:>7}{r['fps']:>6.1f}{r['pts']:>8.2f}"
                  f"{r['mov']:>11.3f}{kept[s]:>12.3f}{r['near']:>7.0%}{r['vmax']:>7.2f}{r['gap']:>6.2f}")


def report_spatial(items):
    print("\nCROSS-SENSOR SPATIAL STATISTICS of moving points (world frame, median, metres)")
    print(f"{'session':<28}{'pools':>6}{'NN any':>8}{'NN other sensor':>16}{'centroid dist':>14}   per pair")
    for it in items:
        st = spatial_stats(it["sess"], it["a0"], it["a1"])
        names = it["sess"]["sensor_names"]
        pr = "  ".join(f"{names.get(a, a)}-{names.get(b, b)} {v[0]:.2f} (n={v[1]})" for (a, b), v in st["pairs"].items())
        print(f"{it['name']:<28}{st['pools']:>6}{fmt(st['nn_any'], '.2f'):>8}{fmt(st['nn_x'], '.2f'):>16}"
              f"{fmt(st['centroid'], '.2f'):>14}   {pr}")


HDR = (f"{'config':<16}{'xy':>3}{'eps':>5}{'miss':>5}{'real det':>9}{'coverage':>9}{'trk/tick':>9}{'IDs':>5}{'IDs/min':>8}"
       f"{'multi':>7}{'med life':>9}{'max life':>9}{'first trk s':>12}{'gaps':>5}")


def cfg_cols(label, p):
    return f"{label:<16}{p['xy-cluster']:>3}{p['eps']:>5g}{p['max-misses']:>5}"


def report_walks(items, configs, per_session):
    print(f"\nWALKS, pooled over {len(items)} sessions ({sum(it['a1'] - it['a0'] for it in items):.1f} s in GO-DONE windows)")
    print(HDR)
    results = {}
    for label, over in configs:
        p = params(over)
        ms = [replay_metrics(it["sess"], p, it["a0"], it["a1"]) for it in items]
        results[label] = (p, ms)
        a = pool(ms)
        first = (f"{np.mean(a['first']):.1f} ({len(a['first'])}/{a['sessions']})" if a["first"]
                 else f"none (0/{a['sessions']})")
        print(f"{cfg_cols(label, p)}{a['real']:>9.0%}{a['cover']:>9.0%}{a['per_tick']:>9.2f}{a['ids']:>5}{a['ids_min']:>8.1f}"
              f"{a['multi']:>7.0%}{fmt(a['med_life'], '.1f'):>9}{fmt(a['max_life'], '.1f'):>9}{first:>12}{a['gaps']:>5}")
    print("  real det = ticks where a confirmed track got a detection; coverage includes coasting; multi = ticks with >= 2 tracks;"
          " first trk s = mean over the sessions that got one (n/N).")
    if per_session:
        print("\nPER SESSION")
        print(f"{'config':<16}{'session':<28}{'win s':>6}{'real det':>9}{'coverage':>9}{'any det':>8}{'trk/tick':>9}{'IDs':>4}"
              f"{'IDs/min':>8}{'multi':>7}{'lifetimes s':>14}{'overlap':>8}{'first s':>8}")
        for label, (p, ms) in results.items():
            for it, m in zip(items, ms):
                lives = ",".join(f"{v:.1f}" for _, v in sorted(m["life"].items()))
                print(f"{label:<16}{it['name']:<28}{m['dur']:>6.1f}{m['n_real'] / m['n']:>9.0%}{m['n_present'] / m['n']:>9.0%}"
                      f"{m['n_any_det'] / m['n']:>8.0%}{m['sum_tracks'] / m['n']:>9.2f}{m['ids']:>4}{m['ids'] / (m['dur'] / 60):>8.1f}"
                      f"{m['n_multi'] / m['n']:>7.0%}{lives or '-':>14}{m['overlap_pairs']:>8}{fmt(m['first_s'], '.1f'):>8}")
    return results


def report_empty(it, configs, per_track=True):
    dur = it["a1"] - it["a0"]
    print(f"\nEMPTY INTERVAL {it['name']}: {it['a0'] - it['sess']['start']:.1f}..{it['a1'] - it['sess']['start']:.1f} s "
          f"after start ({dur:.1f} s)")
    print(f"{'config':<16}{'xy':>3}{'eps':>5}{'miss':>5}{'ticks':>6}{'any det':>9}{'real det':>9}{'w/ track':>9}"
          f"{'false trk':>10}{'per min':>8}{'max sim':>8}{'fg/tick by sensor':>24}")
    details = []
    for label, over in configs:
        p = params(over)
        m = replay_metrics(it["sess"], p, it["a0"], it["a1"])
        fg = np.mean([r["fg"] for r in m["rows"]], axis=0)
        print(f"{cfg_cols(label, p)}{m['n']:>6}{m['n_any_det']:>9}{m['n_real']:>9}{m['n_present']:>9}{m['ids']:>10}"
              f"{m['ids'] / (dur / 60):>8.2f}{m['max_sim']:>8}   " + " / ".join(f"{v:.3f}" for v in fg))
        if m["ids"] and per_track:
            details.append((label, false_tracks(m, it["a0"], it["sess"]["sensor_names"])))
    print("  any det / real det / w/ track are tick counts; every track in an empty interval is a false track.")
    for label, lines in details:
        print(f"  {label}:")
        print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sessions", nargs="+", help="walk sessions: data/<session> or data/<session>:LEARN_S")
    ap.add_argument("--empty", action="append", default=[], metavar="SESSION[:LEARN_S]",
                    help="session with a marked clean empty interval (may be repeated)")
    ap.add_argument("--empty-start", default="clean_empty_start", help="event label that starts the interval")
    ap.add_argument("--empty-end", default="clean_empty_end", help="event label that ends the interval")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="ab")
    ap.add_argument("--config", action="append", default=[], metavar="LABEL:KEY=VAL,...",
                    help="replace the preset with your own settings (may be repeated)")
    ap.add_argument("--poses", default=None, help="sensors JSON with poses (default: each meta.json)")
    ap.add_argument("--learn-s", dest="learn_s", type=float, default=30.0)
    ap.add_argument("--allow-inferred-window", action="store_true")
    ap.add_argument("--no-per-session", action="store_true", help="omit the per-session table")
    args = ap.parse_args(argv)

    configs = [parse_config(c) for c in args.config] or PRESETS[args.preset]
    print(f"analyze_tracking_ab.py | {git_line()} | poses {args.poses or 'meta.json'} | learn {args.learn_s:g} s "
          f"| ticks {TICK:g} s")
    print("settings (everything not listed is eval_detection.DEFAULTS): " +
          "; ".join(f"{k}={v:g}" for k, v in ed.DEFAULTS.items() if k not in ("xy-cluster", "eps", "max-misses")))
    walks = [load_window(a, args, "walk") for a in args.sessions]
    empties = [load_window(a, args, "empty") for a in args.empty]
    for it in walks:
        print(f"walk  {it['name']}: window {it['a0'] - it['sess']['start']:.1f}..{it['a1'] - it['sess']['start']:.1f} s "
              f"after start ({it['a1'] - it['a0']:.1f} s)")
    for it in empties:
        print(f"empty {it['name']}: window {it['a0'] - it['sess']['start']:.1f}..{it['a1'] - it['sess']['start']:.1f} s "
              f"after start ({it['a1'] - it['a0']:.1f} s)")

    report_sensors(walks, "RAW SENSOR OBSERVATIONS, walks (config independent; mov = |Doppler| >= 0.1; "
                          "'kept' = after the 0.3-9 m range filter the pipeline applies)")
    report_spatial(walks)
    report_walks(walks, configs, not args.no_per_session)
    for it in empties:
        report_sensors([it], f"RAW SENSOR OBSERVATIONS, empty interval {it['name']}")
        report_empty(it, configs)


if __name__ == "__main__":
    main()
