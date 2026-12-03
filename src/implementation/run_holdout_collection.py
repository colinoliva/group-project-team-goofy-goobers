#!/usr/bin/env python3
"""Guided rig-v2 HOLDOUT collection with the tracking settings FROZEN. Nothing is analysed.

    python3 run_holdout_collection.py --dry-run     # count, order, timing, path clearances; no hardware
    python3 run_holdout_collection.py               # the whole collection
    python3 run_holdout_collection.py --only H01    # both repetitions of H01 (or --only H01-R2)
    python3 run_holdout_collection.py --from H08    # H08 and everything after it
    python3 run_holdout_collection.py --shakedown   # ONE pilot trial (H01 protocol), NOT holdout data
    python3 run_holdout_collection.py --verify data/<manifest>   # collection integrity only, no tracking

19 recordings, each a separate raw session from the unchanged radar_dash_viewer.py:
    pass 1: H01..H07 (R1), pass 2: H01..H07 (R2), then H08, H09, H10, H11, H12 once each.
Every command is exactly FIXED + --scenario [--people] --notes: --live sensors.mac.json
--freerun --no-classify --record --room lab --xy-cluster --eps 0.6 --max-misses 50 (no --sparse).
Nothing here tunes or changes anything between trials, and the live viewer is not judged.

Moving/still trials (H01-H08, H10) use GO and DONE (events.csv). GO and DONE are the dashboard's
own activity button, clicked by this script; DONE is TIMED, nobody has to return to the laptop.
Negative trials (H09 empty, H11 chair, H12 fan) mark clean_start / clean_end instead. All
intervals, marks, paths/lanes, fan/chair details, the frozen settings and file hashes go into
data/holdout_<stamp>.manifest.json (rewritten after every step). A trial is rerun only for an
OBJECTIVE collection failure: unhealthy sensor, missing marks, recording not closed,
contamination of a clean interval, or the operator reporting the procedure was not followed.
A detection that looks bad live is valid data.

World frame for paths: origin on the floor at the rig centre, x toward S3, y toward S1 (metres).
"""
import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import run_tracking_ab_test as ab
from run_tracking_ab_test import Abort, HERE, SENSORS, VIEWER, read_events, read_json

P1, P2 = "Raghav", "Participant2"
CANDIDATE = ["--xy-cluster", "--eps", "0.6", "--max-misses", "50"]
FIXED = ab.COMMON + CANDIDATE
MIN_CLEARANCE_M = 0.6                      # a path closer than this to a tripod is flagged
RIG_V2 = {"S1": (0.0, 1.466), "S2": (-1.27, -0.733), "S3": (1.27, -0.733)}
START_S, PROMPT_S, STOP_S = 45.0, 45.0, 10.0       # estimate only: viewer start, operator prompts, save
FROZEN_FILES = ["tracking.py", "eval_detection.py", "radar_dash_viewer.py", "radar_core.py", "recorder.py",
                "analyze_tracking_ab.py", "mapping_v2.cfg"]
DIAGNOSTIC_SESSIONS = ["data/20261203_000543_walk", "data/20261202_234651_walk", "data/20261202_234831_walk",
                       "data/20261202_235017_walk", "data/20261202_235210_empty",
                       "data/20261202_234454_walk (excluded: S1 dead)"]
ANALYSIS_PLAN = ["detection coverage", "real-detection percentage", "IDs/person", "simultaneous duplicate tracks",
                 "track lifetime", "time to first detection", "false tracks/minute (clean intervals)",
                 "whether two people stay distinguishable (H07)"]

CHECKLIST = [
    "Tripods and sensors untouched since the A/B experiment (positions, heights, aim); sensors.mac.json = rig v2.",
    "H01 line taped, both ends marked (also H04, H05, H06 and the SHAKEDOWN use it).",
    "H02 diagonal taped, both ends marked.",
    "H03 line (toward/away from S1) taped, both ends marked.",
    "H07 two parallel lanes taped about 1 m apart, a start mark at each opposite end, safe and clear of every tripod.",
    "H08 / H10 centre position marked (standing spot = chair spot).",
    "H11 chair positions A and B marked; the chair stands at A before the trial.",
    "H12 fan position marked, fan OFF, speed/setting chosen.",
    "Every path and lane walked once, slowly, and checked against the real tripod legs, walls, furniture and cables.",
    "Laptop and keyboard OUTSIDE the radar area and on power; volume up so the spoken cues are audible from the "
    "start marks (the script keeps the Mac awake with caffeinate).",
]
AUDIO_TEXT = "Audio check. If you can hear this, the spoken cues will work."

SPEEDS = {"normal": "normal pace (about 1.2 m/s)", "slow": "SLOW pace (about 0.5 m/s)",
          "brisk": "BRISK pace (about 1.8 m/s)"}
# Defaults are proposals, not measurements of your room. Change with --geometry KEY=x1,y1:x2,y2
GEOMETRY_DEFAULT = {
    "H01": "-2.0,0.0:2.0,0.0",             # straight through the rig centre, along x
    "H02": "-1.0,-1.73:1.0,1.73",          # diagonal through the centre (60 degrees)
    "H03": "0.0,-1.5:0.0,0.8",             # toward / away from S1 along x = 0
    "H07-A": "-0.5,-1.4:-0.5,0.8",         # lane x = -0.5, first person starts at y = -1.4, walks +y
    "H07-B": "0.5,0.8:0.5,-1.4",           # lane x = +0.5, second person starts at y = +0.8, walks -y
    "H08": "0.0,0.0",                      # standing spot
    "H10": "0.0,0.0",                      # chair (seat) spot
}
GEOMETRY_ALIAS = {"H04": "H01", "H05": "H01", "H06": "H01"}          # same line as H01
GEOMETRY_KEYS = sorted(GEOMETRY_DEFAULT)

# dur / enter name attributes of the options. reps = repetitions, protocol = active | negative.
BASE = [
    {"base": "H01", "number": 1, "name": "Straight walk, normal pace", "scenario": "walk", "people": [P1],
     "protocol": "active", "geom": ["H01"], "speed": "normal", "dur": "walk_s", "reps": 2},
    {"base": "H02", "number": 2, "name": "Diagonal walk", "scenario": "walk", "people": [P1],
     "protocol": "active", "geom": ["H02"], "speed": "normal", "dur": "walk_s", "reps": 2},
    {"base": "H03", "number": 3, "name": "Walk toward/away from S1", "scenario": "walk", "people": [P1],
     "protocol": "active", "geom": ["H03"], "speed": "normal", "dur": "walk_s", "reps": 2},
    {"base": "H04", "number": 4, "name": "Slow walk", "scenario": "walk", "people": [P1],
     "protocol": "active", "geom": ["H04"], "speed": "slow", "dur": "walk_s", "reps": 2},
    {"base": "H05", "number": 5, "name": "Brisk walk", "scenario": "walk", "people": [P1],
     "protocol": "active", "geom": ["H05"], "speed": "brisk", "dur": "walk_s", "reps": 2},
    {"base": "H06", "number": 6, "name": "Participant2 normal walk", "scenario": "walk", "people": [P2],
     "protocol": "active", "geom": ["H06"], "speed": "normal", "dur": "walk_s", "reps": 2},
    {"base": "H07", "number": 7, "name": "Two people walking", "scenario": "two_people", "people": [P1, P2],
     "protocol": "active", "geom": ["H07-A", "H07-B"], "speed": "normal", "dur": "two_s", "reps": 2},
    {"base": "H08", "number": 8, "name": "Standing still", "scenario": "stand", "people": [P1],
     "protocol": "active", "geom": ["H08"], "speed": None, "dur": "stand_s", "reps": 1, "still": "stand"},
    {"base": "H09", "number": 10, "name": "Empty room", "scenario": "empty", "people": [],
     "protocol": "negative", "geom": [], "speed": None, "dur": "empty_s", "reps": 1},
    {"base": "H10", "number": 9, "name": "Seated person", "scenario": "sit", "people": [P1],
     "protocol": "active", "geom": ["H10"], "speed": None, "dur": "sit_s", "enter": "sit_enter_s", "reps": 1,
     "still": "sit"},
    {"base": "H11", "number": 12, "name": "Chair moved, no person", "scenario": "chair", "people": [],
     "protocol": "negative", "geom": [], "speed": None, "dur": "chair_s", "reps": 1},
    {"base": "H12", "number": 11, "name": "Fan switched on after learning, no person", "scenario": "fan",
     "people": [], "protocol": "negative", "geom": [], "speed": None, "dur": "fan_s", "reps": 1},
]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
_NUM = r"[-+]?\d+(?:\.\d+)?"
_SEG = re.compile(rf"^\s*({_NUM})\s*,\s*({_NUM})\s*(?::\s*({_NUM})\s*,\s*({_NUM})\s*)?$")


def parse_geometry(spec):
    """'x,y' (a spot) or 'x1,y1:x2,y2[;...]' (segments) -> [((x, y), (x, y)), ...]; None if free text."""
    segs = []
    for part in spec.split(";"):
        m = _SEG.match(part)
        if not m:
            return None
        p = (float(m.group(1)), float(m.group(2)))
        q = (float(m.group(3)), float(m.group(4))) if m.group(3) is not None else p
        segs.append((p, q))
    return segs


def geometry_text(segs):
    def pt(p):
        return f"({p[0]:g}, {p[1]:g})"
    return "; ".join(f"at {pt(p)} m" if p == q else f"from {pt(p)} to {pt(q)} m" for p, q in segs)


def seg_dist(pt, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    n = dx * dx + dy * dy
    u = 0.0 if n == 0 else max(0.0, min(1.0, ((pt[0] - ax) * dx + (pt[1] - ay) * dy) / n))
    return math.hypot(pt[0] - (ax + u * dx), pt[1] - (ay + u * dy))


def clearance(segs, tripods):
    """(smallest distance in m from any segment to any tripod, that tripod's name)."""
    return min((seg_dist(pos, p, q), name) for name, pos in tripods.items() for p, q in segs)


def tripod_positions(here=HERE):
    poses = {s["name"]: s.get("pose") for s in (read_json(here / SENSORS) or {}).get("sensors", [])}
    out = {}
    for name, fallback in RIG_V2.items():
        pose = poses.get(name) or {}
        out[name] = (pose.get("x", fallback[0]), pose.get("y", fallback[1]))
    return out


def resolve_geometry(opts, tripods=None):
    """key -> {spec, segments or None, text, clearance_m, nearest}; --geometry KEY=SPEC overrides."""
    tripods = tripods or RIG_V2
    specs = dict(GEOMETRY_DEFAULT)
    for item in getattr(opts, "geometry", None) or []:
        key, _, spec = item.partition("=")
        if key.upper() not in GEOMETRY_DEFAULT or not spec.strip():
            raise SystemExit(f"bad --geometry {item!r}; keys: {', '.join(GEOMETRY_KEYS)}; "
                             "spec: x,y  or  x1,y1:x2,y2[;x1,y1:x2,y2]")
        specs[key.upper()] = spec.strip()
    out = {}
    for key, spec in specs.items():
        segs = parse_geometry(spec)
        entry = {"key": key, "spec": spec, "segments": segs,
                 "text": geometry_text(segs) if segs else spec, "clearance_m": None, "nearest": None}
        if segs:
            entry["clearance_m"], entry["nearest"] = clearance(segs, tripods)
            entry["clearance_m"] = round(entry["clearance_m"], 3)
        out[key] = entry
    return out


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def build_plan(opts, tripods=None):
    geo = resolve_geometry(opts, tripods)
    trials = []

    def make(b, rep):
        t = dict(b)
        t["id"] = b["base"] if b["reps"] == 1 else f"{b['base']}-R{rep}"
        t["rep"] = rep if b["reps"] > 1 else None
        t["kind"], t["arm"] = b["protocol"], "frozen candidate"
        t["geometry"] = []
        for i, key in enumerate(b["geom"]):
            g = dict(geo[GEOMETRY_ALIAS.get(key, key)], key=key)
            g["who"] = b["people"][i] if len(b["people"]) == len(b["geom"]) else b["people"][0]
            t["geometry"].append(g)
        t["duration_s"] = float(getattr(opts, b["dur"]))
        t["enter_s"] = float(getattr(opts, b.get("enter", "enter_s")))
        t["n_people"] = len(b["people"])
        t["details"] = {}
        if b["scenario"] == "fan":
            t["details"] = {"fan_location": getattr(opts, "fan_location", None),
                            "fan_setting": getattr(opts, "fan_setting", None)}
        if b["scenario"] == "chair":
            t["details"] = {"chair_position_a": getattr(opts, "chair_a", None),
                            "chair_position_b": getattr(opts, "chair_b", None)}
        return t

    for rep in (1, 2):
        trials += [make(b, rep) for b in BASE if b["reps"] == 2]
    trials += [make(b, 1) for b in BASE if b["reps"] == 1]
    return trials


def shakedown_trial(plan):
    """The H01 protocol under another name. Not part of the 19; its scenario label 'shakedown'
    has no role in eval_detection/build_dataset, so it cannot be pooled with the walks by accident."""
    t = dict(next(x for x in plan if x["id"] == "H01-R1"))
    t.update(id="SHAKEDOWN", base="SHAKEDOWN", rep=None, number=0, scenario="shakedown", shakedown=True,
             name="SHAKEDOWN (PILOT-H01) - NOT holdout data",
             geometry=[dict(g) for g in t["geometry"]], details={})
    return t


def select(plan, only=None, from_id=None):
    ids = [t["id"] for t in plan]
    trials = plan
    if only:
        trials = [t for t in plan if only in (t["id"], t["base"])]
        if not trials:
            raise SystemExit(f"unknown trial {only!r}; choose from: {', '.join(ids)} (or a base id such as H01)")
    if from_id:
        if from_id not in ids:
            raise SystemExit(f"unknown --from {from_id!r}; choose from: {', '.join(ids)}")
        trials = [t for t in trials if ids.index(t["id"]) >= ids.index(from_id)]
    return trials


def trial_notes(t):
    """Goes into --notes, so meta.json of the session itself says which trial it is."""
    if t.get("shakedown"):
        parts = ["SHAKEDOWN (pilot of H01): collection-mechanism test, NOT HOLDOUT DATA"]
    else:
        parts = [f"holdout {t['id']}: {t['name']}"]
    if t["geometry"]:
        parts.append("; ".join(f"{g['who']} {g['key']} {g['text']}" for g in t["geometry"]))
    if t.get("speed"):
        parts.append(SPEEDS[t["speed"]])
    for k, v in t["details"].items():
        if v:
            parts.append(f"{k.replace('_', ' ')}: {v}")
    return " | ".join(parts).replace("\n", " ")


def viewer_argv(t):
    args = FIXED + ["--scenario", t["scenario"]]
    if t["people"]:
        args += ["--people", ",".join(t["people"])]
    args += ["--notes", trial_notes(t)]
    return [VIEWER] + args


def command_text(t):
    return "python3 " + " ".join(shlex.quote(a) for a in viewer_argv(t))


def check_commands(trials):
    """Fail fast if any command stops being exactly the frozen one."""
    assert CANDIDATE == ["--xy-cluster", "--eps", "0.6", "--max-misses", "50"]
    assert ab.COMMON == ["--live", "sensors.mac.json", "--freerun", "--no-classify", "--record", "--room", "lab"]
    base = [VIEWER] + FIXED
    for t in trials:
        argv = viewer_argv(t)
        assert argv[:len(base)] == base, t["id"]
        assert argv[len(base)::2] in (["--scenario", "--notes"], ["--scenario", "--people", "--notes"]), t["id"]
        assert "--sparse" not in argv and "--no-classify" in argv, t["id"]


def estimate_s(t, o):
    """Rough wall-clock seconds for one attempt (viewer start and prompts are guesses)."""
    fixed = START_S + PROMPT_S + STOP_S
    if t["kind"] == "active":
        return fixed + o.learn_s + t["enter_s"] + t["duration_s"] + o.post_s
    if t["scenario"] == "empty":
        return fixed + o.buffer_s + t["duration_s"]
    return fixed + o.learn_s + o.buffer_s + t["duration_s"]


def plan_lines(trials, o):
    lines = [f"{len(trials)} trial{'s' * (len(trials) != 1)}, each its own raw session",
             f"{'#':>3} {'id':<7}{'your #':>7}  {'name':<42}{'scenario':<11}{'people':<22}{'window':>7}{'est min':>8}{'cum min':>8}"]
    total = 0.0
    for i, t in enumerate(trials, 1):
        s = estimate_s(t, o)
        total += s
        lines.append(f"{i:>3} {t['id']:<7}{t['number']:>7}  {t['name']:<42}{t['scenario']:<11}"
                     f"{','.join(t['people']) or '-':<22}{t['duration_s']:>6g}s{s / 60:>8.1f}{total / 60:>8.1f}")
    lines.append(f"estimated total {total / 60:.0f} min ({total / 3600:.2f} h), excluding prop changes and rest breaks")
    return lines


def geometry_lines(geo):
    lines = [f"  {'key':<7}{'clearance':>10}  {'nearest':<8}geometry (world frame, m)"]
    for key in GEOMETRY_KEYS:
        g = geo[key]
        c = "n/a" if g["clearance_m"] is None else f"{g['clearance_m']:.2f} m"
        flag = ""
        if g["clearance_m"] is None:
            flag = "   <- free text: clearance NOT checked"
        elif g["clearance_m"] < MIN_CLEARANCE_M:
            flag = f"   <- TOO CLOSE (< {MIN_CLEARANCE_M:g} m)"
        lines.append(f"  {key:<7}{c:>10}  {g['nearest'] or '-':<8}{g['text']}{flag}")
    return lines


def run_git(here, *args):
    try:
        return subprocess.run(["git", *args], cwd=str(here), capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def checklist_lines():
    return ["PHYSICAL SETUP CHECKLIST (every item before the first trial)"] + \
           [f"  [ ] {i}. {text}" for i, text in enumerate(CHECKLIST, 1)]


def frozen_block(here=HERE, git_runner=run_git):
    def git(*a):
        return git_runner(here, *a)
    changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    hashes = {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in FROZEN_FILES if (here / f).exists()}
    return {"candidate_flags": CANDIDATE, "common_flags": ab.COMMON, "git_head": git("rev-parse", "HEAD").strip() or None,
            "git_modified_tracked_files": changed,
            "tracking_py_modified": any(c.endswith("tracking.py") for c in changed), "sha256": hashes}


def interval_from_events(events, start_label, end_label):
    """The first start_label mark and the first end_label after it, as written in events.csv."""
    start = next((t for t, lb in events if lb == start_label), None)
    end = next((t for t, lb in events if lb == end_label and start is not None and t > start), None)
    both = start is not None and end is not None
    return {"start_label": start_label, "end_label": end_label, "start_epoch": start, "end_epoch": end,
            "duration_s": round(end - start, 2) if both else None, "marks_recorded": both}


def speak_default(text):
    if shutil.which("say"):
        subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------------------
# The guided collection
# ---------------------------------------------------------------------------
class Holdout(ab.Experiment):
    NAME = "rig-v2 tracking HOLDOUT (guided collection, tracking parameters frozen, nothing analysed)"
    FILE_PREFIX = "holdout"
    SETTING_KEYS = ("only", "from_id", "shakedown", "learn_s", "enter_s", "sit_enter_s", "post_s", "buffer_s", "walk_s", "two_s",
                    "stand_s", "sit_s", "empty_s", "chair_s", "fan_s", "geometry", "no_speak")

    def __init__(self, opts, data_root, info=None, frozen=None, tripods=None, speak=None, **kw):
        self.tripods = tripods or RIG_V2
        self.plan = build_plan(opts, self.tripods)
        self.shakedown = bool(getattr(opts, "shakedown", False))
        if self.shakedown:                       # its own manifest file: never mixed with holdout_*.manifest.json
            self.FILE_PREFIX = "shakedown"
            self.NAME = "rig-v2 SHAKEDOWN of the holdout collection (NOT holdout data, nothing analysed)"
        super().__init__(opts, data_root, info=info, **kw)
        self.speak = speak if speak is not None else (None if opts.no_speak else speak_default)
        self.manifest.update({
            "frozen": frozen or {"candidate_flags": CANDIDATE, "common_flags": ab.COMMON},
            "fixed_command_prefix": "python3 " + " ".join([VIEWER] + FIXED),
            "analysis_plan": ANALYSIS_PLAN,
            "trial_plan": [{k: t[k] for k in ("id", "base", "rep", "number", "name", "scenario", "people", "n_people",
                                              "protocol", "duration_s", "enter_s")} for t in self.plan],
            "validity_rule": "rerun only: unhealthy sensor, missing marks, recording not closed, contaminated clean "
                             "interval, procedure not followed. Bad live detection is valid data.",
            "diagnostic_sessions_not_to_pool": DIAGNOSTIC_SESSIONS})
        if self.shakedown:
            self.manifest.update({
                "dataset": "SHAKEDOWN - excluded from the holdout set and from every analysis",
                "excluded_from_holdout": True, "analysis_plan": [],
                "trial_plan": [{"id": "SHAKEDOWN", "scenario": "shakedown", "people": [P1], "protocol": "active",
                                "duration_s": self.trials[0]["duration_s"], "enter_s": self.trials[0]["enter_s"]}],
                "purpose": "check the collection mechanism only (marks, cues, closing, sensor health, manifest)"})

    # -- hooks ------------------------------------------------------------
    def pick_trials(self, opts):
        if getattr(opts, "shakedown", False):
            return [shakedown_trial(self.plan)]
        return select(self.plan, getattr(opts, "only", None), getattr(opts, "from_id", None))

    def argv_for(self, t):
        return viewer_argv(t)

    def command_for(self, t):
        return command_text(t)

    def rec_fields(self, t):
        return {"base_id": t["base"], "rep": t["rep"], "user_number": t["number"], "scenario": t["scenario"],
                "people": list(t["people"]), "n_people": t["n_people"], "expected_tracks": t["n_people"],
                "protocol": t["protocol"], "planned_duration_s": t["duration_s"], "pace": t.get("speed"),
                "geometry": [{k: g[k] for k in ("key", "who", "spec", "text", "segments", "clearance_m", "nearest")}
                             for g in t["geometry"]],
                "details": dict(t["details"]), "tracking_flags": CANDIDATE, "notes_argument": trial_notes(t),
                "excluded_from_holdout": bool(t.get("shakedown"))}

    def protocol_for(self, t):
        if t["kind"] == "active":
            return lambda rec, viewer: self.attempt_active(t, rec, viewer)
        return lambda rec, viewer: self.attempt_negative(t, rec, viewer)

    def window_for(self, t, rec):
        if t["kind"] == "active":
            return rec.get("go_epoch"), rec.get("done_epoch")
        return super().window_for(t, rec)

    def marks_missing(self, t, rec):
        if t["kind"] == "active" and not rec["go_done_recorded"]:
            return "GO/DONE marks missing: trial invalid"
        if t["kind"] == "negative" and not rec.get("clean_marks_recorded"):
            return "clean_start/clean_end marks missing: trial invalid"
        return None

    def ask_validity(self, t, rec):
        procedure = "Answer about the PROCEDURE only, not about how the live tracking looked."
        if t["kind"] == "negative":
            what = {"empty": "anyone or anything", "chair": "anyone or anything other than the chair",
                    "fan": "anyone or anything other than the fan"}[t["scenario"]]
            return not self.yes(f"  Did {what} move through the radar area during the clean interval (including "
                                f"you coming back early)? {procedure}", False)
        if t["scenario"] == "two_people":
            q = ("Did BOTH people follow the procedure (outside while the room was learned, entered on the cue, own "
                 "lane, opposite directions, no tripod touched)?")
        elif t.get("still"):
            q = "Did the person stay completely still at the marked spot for the whole interval, no tripod touched?"
        else:
            q = "Was the path and pace followed as instructed (outside while learning, no one else in view, no tripod touched)?"
        return self.yes(f"  {q} {procedure}", True)

    def finish(self, rec, viewer):
        meta = super().finish(rec, viewer)
        if rec.get("session_abs"):
            events = read_events(rec["session_abs"])
            start = rec.get("start_epoch") or 0.0
            rec["marks"] = [{"epoch": t, "offset_s": round(t - start, 1), "label": lb} for t, lb in events]
            labels = ("go", "done") if rec["protocol"] == "active" else ("clean_start", "clean_end")
            rec["interval"] = interval_from_events(events, *labels)
            self.save()
        return meta

    # -- speech / helpers ---------------------------------------------------
    def cue(self, text):
        if self.speak:
            self.speak(text)

    def trial_mark(self, t, rec, viewer):
        rec["trial_mark_epoch"] = self.mark(rec, viewer, f"trial:{t['id']}")

    @staticmethod
    def start_text(g):
        segs = g["segments"]
        if not segs:
            return g["text"]
        return f"({segs[0][0][0]:g}, {segs[0][0][1]:g}) m"

    def where(self, t):
        return "\n".join(f"  {g['who']}: {g['key']}  {g['text']}" for g in t["geometry"])

    # -- instructions -------------------------------------------------------
    def intro(self):
        o = self.o
        geo = resolve_geometry(o, self.tripods)
        lines = ["GUIDED RIG-V2 " + ("SHAKEDOWN  (one pilot trial: NOT holdout data, never reported)" if self.shakedown
                                  else "HOLDOUT COLLECTION") + "  (tracking settings FROZEN)", ""]
        lines += plan_lines(self.trials, o)
        lines += ["", "Every recording is: python3 " + " ".join([VIEWER] + FIXED) + " --scenario ... [--people ...] --notes ...",
                  "", "TAPE MARKS - verify before you start (world frame: origin = rig centre, x toward S3, y toward S1):"]
        lines += geometry_lines(geo)
        lines += ["",
                  f"  * Walk lines and lanes must stay at least {MIN_CLEARANCE_M:g} m from every tripod, and a person must never "
                  "touch one.",
                  "  * H07 lanes: about 1 m apart, both people visible at once, opposite directions, passing near the centre.",
                  "  * DO NOT touch, bump or move any tripod or sensor, until the very end.",
                  f"  * Active trials: stay OUTSIDE {o.learn_s:g} s while the room is learned, ENTER on the cue, stand still "
                  f"{o.enter_s:g} s, GO, active interval (timed), STOP, {o.post_s:g} s still.",
                  f"  * Negative trials: empty = leave at once ({o.buffer_s:g} s), then clean; chair/fan = learn the room "
                  f"{o.learn_s:g} s, then cue, you act and LEAVE, {o.buffer_s:g} s buffer, clean_start ... clean_end.",
                  "  * Cues are spoken (macOS `say`) and printed. Type q at any Enter prompt to quit; Ctrl-C stops cleanly.",
                  "  * Do not judge trials by the live viewer. Rerun only objective failures.",
                  f"  * Manifest: {self.manifest_path}"]
        lines += [""] + checklist_lines()
        self.banner("\n".join(lines))
        self.collect_details()
        self.audio_check()
        if not self.yes("  Is every checklist item that applies to the trials you selected DONE, and does no taped "
                        "line or lane pass too close to a tripod?", False):
            raise Abort("checklist not completed")
        self.save()

    def audio_check(self):
        if not self.speak:
            self.manifest["audio_check"] = {"skipped": "--no-speak"}
            return
        self.speak(AUDIO_TEXT)
        heard = self.yes("  Did you hear the spoken cue (volume up, the speakers/headphones you will really use)?", True)
        self.manifest["audio_check"] = {"spoken": AUDIO_TEXT, "heard": heard}
        if not heard:
            raise Abort("spoken cues not audible: fix the volume/output or use --no-speak")

    def collect_details(self):
        """Fan location/setting and chair positions A/B: from the options, else asked once."""
        asked = False
        for t in self.trials:
            for key, label in (("fan_location", "Fan location (e.g. 'floor at (1.5, 1.0) m, facing the centre')"),
                               ("fan_setting", "Fan speed/setting (e.g. 'medium, oscillation off')"),
                               ("chair_position_a", "Chair position A (before the move), if you want it recorded"),
                               ("chair_position_b", "Chair position B (after the move), if you want it recorded")):
                if key in t["details"] and not t["details"][key]:
                    if not asked:
                        self.say("\n  Details for the manifest (Enter = 'not recorded'):")
                        asked = True
                    t["details"][key] = self.prompt(f"  {t['id']}: {label}: ").strip() or "not recorded"

    def trial_header(self, t, attempt):
        o = self.o
        head = f"TRIAL {t['id']}  attempt {attempt}:  {t['name']}  [frozen tracking flags]"
        if t.get("shakedown"):
            head += "\n*** SHAKEDOWN: does NOT count as H01-R1 and is never holdout data ***"
        common = [f"Command: {command_text(t)}", "", "DO NOT touch or move any tripod or sensor.",
                  "Judge nothing by the live viewer; do not open the browser."]
        if t["kind"] == "active":
            people = " and ".join(t["people"])
            body = [f"PEOPLE: {people}. Everyone starts OUTSIDE the radar area, with the keyboard.",
                    "The viewer learns the empty room first: NOBODY may be in the radar area then.", ""]
            body += ["WHERE:", self.where(t)]
            if t.get("speed"):
                body += [f"PACE: {SPEEDS[t['speed']]}"]
            body += ["", "What happens next (cues are spoken and printed):",
                     "  1. press Enter  2. the viewer + radars start (about 15-60 s): stay OUTSIDE",
                     f"  3. 'RECORDING IS ACTIVE': stay OUTSIDE for {o.learn_s:g} s (background learning)",
                     f"  4. 'ENTER': go to your start mark, stand completely still ({t['enter_s']:g} s)",
                     f"  5. 'GO': the active interval starts and lasts {t['duration_s']:g} s (the script marks GO and DONE)",
                     f"  6. 'STOP': stand still; {o.post_s:g} s later the recording is stopped and saved"]
        else:
            body = {"empty": ["Nothing stays in the room. Start with the room empty except for you.",
                              "  1. press Enter  2. the viewer + radars start  3. LEAVE THE RADAR AREA IMMEDIATELY",
                              f"  4. {o.buffer_s:g} s exit buffer  5. clean interval ({t['duration_s']:g} s), nobody in the area"],
                    "chair": [f"The chair is at position A before you start: {t['details'].get('chair_position_a') or 'not given'}.",
                              "  1. press Enter, stay OUTSIDE while the room is learned (chair at A)",
                              f"  2. cue: move the chair to position B ({t['details'].get('chair_position_b') or 'not given'}) "
                              "and LEAVE immediately",
                              f"  3. {o.buffer_s:g} s buffer  4. clean interval ({t['duration_s']:g} s) with the chair at B, nobody in view"],
                    "fan": [f"The fan is in place and OFF: {t['details'].get('fan_location') or 'location not given'}, "
                            f"setting {t['details'].get('fan_setting') or 'not given'}.",
                            "  1. press Enter, stay OUTSIDE while the room is learned (fan OFF)",
                            "  2. cue: turn the fan ON and LEAVE the radar area immediately",
                            f"  3. {o.buffer_s:g} s buffer  4. clean interval ({t['duration_s']:g} s), fan running, nobody in view"],
                    }[t["scenario"]]
        bad = [g for g in t["geometry"] if g["clearance_m"] is not None and g["clearance_m"] < MIN_CLEARANCE_M]
        warn = [f"WARNING: {g['key']} passes {g['clearance_m']:.2f} m from {g['nearest']}" for g in bad]
        self.banner(head + "\n" + "\n".join(common + [""] + body + warn))

    # -- protocols ------------------------------------------------------------
    def attempt_active(self, t, rec, viewer):
        o = self.o
        self.start_viewer(rec, viewer)
        self.trial_mark(t, rec, viewer)
        people = " and ".join(t["people"])
        self.cue(f"Recording started. {people}, stay outside while the room is learned.")
        self.banner("STAY COMPLETELY OUTSIDE THE RADAR AREA\n"
                    "The viewer is learning the empty room. Do not enter. Do not touch any tripod.")
        self.countdown(o.learn_s, "LEARNING the empty room, everyone OUTSIDE", step=5)
        if t["scenario"] == "two_people":
            lines = ["BOTH PEOPLE: ENTER NOW", "Go to your own start mark:", self.where(t),
                     "Stand completely still and wait for GO."]
            self.cue("Both people, enter now, and stand still on your start marks.")
        elif t.get("still") == "sit":
            lines = [f"ENTER  --  sit on the chair at {self.start_text(t['geometry'][0])}",
                     "Sit down, stay seated and completely still."]
            self.cue("Enter now. Sit on the chair and stay still.")
        elif t.get("still") == "stand":
            lines = [f"ENTER  --  stand at the marked spot {self.start_text(t['geometry'][0])}",
                     "Stand completely still."]
            self.cue("Enter now. Stand on the mark and stay still.")
        else:
            lines = [f"ENTER  --  {t['people'][0]}: go to the START MARK now",
                     f"Start: {self.start_text(t['geometry'][0])}", "Then stand completely still."]
            self.cue(f"{t['people'][0]}, enter now, and stand still on the start mark.")
        self.banner("\n".join(lines))
        rec["enter_epoch"] = self.clock()
        rec["enter_offset_s"] = round(rec["enter_epoch"] - rec["start_epoch"], 1)
        self.countdown(t["enter_s"], "reach your start position and stand STILL", step=1)
        if t["scenario"] == "two_people":
            go = ("GO  --  BOTH start walking your own lane now\nOpposite directions, about 1 m apart. Pass near the "
                  "centre,\nturn at the end marks and keep going until STOP.")
            self.cue("Go. Both start walking your own lane.")
        elif t.get("still"):
            go = "GO  --  stay completely still until STOP"
            self.cue("Go. Stay still.")
        else:
            go = f"GO  --  walk the marked line back and forth, {SPEEDS[t['speed']]}, until STOP"
            self.cue(f"Go. Walk back and forth, {SPEEDS[t['speed']].split(' (')[0].lower()}.")
        self.banner(go)
        rec["go_epoch"] = self.mark(rec, viewer, "go", manual_fallback=False)
        self.save()
        self.countdown(t["duration_s"], "ACTIVE INTERVAL (until STOP)", step=5)
        rec["done_epoch"] = self.mark(rec, viewer, "done", manual_fallback=False)
        rec["go_done_recorded"] = rec["go_epoch"] is not None and rec["done_epoch"] is not None
        self.save()
        self.cue("Stop. Stand still.")
        self.banner("STOP  --  stand still" if rec["go_done_recorded"] else "STOP  --  (GO/DONE NOT RECORDED)")
        self.countdown(o.post_s, "STAY STILL, then the recording stops")

    def attempt_negative(self, t, rec, viewer):
        o, kind = self.o, t["scenario"]
        self.start_viewer(rec, viewer)
        self.trial_mark(t, rec, viewer)
        if kind == "empty":
            self.cue("Recording started. Leave the radar area immediately.")
            self.banner("LEAVE THE RADAR AREA IMMEDIATELY\n" + "outside the radar area: out of the room if you can, "
                        "else out of view of all three sensors")
            self.countdown(o.buffer_s, "leave / get out of view", step=15)
        else:
            what = {"chair": "the chair is at position A", "fan": "the fan is OFF"}[kind]
            self.cue(f"Recording started. Stay outside while the room is learned, {what}.")
            self.banner(f"STAY COMPLETELY OUTSIDE THE RADAR AREA\nThe viewer is learning the empty room ({what}).")
            self.countdown(o.learn_s, "LEARNING the empty room, stay OUTSIDE", step=5)
            if kind == "fan":
                act, label, spoken = ("TURN THE FAN ON NOW, THEN LEAVE THE RADAR AREA IMMEDIATELY", "fan_on_cue",
                                      "Turn the fan on now, then leave the radar area immediately.")
            else:
                act, label, spoken = ("MOVE THE CHAIR TO POSITION B NOW, THEN LEAVE THE RADAR AREA IMMEDIATELY",
                                      "chair_move_cue", "Move the chair to position B now, then leave immediately.")
            self.banner(act)
            self.cue(spoken)
            rec["disturbance_cue_epoch"] = self.clock()
            rec["disturbance_cue_offset_s"] = round(rec["disturbance_cue_epoch"] - rec["start_epoch"], 1)
            rec["disturbance_cue_mark_epoch"] = self.mark(rec, viewer, label)
            self.save()
            self.countdown(o.buffer_s, "EXIT BUFFER: do it, leave, stay out of view", step=15)
        self.banner(f"CLEAN INTERVAL STARTS NOW  ({t['duration_s']:g} s)\n"
                    "Nobody in the radar area. Do not come back until told.")
        self.cue("Clean interval started. Stay out of the radar area.")
        rec["clean_start_epoch"] = self.clock()
        rec["clean_start_offset_s"] = round(rec["clean_start_epoch"] - rec["start_epoch"], 1)
        m1 = self.mark(rec, viewer, "clean_start")
        self.save()
        self.countdown(t["duration_s"], "CLEAN INTERVAL", step=30)
        rec["clean_end_epoch"] = self.clock()
        m2 = self.mark(rec, viewer, "clean_end")
        rec["clean_marks_recorded"] = m1 is not None and m2 is not None
        rec["clean_start_mark_epoch"], rec["clean_end_mark_epoch"] = m1, m2
        self.save()
        self.cue("Clean interval over. You may return.")
        self.banner("YOU MAY RETURN NOW\nThe recording is being stopped and saved.")

    # -- summary --------------------------------------------------------------
    def print_summary(self):
        lines = ["SUMMARY"]
        bad, got = [], 0
        for t in self.trials:
            tries = [r for r in self.manifest["trials"] if r["id"] == t["id"]]
            good = [r for r in tries if r["status"] == "valid"]
            got += bool(good)
            lines.append(f"  {t['id']:<7}{t['name']:<42}" + (f"session {good[-1]['session_dir']}" if good
                                                              else ("NOT COLLECTED" if tries else "NOT RUN")))
            bad += [r for r in tries if r["status"] != "valid"]
        lines.append(f"  {got} of {len(self.trials)} trials collected")
        if self.shakedown:
            lines.append("  SHAKEDOWN: not holdout data. Check it with: python3 run_holdout_collection.py --verify "
                         + str(self.manifest_path))
        if bad:
            lines.append("  Not valid, do not use: " + ", ".join(
                f"{r['id']}#{r['attempt']} {r['status']} ({r['session_dir'] or 'no session'})" for r in bad))
        lines.append(f"  Manifest: {self.manifest_path}")
        self.banner("\n".join(lines))


FPS_EXPECTED = 8.0          # a healthy sensor delivers ~9.5 fps with --freerun; below this is a warning
DURATION_TOL_S = 3.0        # GO->DONE / clean interval may differ from the plan by this much


def integrity_report(manifest_path, loader=ab.load_frames, viewer_parser=None):
    """[(level, text)] with level OK / WARN / FAIL for every trial attempt in a manifest.

    COLLECTION INTEGRITY ONLY: sensors, fps, marks, durations, closing, notes, frozen flags, runner
    errors. It never replays or looks at detections or tracks. The viewer does not log its own
    tracker settings, so the frozen flags are checked on the launch command in the manifest, parsed
    with the viewer's own argument parser.
    """
    if viewer_parser is None:
        from radar_dash_viewer import build_parser as viewer_parser
    mp = Path(manifest_path)
    m = json.loads(mp.read_text())
    root, stem = mp.parent, mp.name[:-len(".manifest.json")]
    out = []

    def add(level, text):
        out.append((level, text))

    def check(cond, ok, bad, level="FAIL"):
        add("OK" if cond else level, ok if cond else bad)

    fz = m.get("frozen", {})
    check(fz.get("candidate_flags") == CANDIDATE and fz.get("common_flags") == ab.COMMON,
          "manifest freeze block: " + " ".join(FIXED), "manifest freeze block differs from the frozen flags")
    check(bool(fz.get("sha256")) and bool(fz.get("git_head")), "freeze hashes and git HEAD recorded",
          "freeze hashes / git HEAD missing from the manifest", "WARN")
    if fz.get("tracking_py_modified"):
        add("WARN", "tracking.py had uncommitted changes when the manifest was written")
    audio = m.get("audio_check", {})
    check(audio.get("heard") is True or "skipped" in audio, f"audio check: {audio}", f"audio check missing or failed: {audio}",
          "WARN")
    if m.get("excluded_from_holdout"):
        add("OK", "manifest says: " + m.get("dataset", "excluded from holdout"))
    if not m.get("trials"):
        add("FAIL", "no trial attempts in the manifest")
    for rec in m.get("trials", []):
        tag = f"[{rec['id']} #{rec['attempt']}]"

        def t_check(cond, ok, bad, level="FAIL"):
            check(cond, f"{tag} {ok}", f"{tag} {bad}", level)
        if rec["status"] != "valid":
            add("WARN", f"{tag} status is {rec['status']}: this attempt is not used")
        sess = Path(rec["session_abs"]) if rec.get("session_abs") else None
        if sess is None or not sess.is_dir():
            add("FAIL", f"{tag} no session folder recorded or found")
            continue
        meta = read_json(sess / "meta.json") or {}
        t_check(rec["session_dir"] == f"data/{sess.name}" and sess.name == rec.get("session_name"),
                f"session directory recorded correctly: {rec['session_dir']}", "session directory in the manifest is inconsistent")
        closed = "end_epoch" in meta
        t_check(closed and rec.get("recording_closed") is True and rec.get("viewer_exit_code") == 0,
                "recording closed cleanly (end_epoch written, viewer exit code 0)",
                f"not closed cleanly (end_epoch {'yes' if closed else 'MISSING'}, exit code {rec.get('viewer_exit_code')})")
        problems = [n for n in rec.get("notes", []) if "runner error" in n or "sensor health" in n or "interrupted" in n]
        t_check(not problems and not rec.get("sensor_problems"), "no runner errors or sensor problems recorded",
                f"runner notes: {problems or rec.get('sensor_problems')}")
        log = root / f"{stem}_{rec['id']}_try{rec['attempt']}.viewer.log"
        if log.exists():
            t_check("Traceback" not in log.read_text(errors="replace"), "viewer log has no traceback", "viewer log contains a traceback")
        else:
            add("WARN", f"{tag} viewer log not found: {log.name}")
        # notes / labels / trial mark
        t_check(meta.get("scenario") == rec["scenario"] and sess.name.endswith("_" + rec["scenario"]) and
                meta.get("people", "") == ",".join(rec["people"]),
                f"scenario {rec['scenario']!r} and people {meta.get('people', '')!r} in meta.json match",
                f"meta.json scenario/people ({meta.get('scenario')!r}, {meta.get('people')!r}) differ from the manifest")
        t_check(str(meta.get("notes", "")).startswith(rec["notes_argument"]), "meta.json notes carry the trial label and path",
                "meta.json notes do not start with the trial notes")
        # frozen flags on the launch command
        argv = rec.get("executed_argv", [])
        flags_ok = argv[1:2 + len(FIXED)] == [VIEWER] + FIXED
        try:
            a = viewer_parser().parse_args(argv[2:])
            parsed = (a.xy_cluster and a.eps == 0.6 and a.max_misses == 50 and a.no_classify and a.record and a.freerun
                      and not a.sparse and a.room == "lab" and a.live == "sensors.mac.json")
        except SystemExit:
            parsed = False
        t_check(flags_ok and bool(parsed) and rec.get("tracking_flags") == CANDIDATE,
                "launch command = frozen flags (--xy-cluster --eps 0.6 --max-misses 50 --no-classify --freerun, no --sparse)",
                "launch command differs from the frozen flags")
        # events
        events = read_events(sess)
        labels = [lb for _, lb in events]
        t_check(bool(labels) and labels[0] == f"trial:{rec['id']}", f"trial mark trial:{rec['id']} is the first event",
                f"first event is {labels[:1]}, expected trial:{rec['id']}")
        start_l, end_l = ("go", "done") if rec["protocol"] == "active" else ("clean_start", "clean_end")
        iv = interval_from_events(events, start_l, end_l)
        t_check(iv["marks_recorded"], f"{start_l} and {end_l} present in events.csv", f"{start_l}/{end_l} missing in events.csv")
        if iv["marks_recorded"]:
            planned = rec["planned_duration_s"]
            t_check(abs(iv["duration_s"] - planned) <= DURATION_TOL_S,
                    f"interval {iv['duration_s']:.1f} s vs planned {planned:g} s",
                    f"interval {iv['duration_s']:.1f} s differs from planned {planned:g} s by more than {DURATION_TOL_S:g} s")
            t_check(rec.get("interval", {}).get("start_epoch") == iv["start_epoch"] and
                    rec.get("interval", {}).get("end_epoch") == iv["end_epoch"],
                    "manifest interval = events.csv", "manifest interval differs from events.csv")
            keys = ("go_epoch", "done_epoch") if rec["protocol"] == "active" else ("clean_start_mark_epoch", "clean_end_mark_epoch")
            t_check((rec.get(keys[0]), rec.get(keys[1])) == (iv["start_epoch"], iv["end_epoch"]),
                    "manifest mark epochs = events.csv", "manifest mark epochs differ from events.csv")
        if meta.get("start_epoch") is not None and closed:
            t_check(all(meta["start_epoch"] <= t <= meta["end_epoch"] for t, _ in events),
                    "all marks fall inside the recording", "a mark lies outside the recording time")
            t_check(abs(rec.get("start_epoch", 0) - meta["start_epoch"]) < 1e-3, "manifest start time = meta.json",
                    "manifest start time differs from meta.json")
        if rec["protocol"] == "active" and iv["marks_recorded"]:
            planned_enter = next((x["enter_s"] for x in m.get("trial_plan", []) if x["id"] == rec["id"]), 0)
            need = m.get("settings", {}).get("learn_s", 0) + planned_enter
            go_at = iv["start_epoch"] - meta.get("start_epoch", iv["start_epoch"])
            t_check(go_at >= need - 2.0, f"GO came {go_at:.0f} s after the recording started (room learned first, >= {need:g} s)",
                    f"GO only {go_at:.0f} s after the recording started; the room needs {need:g} s of empty learning")
        if rec["scenario"] in ("chair", "fan"):
            cue = "chair_move_cue" if rec["scenario"] == "chair" else "fan_on_cue"
            ok = cue in labels and "clean_start" in labels and labels.index(cue) < labels.index("clean_start")
            t_check(ok, f"{cue} marked before clean_start", f"{cue} missing or after clean_start")
        # sensors
        if closed and iv["marks_recorded"]:
            n_s = len(meta.get("sensor_layout") or []) or 3
            whole = meta["end_epoch"] - meta["start_epoch"]
            counts = meta.get("frames_by_sensor", {})
            frames = loader(str(sess), iv["start_epoch"], iv["end_epoch"])
            span = iv["end_epoch"] - iv["start_epoch"]
            for i in range(n_s):
                fps_all = counts.get(str(i), 0) / whole
                ts = sorted(t for sid, t in frames if sid == i)
                fps_iv = len(ts) / span
                gap = max(b - a for a, b in zip([iv["start_epoch"]] + ts, ts + [iv["end_epoch"]]))
                level = ("FAIL" if min(fps_all, fps_iv) < ab.MIN_FPS or gap > ab.MAX_GAP_S
                         else "WARN" if min(fps_all, fps_iv) < FPS_EXPECTED else "OK")
                add(level, f"{tag} sensor {i}: {fps_all:.1f} fps whole recording, {fps_iv:.1f} fps in the interval, "
                           f"longest silence {gap:.2f} s (healthy ~9.5 fps, fail < {ab.MIN_FPS:g} fps or > {ab.MAX_GAP_S:g} s)")
    return out


def print_integrity(report):
    for level, text in report:
        print(f"  [{level:<4}] {text}")
    counts = {lv: sum(1 for x, _ in report if x == lv) for lv in ("OK", "WARN", "FAIL")}
    print(f"\n  collection integrity: {counts['OK']} OK, {counts['WARN']} WARN, {counts['FAIL']} FAIL "
          "(nothing about tracking or detections was looked at)")
    return counts["FAIL"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan and commands only")
    ap.add_argument("--only", type=str.upper, metavar="ID", help="one trial (H01-R2) or all repetitions of one (H01)")
    ap.add_argument("--from", dest="from_id", type=str.upper, metavar="ID", help="this trial and everything after it")
    ap.add_argument("--shakedown", action="store_true",
                    help="ONE pilot trial with the H01 protocol (scenario 'shakedown', own manifest); "
                         "excluded from the holdout and never analysed")
    ap.add_argument("--verify", metavar="MANIFEST",
                    help="check the collection integrity of a manifest (sensors, marks, closing, flags); no tracking")
    ap.add_argument("--checklist", action="store_true", help="print the physical setup checklist and exit")
    ap.add_argument("--learn-s", dest="learn_s", type=float, default=35.0,
                    help="seconds everyone stays OUTSIDE while the room is learned (viewer learns 30 s)")
    ap.add_argument("--enter-s", dest="enter_s", type=float, default=5.0, help="time to reach the start mark before GO")
    ap.add_argument("--sit-enter-s", dest="sit_enter_s", type=float, default=10.0, help="same, for the seated trial")
    ap.add_argument("--post-s", dest="post_s", type=float, default=10.0, help="still time after STOP")
    ap.add_argument("--buffer-s", dest="buffer_s", type=float, default=45.0,
                    help="empty: time to leave; chair/fan: exit buffer after the cue, before clean_start")
    ap.add_argument("--walk-s", dest="walk_s", type=float, default=25.0, help="H01-H06 active interval")
    ap.add_argument("--two-s", dest="two_s", type=float, default=30.0, help="H07 active interval")
    ap.add_argument("--stand-s", dest="stand_s", type=float, default=60.0, help="H08 active interval")
    ap.add_argument("--sit-s", dest="sit_s", type=float, default=60.0, help="H10 active interval")
    ap.add_argument("--empty-s", dest="empty_s", type=float, default=300.0, help="H09 clean interval")
    ap.add_argument("--chair-s", dest="chair_s", type=float, default=180.0, help="H11 clean interval")
    ap.add_argument("--fan-s", dest="fan_s", type=float, default=180.0, help="H12 clean interval")
    ap.add_argument("--geometry", action="append", default=[], metavar="KEY=SPEC",
                    help="override a path/lane/spot, e.g. --geometry H01=-1.5,0:1.5,0 (keys: "
                         + ", ".join(GEOMETRY_KEYS) + "; H04-H06 follow H01)")
    ap.add_argument("--fan-location", dest="fan_location", default=None)
    ap.add_argument("--fan-setting", dest="fan_setting", default=None)
    ap.add_argument("--chair-a", dest="chair_a", default=None, help="chair position A (before the move)")
    ap.add_argument("--chair-b", dest="chair_b", default=None, help="chair position B (after the move)")
    ap.add_argument("--no-speak", dest="no_speak", action="store_true", help="print cues only, no spoken cues")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.shakedown and (args.only or args.from_id):
        ap.error("--shakedown cannot be combined with --only/--from")
    if args.verify:
        return 1 if print_integrity(integrity_report(args.verify)) else 0
    if args.checklist:
        print("\n".join(checklist_lines()))
        return 0
    tripods = tripod_positions()
    plan = build_plan(args, tripods)
    trials = [shakedown_trial(plan)] if args.shakedown else select(plan, args.only, args.from_id)
    check_commands(plan)
    check_commands([shakedown_trial(plan)])
    if args.dry_run:
        print("DRY RUN: nothing is started. Run in " + str(HERE) + "\n")
        print("\n".join(plan_lines(trials, args)))
        print("\nEvery command (prefix, then the per-trial part):\n  python3 " + " ".join([VIEWER] + FIXED))
        shown = set()
        for t in trials:                                     # one example command per scenario
            if t["scenario"] not in shown:
                shown.add(t["scenario"])
                print(f"  {t['id']:<10}{command_text(t)}")
        print("\nPaths / lanes / spots (world frame, origin = rig centre; verify the taped marks):")
        print("\n".join(geometry_lines(resolve_geometry(args, tripods))))
        print("\n" + "\n".join(checklist_lines()))
        print("\nActive trial: stay outside "
              f"{args.learn_s:g} s -> ENTER -> {args.enter_s:g} s still (seated {args.sit_enter_s:g} s) -> GO (marked) -> "
              "timed interval -> DONE (marked) -> STOP -> "
              f"{args.post_s:g} s still -> stop and save")
        print(f"Empty: leave at once, {args.buffer_s:g} s -> clean_start -> {args.empty_s:g} s -> clean_end")
        print(f"Chair / fan: learn {args.learn_s:g} s outside (chair at A / fan OFF) -> cue (move chair / fan ON, leave) -> "
              f"{args.buffer_s:g} s buffer -> clean_start -> {args.chair_s:g} / {args.fan_s:g} s -> clean_end")
        return 0
    info, hard, soft = ab.preflight()
    frozen = frozen_block()
    if frozen["tracking_py_modified"]:
        soft.append("tracking.py has uncommitted changes: the frozen tracking code is not what HEAD contains")
    if hard:
        print("Cannot start:\n  " + "\n  ".join(hard))
        return 2
    if soft:
        print("WARNING:\n  " + "\n  ".join(soft))
        if input("Type 'yes' to continue anyway: ").strip().lower() != "yes":
            return 2
    print("Rig poses from " + SENSORS + ":")
    for name, p in info["poses"].items():
        print(f"  {name}: {p}")
    print(f"cfg {info.get('cfg')} sha256 {str(info.get('cfg_sha256'))[:12]}   git {str(frozen['git_head'])[:10]}"
          + (" (+ uncommitted changes)" if frozen["git_modified_tracked_files"] else ""))
    if shutil.which("caffeinate"):          # a sleeping Mac would end a recording mid-trial
        subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    Holdout(args, HERE / "data", info=info, frozen=frozen, tripods=tripods).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
