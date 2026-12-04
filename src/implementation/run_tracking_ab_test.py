#!/usr/bin/env python3
"""Guided rig-v2 tracking A/B data collection: five recordings, fixed order, nothing analysed.

    A1 baseline walk #1   A2 baseline walk #2   B1 improved walk #1   B2 improved walk #2   E empty room

Each recording is one run of the unchanged radar_dash_viewer.py command (--record starts the
recording at startup). GO and DONE are the dashboard's own activity button: this script sends
the same HTTP callback the browser sends, then checks events.csv. If a click does not show up
there it tells you exactly which button to press. The viewer is stopped with one SIGINT, which
runs its normal shutdown (closes the recorder and the sensors).

Run from anywhere (the viewer runs in this folder):  python3 run_tracking_ab_test.py
Preview only, no hardware:                           python3 run_tracking_ab_test.py --dry-run
A manifest data/ab_test_<stamp>.manifest.json is rewritten after every step (a file, not a
folder, so `ls -dt data/*/` still finds the newest session).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWER = "radar_dash_viewer.py"
SENSORS = "sensors.mac.json"
PORT = 8050                                    # the viewer's default; the commands pass no --port
URL = f"http://127.0.0.1:{PORT}"
IMPROVED = ["--xy-cluster", "--eps", "0.6", "--max-misses", "50"]
COMMON = ["--live", SENSORS, "--freerun", "--no-classify", "--record", "--room", "lab"]
TRIALS = [
    {"id": "A1", "name": "Baseline walk #1", "arm": "baseline", "kind": "walk"},
    {"id": "A2", "name": "Baseline walk #2", "arm": "baseline", "kind": "walk"},
    {"id": "B1", "name": "Improved tracking walk #1", "arm": "improved", "kind": "walk"},
    {"id": "B2", "name": "Improved tracking walk #2", "arm": "improved", "kind": "walk"},
    {"id": "E", "name": "Clean empty-room recording", "arm": "baseline", "kind": "empty"},
]
MIN_FPS = 5.0              # a sensor averaging less than this over the recording invalidates the trial
MAX_GAP_S = 2.0            # a sensor silent this long inside the GO-DONE (or clean) window invalidates it
RECORDING_RE = re.compile(r"Recording to (\S+?)\.\s*$")
FRAMES_RE = re.compile(r"(\d+) frames recorded")


class RunnerError(Exception):
    """A recording could not be made (viewer died, sensors silent, ...)."""


class Abort(Exception):
    """The operator quit, or pressed Ctrl-C; the manifest is already saved."""


def viewer_argv(trial):
    """The viewer command line (without the python executable) for one trial."""
    args = COMMON + ["--scenario", trial["kind"]]
    if trial["kind"] == "walk":
        args += ["--people", "Raghav"]
    if trial["arm"] == "improved":
        args += IMPROVED
    return [VIEWER] + args


def command_text(trial):
    return "python3 " + " ".join(viewer_argv(trial))


def check_commands():
    """Fail fast if the five commands stop matching the experiment design."""
    walks = {t["arm"]: viewer_argv(t) for t in TRIALS if t["kind"] == "walk"}
    for t in TRIALS:
        argv = viewer_argv(t)
        assert "--no-classify" in argv and "--sparse" not in argv, t["id"]
    base, imp = walks["baseline"], walks["improved"]
    assert imp == base + IMPROVED and imp[:len(base)] == base, "A and B differ by more than the flags"
    assert IMPROVED == ["--xy-cluster", "--eps", "0.6", "--max-misses", "50"]


# ---------------------------------------------------------------------------
# Talking to the running viewer (the same callbacks the browser uses)
# ---------------------------------------------------------------------------
class Dash:
    def __init__(self, base=URL):
        self.base, self.deps, self.n = base, None, 0

    def _request(self, path, body=None):
        req = urllib.request.Request(
            self.base + path, data=None if body is None else json.dumps(body).encode(),
            headers={} if body is None else {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()

    def call(self, output_part, inputs, state=()):
        """Post one callback request, built from /_dash-dependencies (as test_dashboard does)."""
        if self.deps is None:
            self.deps = json.loads(self._request("/_dash-dependencies")[1])
        dep = next(d for d in self.deps if output_part in d["output"])
        out = dep["output"]
        outs = ([{"id": o.split(".")[0], "property": o.split(".")[1]} for o in out.strip(".").split("...")]
                if out.startswith("..") else {"id": out.split(".")[0], "property": out.split(".")[1]})
        given = dict(inputs, **dict(state))
        body = {"output": out, "outputs": outs,
                "inputs": [{"id": i["id"], "property": i["property"],
                            "value": given.get(f"{i['id']}.{i['property']}")} for i in dep["inputs"]],
                "state": [{"id": i["id"], "property": i["property"],
                           "value": given.get(f"{i['id']}.{i['property']}")} for i in dep["state"]],
                "changedPropIds": list(inputs)}
        status, data = self._request("/_dash-update-component", body)
        return None if status == 204 else json.loads(data)["response"]

    def click(self, button, text=""):
        """Click activity-btn (GO/DONE) or mark-event (with text). Returns the viewer's message."""
        self.n += 1
        r = self.call("rec-msg.children", {f"{button}.n_clicks": self.n},
                      {"event-text.value": text, "rec-ack.data": 0})
        return r["rec-msg"]["children"] if r else ""

    def frames_recorded(self):
        r = self.call("rec-badge.children", {"slow-tick.n_intervals": 1, "rec-ack.data": 1})
        m = FRAMES_RE.search(r["rec-info"]["children"])
        return int(m.group(1)) if m else 0


class Viewer:
    """One radar_dash_viewer.py process: start, wait until recording, click, stop."""

    def __init__(self, argv, log_path):
        self.argv, self.log_path = argv, log_path
        self.proc, self.lines, self.session_name, self.returncode = None, [], None, None
        self.dash = Dash()

    def start(self):
        self._log = open(self.log_path, "w")
        env = dict(os.environ, PYTHONUNBUFFERED="1")       # see "Recording to ..." immediately
        # own session: a terminal Ctrl-C reaches only this script, which stops the viewer once
        self.proc = subprocess.Popen([sys.executable] + self.argv, cwd=str(HERE), env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.append(line.rstrip())
            self._log.write(line)
            self._log.flush()
            m = RECORDING_RE.search(line)
            if m and self.session_name is None:
                self.session_name = m.group(1)

    def wait_ready(self, timeout=150.0):
        """Return once the recorder exists and frames are being written."""
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RunnerError("the viewer exited during startup:\n    " + "\n    ".join(self.lines[-12:]))
            if self.session_name:
                try:
                    if self.dash.frames_recorded() > 0:
                        return
                except OSError:
                    pass                                    # server not up yet
            time.sleep(1.0)
        raise RunnerError(f"no recorded frames after {timeout:.0f} s; last viewer output:\n    "
                          + "\n    ".join(self.lines[-12:]))

    def click(self, button, text=""):
        return self.dash.click(button, text)

    def stop(self, timeout=30.0):
        """One SIGINT = the viewer's normal shutdown (closes the recorder, then the sensors)."""
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        self.returncode = self.proc.returncode
        self._log.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def iso(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).isoformat()


def read_events(session_dir):
    try:
        with open(Path(session_dir) / "events.csv", newline="") as f:
            return [(float(r[0]), r[1]) for r in csv.reader(f) if len(r) >= 2]
    except (OSError, ValueError):
        return []


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def port_is_free(port=PORT):
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) != 0


def preflight(here=HERE):
    """(info, hard_problems, soft_warnings). Soft warnings need the operator to type 'yes'."""
    hard, soft, info = [], [], {}
    if not (here / VIEWER).exists():
        hard.append(f"{VIEWER} not found in {here}")
    mac, ref = read_json(here / SENSORS), read_json(here / "sensors.json")
    if mac is None:
        hard.append(f"{SENSORS} missing or unreadable in {here}")
    if not port_is_free():
        hard.append(f"port {PORT} is in use (another viewer running?); close it first")
    if mac is not None:
        info["sensors_json"], info["cfg"] = SENSORS, mac.get("cfg")
        info["poses"] = {s["name"]: s.get("pose") for s in mac.get("sensors", [])}
        cfg = here / str(mac.get("cfg", ""))
        if cfg.exists():
            info["cfg_sha256"] = hashlib.sha256(cfg.read_bytes()).hexdigest()
        if mac.get("cfg") != "mapping_v2.cfg":
            soft.append(f"{SENSORS} uses cfg {mac.get('cfg')!r}, not mapping_v2.cfg")
        ref_poses = {s["name"]: s.get("pose") for s in (ref or {}).get("sensors", [])}
        for name, pose in info["poses"].items():
            for k in ("x", "y", "z", "yaw", "pitch", "roll"):
                a, b = (pose or {}).get(k), (ref_poses.get(name) or {}).get(k)
                if a is None or b is None or abs(a - b) > 0.011:
                    soft.append(f"{name} pose {k}: {SENSORS} has {a}, sensors.json (rig v2) has {b}")
    return info, hard, soft


def select_trials(only=None):
    return [t for t in TRIALS if only is None or t["id"] == only]


def sensor_problems(meta, duration):
    """Sensor-health failures that invalidate a trial: a missing or slow sensor (< MIN_FPS)."""
    if not meta or duration <= 0:
        return ["no meta.json frame counts: cannot check the sensors"]
    counts = meta.get("frames_by_sensor", {})
    out = []
    for i in range(len(meta.get("sensor_layout") or []) or 3):
        n = counts.get(str(i), 0)
        if n / duration < MIN_FPS:
            out.append(f"sensor index {i} averaged {n / duration:.1f} fps ({n} frames in {duration:.0f} s; "
                       f"limit {MIN_FPS:g} fps, expected ~9.5)")
    return out


def dropout_problems(frames, n_sensors, lo, hi, max_gap=MAX_GAP_S):
    """Sensors with a silent stretch longer than max_gap inside [lo, hi].

    frames: (sensor_index, time) pairs within the window. The window edges count, so a sensor
    that never delivers in the window is one gap as long as the window.
    """
    out = []
    for i in range(n_sensors):
        ts = sorted(t for sid, t in frames if sid == i and lo <= t <= hi)
        edges = [lo] + ts + [hi]
        gap = max(b - a for a, b in zip(edges, edges[1:]))
        if gap > max_gap:
            out.append(f"sensor index {i} delivered no frames for {gap:.1f} s inside the active window "
                       f"(limit {max_gap:g} s)")
    return out


def load_frames(session_abs, lo, hi):
    """(sensor_index, time) of the recorded frames in [lo, hi], read from the saved session."""
    from load_session import load_session
    _, frames, _ = load_session(session_abs)
    return [(f["sensor"], f["t"]) for f in frames if lo <= f["t"] <= hi]


# ---------------------------------------------------------------------------
# The guided experiment
# ---------------------------------------------------------------------------
class Experiment:
    # Overridden by run_holdout_collection.py, which reuses everything else.
    NAME = "rig-v2 tracking A/B (guided collection, no analysis)"
    FILE_PREFIX = "ab_test"
    SETTING_KEYS = ("only", "learn_s", "enter_s", "post_s", "leave_s", "empty_s", "start_spot", "path", "outside")

    def __init__(self, opts, data_root, info=None, viewer_factory=Viewer, ask=input, say=print,
                 sleep=time.sleep, clock=time.time, frames_loader=load_frames):
        self.o, self.root = opts, Path(data_root)
        self.trials, self.frames_loader = self.pick_trials(opts), frames_loader
        self.viewer_factory, self.ask, self.say, self.sleep, self.clock = viewer_factory, ask, say, sleep, clock
        self.stamp = datetime.datetime.fromtimestamp(clock()).strftime("%Y%m%d_%H%M%S")
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / f"{self.FILE_PREFIX}_{self.stamp}.manifest.json"
        self.manifest = {
            "experiment": self.NAME,
            "created": iso(clock()), "rig": info or {},
            "settings": {k: getattr(opts, k) for k in self.SETTING_KEYS},
            "trials": []}

    # -- hooks (the defaults are the A/B experiment) ---------------------------
    def pick_trials(self, opts):
        return select_trials(getattr(opts, "only", None))

    def argv_for(self, trial):
        return viewer_argv(trial)

    def command_for(self, trial):
        return command_text(trial)

    def rec_fields(self, trial):
        """Extra manifest fields for one attempt."""
        return {}

    def protocol_for(self, trial):
        return self.attempt_walk if trial["kind"] == "walk" else self.attempt_empty

    def window_for(self, trial, rec):
        """(lo, hi) epochs the sensor-health dropout check looks at."""
        if trial["kind"] == "walk":
            return rec.get("go_epoch"), rec.get("done_epoch")
        return (rec.get("clean_start_mark_epoch") or rec.get("clean_start_epoch"),
                rec.get("clean_end_mark_epoch") or rec.get("clean_end_epoch"))

    def marks_missing(self, trial, rec):
        """Note text when the marks the analysis needs are missing, else None."""
        if trial["kind"] == "walk" and not rec["go_done_recorded"]:
            return "GO/DONE marks missing: trial invalid"
        return None

    def ask_validity(self, trial, rec):
        """True when the operator says the trial was clean."""
        if trial["kind"] == "walk":
            return self.yes("  Was this trial clean (same start, path and speed; nobody else in view; "
                            "no tripod touched)?", True)
        return not self.yes("  Did anyone or anything move through the radar area during the clean "
                            "interval (including you coming back early)?", False)

    # -- small helpers ------------------------------------------------------
    def save(self):
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2))
        tmp.replace(self.manifest_path)

    def banner(self, text):
        self.say("\n" + "=" * 78 + "\n  " + text.replace("\n", "\n  ") + "\n" + "=" * 78)

    def countdown(self, seconds, label, step=5):
        left = int(round(seconds))
        while left > 0:
            self.say(f"  {label} ... {left} s left")
            n = min(step, left)
            self.sleep(n)
            left -= n

    def prompt(self, text):
        try:
            answer = self.ask(text)
        except (EOFError, KeyboardInterrupt):
            raise Abort("input closed or Ctrl-C")
        if answer.strip().lower() == "q":
            raise Abort("operator quit")
        return answer

    def yes(self, text, default):
        a = self.prompt(text + (" [Y/n]: " if default else " [y/N]: ")).strip().lower()
        return default if not a else a.startswith("y")

    def mark(self, rec, viewer, label, manual_fallback=True):
        """Write a mark through the dashboard and confirm it in events.csv; epoch or None.

        manual_fallback=False (timed trials, nobody at the laptop): a go/done that does not
        register is not repeated by hand, it just returns None and the trial is invalid.
        """
        activity = label in ("go", "done")
        button, text = ("activity-btn", "") if activity else ("mark-event", label)

        def seen():
            return sum(1 for _, lb in read_events(rec["session_abs"]) if lb == label)

        before = seen()
        for attempt in (1, 2):
            try:
                msg = viewer.click(button, text)
            except Exception as e:                      # connection trouble: look at the file anyway
                msg = f"click failed: {e}"
            if seen() > before:
                return [t for t, lb in read_events(rec["session_abs"]) if lb == label][-1]
            self.say(f"  ({label}: not recorded yet - {msg})")
            self.sleep(1.2)                             # past the viewer's 1 s click debounce
        if not activity:
            self.say(f"  WARNING: mark '{label}' not recorded; the manifest timestamps still apply.")
            return None
        if not manual_fallback:
            self.say(f"  {label} did not register in events.csv: this trial will be marked invalid.")
            return None
        word = {"go": "Start activity", "done": "End activity"}[label]
        self.banner(f"AUTOMATIC {label.upper()} FAILED - DO IT BY HAND NOW\n"
                    f"In the browser open {URL}\nand click the button labelled \"{word}\" (right panel).")
        self.prompt(f"  Press Enter right after you clicked \"{word}\": ")
        if seen() > before:
            return [t for t, lb in read_events(rec["session_abs"]) if lb == label][-1]
        self.say(f"  {label} still not in events.csv: this trial will be marked invalid.")
        return None

    # -- instructions -------------------------------------------------------
    def intro(self):
        o = self.o
        lines = ["GUIDED RIG-V2 A/B DATA COLLECTION", "",
                 "Recordings, in this order:" if len(self.trials) > 1 else "Single recording (--only):"]
        for t in self.trials:
            lines.append(f"  {t['id']:<3}{t['name']:<28}{command_text(t)}")
        if len({t["arm"] for t in self.trials if t["kind"] == "walk"}) > 1:
            lines += ["", "The ONLY difference between A and B: " + " ".join(IMPROVED)]
        lines += [""]
        lines += [
                  "Controls for the whole experiment:",
                  "  * DO NOT touch, bump or move any tripod or sensor, until the very end.",
                  "  * Same room, same person, same radar config (mapping_v2.cfg), --no-classify, no --sparse.",
                  f"  * Walk trials: start spot = {o.start_spot}",
                  f"    path = {o.path}",
                  "    Use approximately the same path and speed in all four walk trials.",
                  f"  * Each walk: stay OUTSIDE the radar area while the viewer learns the empty room "
                  f"({o.learn_s:g} s), then ENTER and stand still at the start spot ({o.enter_s:g} s),",
                  f"    then GO, you walk, you press Enter (DONE), {o.post_s:g} s still.",
                  f"  * Empty room: leave the radar area IMMEDIATELY when recording starts ({o.leave_s:g} s buffer), "
                  f"then {o.empty_s:g} s clean, nobody in the radar area.",
                  "  * Type q at any Enter prompt to quit; Ctrl-C stops the viewer cleanly.",
                  f"  * Manifest: {self.manifest_path}"]
        self.banner("\n".join(lines))

    def trial_header(self, t, attempt):
        o = self.o
        head = f"TRIAL {t['id']}  attempt {attempt}:  {t['name']}  [{t['arm']} tracking flags]"
        common = [f"Command: {command_text(t)}", "",
                  "DO NOT touch or move any tripod or sensor."]
        if t["kind"] == "walk":
            body = ["BEFORE you press Enter: be OUTSIDE the radar detection area (with the keyboard).",
                    "The viewer learns the empty room first: you must NOT be in the radar area then.",
                    f"START POSITION (you go there later): {o.start_spot}",
                    f"WALK: {o.path}",
                    "Use approximately the same path and speed as in every other walk trial.", "",
                    "What happens next:",
                    "  1. you press Enter  2. the viewer + radars start (about 15-60 s): stay OUTSIDE",
                    f"  3. 'RECORDING IS ACTIVE': keep staying OUTSIDE for {o.learn_s:g} s (background learning)",
                    f"  4. 'ENTER - move to the starting position now': go there, stand still ({o.enter_s:g} s)",
                    "  5. 'GO - start walking now': walk your path",
                    "  6. when finished, stand still and press Enter (this marks DONE)",
                    f"  7. stay still {o.post_s:g} s while the recording is stopped and saved"]
        else:
            body = ["Start with the room empty except for you, preparing the test.",
                    f"OUTSIDE AREA: {o.outside}", "",
                    "What happens next:",
                    "  1. you press Enter  2. the viewer + radars start (about 15-60 s)",
                    f"  3. 'RECORDING IS ACTIVE': LEAVE THE RADAR AREA IMMEDIATELY ({o.leave_s:g} s buffer)",
                    f"  4. 'CLEAN EMPTY INTERVAL STARTS NOW': nobody in the radar area for {o.empty_s:g} s",
                    "  5. 'YOU MAY RETURN': the recording is stopped and saved"]
        self.banner(head + "\n" + "\n".join(common + body))

    # -- one attempt ----------------------------------------------------------
    def start_viewer(self, rec, viewer):
        self.say("  Starting the viewer and the three radars (do not touch anything)...")
        viewer.start()
        viewer.wait_ready()
        rec["session_name"] = viewer.session_name
        rec["session_dir"] = f"data/{viewer.session_name}"
        rec["session_abs"] = str(self.root / viewer.session_name)
        meta = read_json(Path(rec["session_abs"]) / "meta.json") or {}
        rec["start_epoch"] = meta.get("start_epoch", self.clock())
        rec["start_iso"] = iso(rec["start_epoch"])
        self.save()
        self.banner(f"RECORDING IS ACTIVE  ->  {rec['session_dir']}")

    def attempt_walk(self, rec, viewer):
        o = self.o
        self.start_viewer(rec, viewer)
        self.banner("STAY COMPLETELY OUTSIDE THE RADAR AREA\n"
                    "The viewer is learning the empty room. Do not enter. Do not touch any tripod.")
        self.countdown(o.learn_s, "LEARNING the empty room, stay OUTSIDE", step=5)
        self.banner("ENTER  --  move to the starting position now\n"
                    f"Go to: {o.start_spot}\nThen stand completely still.")
        rec["enter_epoch"] = self.clock()
        rec["enter_offset_s"] = round(rec["enter_epoch"] - rec["start_epoch"], 1)
        self.countdown(o.enter_s, "reach the start position and stand STILL", step=1)
        self.banner("GO  --  start walking now")
        rec["go_epoch"] = self.mark(rec, viewer, "go")
        self.save()
        note = self.prompt("  Walk your path. When finished, stand still and press Enter "
                           "(you may type a note first if something went wrong): ")
        if note.strip():
            rec["notes"].append(f"reported at DONE: {note.strip()}")
        rec["done_epoch"] = self.mark(rec, viewer, "done")
        rec["go_done_recorded"] = rec["go_epoch"] is not None and rec["done_epoch"] is not None
        self.save()
        self.banner("DONE recorded" if rec["go_done_recorded"] else "DONE NOT RECORDED")
        self.countdown(o.post_s, "STAY STILL (post-walk), then the recording stops")

    def attempt_empty(self, rec, viewer):
        o = self.o
        self.start_viewer(rec, viewer)
        self.banner("LEAVE THE RADAR AREA IMMEDIATELY\n" + o.outside)
        self.countdown(o.leave_s, "leave / get out of view", step=15)
        self.banner(f"CLEAN EMPTY INTERVAL STARTS NOW  ({o.empty_s:g} s)\n"
                    "Nobody in the radar area. Do not come back until told.")
        rec["clean_start_epoch"] = self.clock()
        rec["clean_start_offset_s"] = round(rec["clean_start_epoch"] - rec["start_epoch"], 1)
        m1 = self.mark(rec, viewer, "clean_empty_start")
        self.save()
        self.countdown(o.empty_s, "CLEAN EMPTY INTERVAL", step=30)
        rec["clean_end_epoch"] = self.clock()
        m2 = self.mark(rec, viewer, "clean_empty_end")
        rec["clean_marks_recorded"] = m1 is not None and m2 is not None
        rec["clean_start_mark_epoch"], rec["clean_end_mark_epoch"] = m1, m2
        self.save()
        self.banner("YOU MAY RETURN NOW\nThe recording is being stopped and saved.")

    def finish(self, rec, viewer):
        """Stop the viewer once, read what the recorder wrote, print the session directory."""
        try:
            viewer.stop()
        except Exception as e:
            rec["notes"].append(f"stopping the viewer raised: {e}")
        rec["viewer_exit_code"] = getattr(viewer, "returncode", None)
        rec["end_epoch"] = self.clock()
        rec["end_iso"] = iso(rec["end_epoch"])
        meta = read_json(Path(rec["session_abs"]) / "meta.json") if rec.get("session_abs") else None
        rec["recording_closed"] = bool(meta and "end_epoch" in meta)
        if meta:
            rec["frame_count"] = meta.get("frame_count")
            rec["frames_by_sensor"] = meta.get("frames_by_sensor")
        self.save()
        if rec.get("session_dir"):
            self.say(f"\n  Session saved: {rec['session_dir']}"
                     + ("" if rec["recording_closed"] else "   (WARNING: recorder not closed cleanly)"))
        return meta

    def sensor_health(self, trial, rec, meta):
        """Hard validity: every sensor >= MIN_FPS on average, and none silent for > MAX_GAP_S
        inside the GO-DONE window (walk) or the clean interval (empty)."""
        if meta and "end_epoch" in meta and "start_epoch" in meta:
            duration = meta["end_epoch"] - meta["start_epoch"]
        else:
            duration = rec["end_epoch"] - rec["start_epoch"]
        problems = sensor_problems(meta, duration)
        lo, hi = self.window_for(trial, rec)
        if meta and rec.get("session_abs") and lo is not None and hi is not None and hi > lo:
            n = len(meta.get("sensor_layout") or []) or 3
            problems += dropout_problems(self.frames_loader(rec["session_abs"], lo, hi), n, lo, hi)
        return problems

    def run_attempt(self, trial, attempt):
        self.trial_header(trial, attempt)
        rec = {"id": trial["id"], "name": trial["name"], "arm": trial.get("arm"), "kind": trial["kind"],
               "attempt": attempt, "command": self.command_for(trial),
               "executed_argv": [sys.executable] + self.argv_for(trial), "status": "pending",
               "notes": [], "session_name": None, "session_dir": None, "session_abs": None,
               "start_epoch": None, "end_epoch": None, "go_done_recorded": None}
        rec.update(self.rec_fields(trial))
        self.manifest["trials"].append(rec)
        self.save()
        try:
            self.prompt("  Press Enter when you are in position and ready (q = quit): ")
        except Abort:
            rec["status"] = "not_started"
            self.save()
            raise
        viewer = self.viewer_factory(self.argv_for(trial),
                                     self.root / f"{self.FILE_PREFIX}_{self.stamp}_{trial['id']}_try{attempt}.viewer.log")
        status = None
        try:
            self.protocol_for(trial)(rec, viewer)
        except RunnerError as e:
            status = "failed"
            rec["notes"].append(f"runner error: {e}")
            self.say(f"\n  ERROR: {e}")
        except (KeyboardInterrupt, Abort) as e:
            status = "interrupted"
            rec["notes"].append(f"interrupted by the operator ({type(e).__name__})")
        finally:
            meta = self.finish(rec, viewer)
        if status == "interrupted":
            rec["status"] = status
            self.save()
            raise Abort("interrupted")
        if status == "failed":
            rec["status"] = "failed"
            self.save()
            return "failed"
        problems = self.sensor_health(trial, rec, meta)
        rec["sensor_problems"] = problems
        if problems:
            for w in problems:
                self.say(f"  SENSOR HEALTH FAILURE: {w}")
            rec["notes"].append("sensor health failure, trial invalid: " + "; ".join(problems))
            status = "invalid"
        elif self.marks_missing(trial, rec):
            rec["notes"].append(self.marks_missing(trial, rec))
            status = "invalid"
        elif not rec["recording_closed"]:
            rec["notes"].append("recording was not closed cleanly: trial invalid")
            status = "invalid"
        else:
            ok = self.ask_validity(trial, rec)
            if ok:
                status = "valid"
                extra = self.prompt("  Any note for the log? (Enter to skip): ").strip()
                if extra:
                    rec["notes"].append(extra)
            else:
                status = "invalid"
                rec["notes"].append("operator: " + (self.prompt("  What went wrong? ").strip() or "(no description)"))
        rec["status"] = status
        self.save()
        self.say(f"  Trial {trial['id']} attempt {attempt}: {status.upper()}")
        return status

    # -- whole experiment -----------------------------------------------------
    def run(self):
        try:
            self.intro()
            self.prompt("\n  Tripods are in place and will stay untouched. Press Enter to begin (q = quit): ")
            for trial in self.trials:
                attempt = 0
                while True:
                    attempt += 1
                    if self.run_attempt(trial, attempt) == "valid":
                        break
                    self.say(f"\n  {trial['id']} attempt {attempt} will NOT be used. Re-running {trial['id']}.")
        except Abort as e:
            self.manifest["aborted"] = str(e)
            self.save()
            self.say(f"\n  Stopped early ({e}). Everything recorded so far is in the manifest.")
        self.print_summary()

    def print_summary(self):
        lines = ["SUMMARY"]
        bad = []
        for t in self.trials:
            tries = [r for r in self.manifest["trials"] if r["id"] == t["id"]]
            good = [r for r in tries if r["status"] == "valid"]
            tag = "Empty" if t["kind"] == "empty" else f"{t['id']} {t['arm']}"
            if good:
                lines.append(f"  {tag}: session {good[-1]['session_dir']}")
            else:
                lines.append(f"  {tag}: " + ("NOT COLLECTED" if tries else "NOT RUN"))
            bad += [r for r in tries if r["status"] != "valid"]
        if bad:
            lines.append("  Not valid, do not use: " + ", ".join(
                f"{r['id']}#{r['attempt']} {r['status']} ({r['session_dir'] or 'no session'})" for r in bad))
        lines.append(f"  Manifest: {self.manifest_path}")
        self.banner("\n".join(lines))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan and commands only")
    ap.add_argument("--only", type=str.upper, choices=[t["id"] for t in TRIALS], metavar="ID",
                    help="run just one trial (" + ", ".join(t["id"] for t in TRIALS) + "), with its "
                         "normal command and protocol, into its own manifest and session")
    ap.add_argument("--learn-s", dest="learn_s", type=float, default=35.0,
                    help="walk trials: seconds to stay OUTSIDE after recording starts (default 35: "
                         "longer than the viewer's 30 s background learning)")
    ap.add_argument("--enter-s", dest="enter_s", type=float, default=5.0,
                    help="walk trials: seconds to reach the start spot and stand still before GO")
    ap.add_argument("--post-s", dest="post_s", type=float, default=10.0, help="still time after DONE")
    ap.add_argument("--leave-s", dest="leave_s", type=float, default=45.0,
                    help="empty trial: time to leave the radar area after recording starts")
    ap.add_argument("--empty-s", dest="empty_s", type=float, default=300.0,
                    help="empty trial: length of the clean interval")
    ap.add_argument("--start-spot", dest="start_spot",
                    default="the same marked spot every time (put a tape mark on the floor)")
    ap.add_argument("--path", default="the same path and pace you will use in all four walk trials")
    ap.add_argument("--outside", default="outside the radar area: out of the room if you can, else out of "
                    "view of all three sensors")
    return ap


def main():
    args = build_parser().parse_args()
    check_commands()
    if args.dry_run:
        print("DRY RUN: nothing is started. Commands (run in " + str(HERE) + "):")
        for t in select_trials(args.only):
            print(f"  {t['id']:<3}{t['name']:<28}{command_text(t)}")
        picked = select_trials(args.only)
        if any(t["kind"] == "walk" for t in picked):
            print("Walk trial (A1 A2 B1 B2), identical for all four:")
            print(f"  start viewer + recording -> stay OUTSIDE {args.learn_s:g} s (empty-room learning, "
                  f"viewer --learn 30 s)")
            print(f"  ENTER: move to the start position, {args.enter_s:g} s -> GO (marked) -> walk -> "
                  f"Enter = DONE (marked) -> still {args.post_s:g} s -> stop and save")
        if any(t["kind"] == "empty" for t in picked):
            print("Empty trial (E): start -> leave IMMEDIATELY, "
                  f"{args.leave_s:g} s buffer -> clean_empty_start mark -> {args.empty_s:g} s clean -> "
                  "clean_empty_end mark -> stop and save")
        return 0
    info, hard, soft = preflight()
    if hard:
        print("Cannot start:\n  " + "\n  ".join(hard))
        return 2
    if soft:
        print("WARNING: this does not look like the rig-v2 setup:\n  " + "\n  ".join(soft))
        if input("Type 'yes' to continue anyway: ").strip().lower() != "yes":
            return 2
    print("Rig poses from " + SENSORS + ":")
    for name, p in info["poses"].items():
        print(f"  {name}: {p}")
    print(f"cfg {info.get('cfg')} sha256 {str(info.get('cfg_sha256'))[:12]}")
    Experiment(args, HERE / "data", info=info).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
