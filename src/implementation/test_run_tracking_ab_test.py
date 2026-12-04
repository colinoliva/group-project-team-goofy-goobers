"""Tests for run_tracking_ab_test.py: no hardware, temp folders only.

The Dash part runs the real dashboard app (fake sensors) on a local server, so the runner's
GO/DONE clicks are checked against the viewer's real callbacks.
"""
import contextlib
import csv
import io
import json
import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path

from werkzeug.serving import make_server

import radar_dash_viewer as V
import run_tracking_ab_test as R
from test_dashboard import fake_live_source, mock_args

SPEC = {
    "A1": "python3 radar_dash_viewer.py --live sensors.mac.json --freerun --no-classify --record "
          "--room lab --scenario walk --people Raghav",
    "B1": "python3 radar_dash_viewer.py --live sensors.mac.json --freerun --no-classify --record "
          "--room lab --scenario walk --people Raghav --xy-cluster --eps 0.6 --max-misses 50",
    "E": "python3 radar_dash_viewer.py --live sensors.mac.json --freerun --no-classify --record "
         "--room lab --scenario empty",
}


class CommandsTest(unittest.TestCase):
    def test_commands_are_exactly_the_five_in_order(self):
        by_id = {t["id"]: R.command_text(t) for t in R.TRIALS}
        self.assertEqual([t["id"] for t in R.TRIALS], ["A1", "A2", "B1", "B2", "E"])
        self.assertEqual(by_id["A1"], SPEC["A1"])
        self.assertEqual(by_id["A2"], SPEC["A1"])
        self.assertEqual(by_id["B1"], SPEC["B1"])
        self.assertEqual(by_id["B2"], SPEC["B1"])
        self.assertEqual(by_id["E"], SPEC["E"])

    def test_only_the_tracking_flags_differ_and_no_sparse(self):
        R.check_commands()
        a = R.viewer_argv(R.TRIALS[0])
        b = R.viewer_argv(R.TRIALS[2])
        self.assertEqual(b[:len(a)], a)
        self.assertEqual(b[len(a):], ["--xy-cluster", "--eps", "0.6", "--max-misses", "50"])
        for t in R.TRIALS:
            argv = R.viewer_argv(t)
            self.assertIn("--no-classify", argv)
            self.assertNotIn("--sparse", argv)

    def test_the_viewer_parses_every_command(self):
        for t in R.TRIALS:
            args = V.build_parser().parse_args(R.viewer_argv(t)[1:])
            self.assertTrue(args.no_classify and args.record and args.freerun and not args.sparse)
            self.assertEqual(args.xy_cluster, t["arm"] == "improved" and t["kind"] == "walk")


class DashClientTest(unittest.TestCase):
    """The runner's HTTP client against the real dashboard app."""

    def test_go_done_marks_and_frames_through_the_real_callbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = fake_live_source()
            eng = V.Engine(src, 1.0, 0.4, 0.1, classify=False)
            eng.start()
            server = None
            logging.getLogger("werkzeug").setLevel(logging.ERROR)
            try:
                ctl = V.RecordingController(src, root=tmp, debounce_s=0.0)
                app = V.create_app(src, eng, ctl, mock_args(["--no-classify"]))
                ctl.start("walk", "Raghav", "lab", "")
                server = make_server("127.0.0.1", 0, app.server)
                threading.Thread(target=server.serve_forever, daemon=True).start()
                dash = R.Dash(f"http://127.0.0.1:{server.server_port}")
                for _ in range(40):
                    if dash.frames_recorded() > 0:
                        break
                    time.sleep(0.1)
                self.assertGreater(dash.frames_recorded(), 0)
                session = ctl.last_path
                self.assertIn("Activity started", dash.click("activity-btn"))
                self.assertIn("Activity ended", dash.click("activity-btn"))
                self.assertIn("Marked", dash.click("mark-event", "clean_empty_start"))
                ctl.stop()
                labels = [lb for _, lb in R.read_events(session)]
                self.assertEqual(labels, ["go", "done", "clean_empty_start"])
            finally:
                if server:
                    server.shutdown()
                eng.halt.set()


class FakeViewer:
    """Stands in for Viewer: writes a session folder like the real recorder would."""
    sessions = 0
    log = []

    EPOCH = {"go": 2000.0, "done": 2024.0, "clean_empty_start": 2000.0, "clean_empty_end": 2300.0}

    def __init__(self, argv, log_path, root, fail_go=False, frames_by_sensor=None):
        self.argv, self.root, self.fail_go = argv, root, fail_go
        self.frames_by_sensor = frames_by_sensor or {"0": 1000, "1": 1000, "2": 1000}   # over 100 s
        self.session_name, self.returncode, self.active = None, None, False

    def start(self):
        FakeViewer.log.append(("start", " ".join(self.argv)))

    def wait_ready(self):
        FakeViewer.sessions += 1
        self.session_name = f"20261203_00000{FakeViewer.sessions}_{self.argv[self.argv.index('--scenario') + 1]}"
        d = Path(self.root) / self.session_name
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"start_epoch": 999.0}))   # before the test clock (1000+)

    def click(self, button, text=""):
        label = text if button == "mark-event" else None
        events = Path(self.root) / self.session_name / "events.csv"
        if button == "activity-btn":
            if self.fail_go and not self.active:
                return "Ignored a second click."          # the go never registers
            label = "done" if self.active else "go"
            self.active = not self.active
        with open(events, "a", newline="") as f:
            csv.writer(f).writerow([self.EPOCH.get(label, 2000.0), label])
        FakeViewer.log.append(("click", label))
        return "ok"

    def stop(self):
        FakeViewer.log.append(("stop", self.session_name))
        meta_path = Path(self.root) / self.session_name / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.update(end_epoch=999.0 + 100, frame_count=sum(self.frames_by_sensor.values()),
                    frames_by_sensor=self.frames_by_sensor, sensor_layout=[{}, {}, {}])
        meta_path.write_text(json.dumps(meta))
        self.returncode = 0


def make_loader(dead=None, gap=0.0):
    """Frames every 0.1 s for 3 sensors inside the window; `dead` is silent for `gap` s mid-window."""
    def loader(session_abs, lo, hi):
        out = []
        for sid in range(3):
            t = lo + 0.05
            while t < hi:
                if not (sid == dead and lo + 5 <= t < lo + 5 + gap):
                    out.append((sid, t))
                t += 0.1
        return out
    return loader


class FlowTest(unittest.TestCase):
    FAST = ["--learn-s", "1", "--enter-s", "1", "--post-s", "1", "--leave-s", "1", "--empty-s", "1"]

    def run_experiment(self, answers, opt_args=None, loader=None, **viewer_kw):
        FakeViewer.sessions, FakeViewer.log = 0, []
        said, self.prompts = [], []

        def say(text):                           # one ordered trace of what the operator sees
            said.append(text)
            FakeViewer.log.append(("say", text))

        def sleep(seconds):
            FakeViewer.log.append(("sleep", seconds))

        answers = iter(answers)
        with tempfile.TemporaryDirectory() as tmp:
            opts = R.build_parser().parse_args(self.FAST if opt_args is None else opt_args)
            clock = iter(float(x) for x in range(1000, 100000))
            exp = R.Experiment(opts, tmp, viewer_factory=lambda a, p: FakeViewer(a, p, tmp, **viewer_kw),
                               ask=lambda p: (self.prompts.append(p), next(answers))[1], say=say, sleep=sleep,
                               clock=lambda: next(clock), frames_loader=loader or make_loader())
            exp.run()
            manifest = json.loads(exp.manifest_path.read_text())
            files = sorted(p.name for p in Path(tmp).iterdir())
            self.labels = {t["id"]: [lb for _, lb in R.read_events(t["session_abs"])]
                           for t in manifest["trials"] if t.get("session_abs")}
        return manifest, "\n".join(said), files

    def test_happy_path_runs_five_recordings_in_order(self):
        # begin; then per walk: ready, DONE note, valid, log note; empty: ready, moved?, log note
        walk = ["", "", "y", ""]
        manifest, out, _ = self.run_experiment([""] + walk * 4 + ["", "n", ""])
        self.assertEqual([t["id"] for t in manifest["trials"]], ["A1", "A2", "B1", "B2", "E"])
        self.assertTrue(all(t["status"] == "valid" for t in manifest["trials"]))
        self.assertEqual([t["go_done_recorded"] for t in manifest["trials"]],
                         [True, True, True, True, None])      # None: the empty trial has no GO/DONE
        self.assertTrue(all(t["recording_closed"] for t in manifest["trials"]))
        self.assertTrue(manifest["trials"][4]["clean_marks_recorded"])
        self.assertIn("A1 baseline: session data/20261203_000001_walk", out)
        self.assertIn("Empty: session data/20261203_000005_empty", out)
        self.assertIn("GO  --  start walking now", out)
        starts = [v for k, v in FakeViewer.log if k == "start"]
        self.assertEqual([("--xy-cluster" in s) for s in starts], [False, False, True, True, False])
        clicks = [v for k, v in FakeViewer.log if k == "click"]
        self.assertEqual(clicks, ["go", "done"] * 4 + ["clean_empty_start", "clean_empty_end"])

    def test_every_walk_learns_an_empty_room_before_you_enter(self):
        """A1, A2, B1, B2: outside 35 s, ENTER banner, 5 s to reach the spot, then GO (marked)."""
        walk = ["", "", "y", ""]
        manifest, _, _ = self.run_experiment([""] + walk * 4 + ["", "n", ""], opt_args=[])
        trace = FakeViewer.log
        starts = [i for i, (kind, _) in enumerate(trace) if kind == "start"]
        stops = [i for i, (kind, _) in enumerate(trace) if kind == "stop"]
        for k, sid in enumerate(("A1", "A2", "B1", "B2")):
            rec = manifest["trials"][k]
            self.assertEqual(rec["id"], sid)
            seg = trace[starts[k]:stops[k]]

            def index_of(text):
                return next(i for i, (kind, v) in enumerate(seg) if kind == "say" and text in v)

            outside = index_of("STAY COMPLETELY OUTSIDE THE RADAR AREA")
            enter = index_of("ENTER  --  move to the starting position now")
            go_banner = index_of("GO  --  start walking now")
            self.assertTrue(outside < enter < go_banner, sid)
            slept = lambda lo, hi: sum(v for kind, v in seg[lo:hi] if kind == "sleep")
            self.assertEqual(slept(outside, enter), 35, sid)          # empty-room learning, outside
            self.assertEqual(slept(enter, go_banner), 5, sid)         # walk to the start spot, still
            clicks = [(i, v) for i, (kind, v) in enumerate(seg) if kind == "click"]
            self.assertEqual([v for _, v in clicks], ["go", "done"], sid)
            self.assertGreater(clicks[0][0], go_banner)               # GO is marked after the banner
            self.assertEqual(slept(go_banner, len(seg)), 10, sid)     # the unchanged 10 s post-walk idle
            self.assertGreaterEqual(rec["enter_offset_s"], 0)
            self.assertLess(rec["enter_epoch"], rec["go_epoch"])
        self.assertEqual((manifest["settings"]["learn_s"], manifest["settings"]["enter_s"],
                          manifest["settings"]["post_s"]), (35.0, 5.0, 10.0))

    def test_empty_trial_says_leave_immediately_and_marks_the_clean_interval(self):
        walk = ["", "", "y", ""]
        opts = self.FAST[:-4] + ["--leave-s", "45", "--empty-s", "300"]
        manifest, _, _ = self.run_experiment([""] + walk * 4 + ["", "n", ""], opt_args=opts)
        trace = FakeViewer.log
        seg = trace[[i for i, (k, _) in enumerate(trace) if k == "start"][4]:]    # the empty trial
        said = [i for i, (k, v) in enumerate(seg) if k == "say"]
        leave = next(i for i in said if "LEAVE THE RADAR AREA IMMEDIATELY" in seg[i][1])
        clean = next(i for i in said if "CLEAN EMPTY INTERVAL STARTS NOW" in seg[i][1])
        self.assertLess(leave, clean)
        self.assertEqual(sum(v for k, v in seg[leave:clean] if k == "sleep"), 45)   # 45 s exit buffer
        stop = next(i for i, (k, _) in enumerate(seg) if k == "stop")
        self.assertEqual(sum(v for k, v in seg[clean:stop] if k == "sleep"), 300)   # 300 s clean interval
        rec = manifest["trials"][4]
        self.assertTrue(rec["clean_marks_recorded"])
        self.assertGreaterEqual(rec["clean_start_offset_s"], 0)
        self.assertLess(rec["clean_start_epoch"], rec["clean_end_epoch"])
        self.assertEqual(self.labels["E"], ["clean_empty_start", "clean_empty_end"])

    def test_invalid_trial_is_kept_and_rerun(self):
        # A1 attempt 1: operator says it was not clean -> rerun; the invalid one stays in the manifest
        first = ["", "", "n", "walked wrong way"]
        walk = ["", "", "y", ""]
        manifest, out, _ = self.run_experiment([""] + first + walk * 4 + ["", "n", ""])
        a1 = [t for t in manifest["trials"] if t["id"] == "A1"]
        self.assertEqual([(t["attempt"], t["status"]) for t in a1], [(1, "invalid"), (2, "valid")])
        self.assertIn("operator: walked wrong way", a1[0]["notes"])
        self.assertIn(a1[1]["session_dir"], out.split("SUMMARY")[1])
        self.assertIn("A1 baseline: session " + a1[1]["session_dir"], out)
        self.assertIn("Not valid, do not use: A1#1 invalid", out)

    def test_missing_go_done_makes_the_trial_invalid_automatically(self):
        # go click is ignored twice and the manual fallback does not fix it
        # begin, ready, manual-go enter, DONE enter, manual-done enter, then quit at the re-run prompt
        answers = ["", "", "", "", "", "q"]
        manifest, out, _ = self.run_experiment(answers, fail_go=True)
        a1 = manifest["trials"][0]
        self.assertEqual(a1["status"], "invalid")
        self.assertFalse(a1["go_done_recorded"])
        self.assertIn("GO/DONE marks missing", " ".join(a1["notes"]))
        self.assertIn("AUTOMATIC GO FAILED", out)

    def test_quit_at_a_prompt_saves_the_manifest_and_prints_a_summary(self):
        manifest, out, files = self.run_experiment(["", "q"])
        self.assertEqual(manifest["trials"][0]["status"], "not_started")
        self.assertEqual(manifest["aborted"], "operator quit")
        self.assertIn("A1 baseline: NOT COLLECTED", out)
        self.assertIn("Empty: NOT RUN", out)
        self.assertEqual(len([f for f in files if f.endswith(".manifest.json")]), 1)

    def test_ctrl_c_during_a_recording_stops_the_viewer_and_records_it(self):
        calls = {"n": 0}

        def ask(_p):
            calls["n"] += 1
            if calls["n"] == 3:                  # begin, ready, then the DONE prompt
                raise KeyboardInterrupt
            return ""

        FakeViewer.sessions, FakeViewer.log = 0, []
        with tempfile.TemporaryDirectory() as tmp:
            opts = R.build_parser().parse_args(self.FAST)
            exp = R.Experiment(opts, tmp, viewer_factory=lambda a, p: FakeViewer(a, p, tmp), ask=ask,
                               say=lambda s: None, sleep=lambda s: None, frames_loader=make_loader())
            exp.run()                            # Ctrl-C: stop, save, summarise, no traceback
            manifest = json.loads(exp.manifest_path.read_text())
            rec = manifest["trials"][0]
        self.assertEqual(rec["status"], "interrupted")
        self.assertIn("aborted", manifest)
        self.assertIn("stop", [k for k, _ in FakeViewer.log])
        self.assertTrue(rec["recording_closed"])

    # -- --only ---------------------------------------------------------------
    def test_only_a1_runs_just_a1_with_the_exact_baseline_command_and_protocol(self):
        answers = ["", "", "", "y", ""]            # begin, ready, DONE note, clean?, log note
        manifest, out, _ = self.run_experiment(answers, opt_args=["--only", "a1"])    # lower case works
        self.assertEqual([t["id"] for t in manifest["trials"]], ["A1"])
        rec = manifest["trials"][0]
        self.assertEqual(rec["status"], "valid")
        self.assertEqual(rec["command"], SPEC["A1"])
        self.assertEqual(rec["executed_argv"][1:], SPEC["A1"].split()[1:])
        starts = [v for k, v in FakeViewer.log if k == "start"]
        self.assertEqual(starts, [" ".join(SPEC["A1"].split()[1:])])
        for flag in ("--sparse", "--xy-cluster", "--eps", "--max-misses"):
            self.assertNotIn(flag, starts[0])
        self.assertIn("--no-classify", starts[0])
        self.assertIn("A1 baseline: session", out)
        self.assertNotIn("B1", out.split("SUMMARY")[1])
        self.assertEqual(manifest["settings"]["only"], "A1")

    def test_only_a1_keeps_the_walk_timing(self):
        """Same protocol as before: 35 s outside, ENTER, 5 s, GO, DONE, 10 s still."""
        self.run_experiment(["", "", "", "y", ""], opt_args=["--only", "A1"])      # real defaults
        trace = FakeViewer.log
        said = lambda text: next(i for i, (k, v) in enumerate(trace) if k == "say" and text in v)
        outside, enter = said("STAY COMPLETELY OUTSIDE THE RADAR AREA"), said("ENTER  --  move to the starting")
        go = said("GO  --  start walking now")
        done = next(i for i, (k, v) in enumerate(trace) if k == "click" and v == "done")
        slept = lambda lo, hi: sum(v for k, v in trace[lo:hi] if k == "sleep")
        self.assertEqual(slept(outside, enter), 35)
        self.assertEqual(slept(enter, go), 5)
        self.assertEqual(slept(done, len(trace)), 10)

    def test_only_rejects_an_unknown_trial(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            R.build_parser().parse_args(["--only", "Z9"])

    # -- sensor health ----------------------------------------------------------
    def test_a_slow_sensor_invalidates_the_trial_without_asking_you(self):
        slow = {"0": 340, "1": 1000, "2": 1000}                # 3.4 fps over the 100 s recording
        answers = ["", "", "", "q"]                            # begin, ready, DONE note, quit at re-run
        manifest, out, _ = self.run_experiment(answers, frames_by_sensor=slow, opt_args=["--only", "A1"])
        rec = manifest["trials"][0]
        self.assertEqual(rec["status"], "invalid")
        self.assertTrue(any("sensor index 0 averaged 3.4 fps" in p for p in rec["sensor_problems"]))
        self.assertIn("sensor health failure", " ".join(rec["notes"]))
        self.assertIn("SENSOR HEALTH FAILURE", out)
        self.assertFalse(any("Was this trial clean" in p for p in self.prompts))   # not your call
        self.assertIn("A1 baseline: NOT COLLECTED", out)

    def test_a_healthy_9_fps_trial_stays_valid(self):
        healthy = {"0": 900, "1": 920, "2": 905}               # ~9 fps
        manifest, _, _ = self.run_experiment(["", "", "", "y", ""], frames_by_sensor=healthy,
                                             opt_args=["--only", "A1"])
        rec = manifest["trials"][0]
        self.assertEqual((rec["status"], rec["sensor_problems"]), ("valid", []))

    def test_a_dropout_inside_the_go_done_window_invalidates_a_walk(self):
        # fps is fine (10 fps overall) but sensor 1 is silent 3 s during GO-DONE
        manifest, out, _ = self.run_experiment(["", "", "", "q"], opt_args=["--only", "A1"],
                                               loader=make_loader(dead=1, gap=3.0))
        rec = manifest["trials"][0]
        self.assertEqual(rec["status"], "invalid")
        self.assertEqual(len(rec["sensor_problems"]), 1)
        self.assertIn("sensor index 1 delivered no frames for", rec["sensor_problems"][0])
        self.assertIn("inside the active window", rec["sensor_problems"][0])

    def test_a_short_gap_inside_the_window_is_tolerated(self):
        manifest, _, _ = self.run_experiment(["", "", "", "y", ""], opt_args=["--only", "A1"],
                                             loader=make_loader(dead=1, gap=1.0))
        self.assertEqual(manifest["trials"][0]["status"], "valid")

    def test_a_dropout_during_the_clean_interval_invalidates_the_empty_trial(self):
        manifest, _, _ = self.run_experiment(["", "", "", "q"], opt_args=["--only", "E"],
                                             loader=make_loader(dead=2, gap=10.0))
        rec = manifest["trials"][0]
        self.assertEqual((rec["id"], rec["status"]), ("E", "invalid"))
        self.assertIn("sensor index 2", rec["sensor_problems"][0])


class HealthFunctionsTest(unittest.TestCase):
    META = {"sensor_layout": [{}, {}, {}]}

    def test_fps_limit_is_5(self):
        ok = dict(self.META, frames_by_sensor={"0": 500, "1": 900, "2": 900})
        bad = dict(self.META, frames_by_sensor={"0": 490, "1": 900, "2": 900})
        missing = dict(self.META, frames_by_sensor={"0": 900, "1": 900})
        self.assertEqual(R.sensor_problems(ok, 100.0), [])                  # exactly 5.0 fps passes
        self.assertEqual(len(R.sensor_problems(bad, 100.0)), 1)             # 4.9 fps fails
        self.assertIn("sensor index 2", R.sensor_problems(missing, 100.0)[0])   # never delivered
        self.assertTrue(R.sensor_problems(None, 100.0))

    def test_dropout_detection(self):
        grid = lambda a, b, step=0.1: [round(a + i * step, 3) for i in range(int((b - a) / step))]
        window = (100.0, 124.0)
        healthy = [(i, t) for i in range(3) for t in grid(100.05, 124)]
        self.assertEqual(R.dropout_problems(healthy, 3, *window), [])
        cut = [(i, t) for i, t in healthy if not (i == 2 and 110 <= t < 113)]        # 3 s silent
        self.assertEqual(len(R.dropout_problems(cut, 3, *window)), 1)
        brief = [(i, t) for i, t in healthy if not (i == 2 and 110 <= t < 111.5)]    # 1.5 s: tolerated
        self.assertEqual(R.dropout_problems(brief, 3, *window), [])
        late = [(i, t) for i, t in healthy if not (i == 0 and t < 103)]              # starts 3 s late
        self.assertEqual(len(R.dropout_problems(late, 3, *window)), 1)
        gone = [(i, t) for i, t in healthy if i != 1]                                 # never in window
        self.assertIn("sensor index 1", R.dropout_problems(gone, 3, *window)[0])


if __name__ == "__main__":
    unittest.main()
