"""Tests for run_holdout_collection.py: no hardware, temp folders only.

The flow tests drive the real Holdout class with a fake viewer (the one from the A/B runner
tests) and a fake clock, so the order of banners, sleeps and marks can be checked exactly.
"""
import contextlib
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
import run_holdout_collection as H
import run_tracking_ab_test as R
from test_dashboard import fake_live_source, mock_args
from test_run_tracking_ab_test import FakeViewer, make_loader

PREFIX = "python3 radar_dash_viewer.py --live sensors.mac.json --freerun --no-classify --record --room lab " \
         "--xy-cluster --eps 0.6 --max-misses 50"
DETAILS = ["--fan-location", "floor (1.5, 1.0) m", "--fan-setting", "medium",
           "--chair-a", "(0, 0) m", "--chair-b", "(1.0, -1.0) m"]
FAST = ["--learn-s", "1", "--enter-s", "1", "--sit-enter-s", "1", "--post-s", "1", "--buffer-s", "1",
        "--walk-s", "2", "--two-s", "2", "--stand-s", "2", "--sit-s", "2", "--empty-s", "2", "--chair-s", "2",
        "--fan-s", "2"] + DETAILS
ORDER = ["H01-R1", "H02-R1", "H03-R1", "H04-R1", "H05-R1", "H06-R1", "H07-R1",
         "H01-R2", "H02-R2", "H03-R2", "H04-R2", "H05-R2", "H06-R2", "H07-R2",
         "H08", "H09", "H10", "H11", "H12"]


FROZEN = H.frozen_block(Path(H.__file__).resolve().parent,
                        lambda _here, *a: "a" * 40 + "\n" if a[0] == "rev-parse" else "")


def opts(args=()):
    return H.build_parser().parse_args(list(args))


class EpochMap(dict):
    """Mark label -> epoch inside the fake recording (999..1099); unknown labels (trial:, cues) get 1005."""

    def get(self, key, default=None):
        return super().get(key, 1005.0)


class HoldoutFakeViewer(FakeViewer):
    EPOCH = EpochMap({"go": 1010.0, "done": 1035.0, "clean_start": 1010.0, "clean_end": 1090.0})

    def __init__(self, argv, log_path, root, **kw):
        super().__init__(argv, log_path, root, **kw)
        Path(log_path).write_text("Viewer running.\n")

    def wait_ready(self):
        super().wait_ready()
        arg = lambda flag: self.argv[self.argv.index(flag) + 1] if flag in self.argv else ""
        meta_path = Path(self.root) / self.session_name / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.update(scenario=arg("--scenario"), people=arg("--people"), notes=arg("--notes") + " | rig: sides 2.54 m")
        meta_path.write_text(json.dumps(meta))


class PlanTest(unittest.TestCase):
    def test_nineteen_trials_in_the_agreed_order(self):
        plan = H.build_plan(opts())
        self.assertEqual([t["id"] for t in plan], ORDER)
        self.assertEqual(len(plan), 19)
        self.assertEqual(len({t["id"] for t in plan}), 19)

    def test_repetitions_and_scenarios(self):
        plan = {t["id"]: t for t in H.build_plan(opts())}
        for base in ("H01", "H02", "H03", "H04", "H05", "H06", "H07"):
            self.assertEqual([plan[f"{base}-R{r}"]["rep"] for r in (1, 2)], [1, 2])
        for single in ("H08", "H09", "H10", "H11", "H12"):
            self.assertIn(single, plan)
            self.assertIsNone(plan[single]["rep"])
        self.assertEqual({k: plan[k]["scenario"] for k in ("H01-R1", "H06-R1", "H07-R1", "H08", "H09", "H10", "H11", "H12")},
                         {"H01-R1": "walk", "H06-R1": "walk", "H07-R1": "two_people", "H08": "stand", "H09": "empty",
                          "H10": "sit", "H11": "chair", "H12": "fan"})
        self.assertEqual(plan["H06-R1"]["people"], ["Participant2"])
        self.assertEqual(plan["H07-R1"]["people"], ["Raghav", "Participant2"])
        self.assertEqual([plan[k]["n_people"] for k in ("H01-R1", "H07-R1", "H09", "H12")], [1, 2, 0, 0])

    def test_estimated_total_matches_the_printed_plan(self):
        o = opts()
        total = sum(H.estimate_s(t, o) for t in H.build_plan(o))
        self.assertEqual(total, 4050.0)                              # 67.5 min
        self.assertIn("19 trials", H.plan_lines(H.build_plan(o), o)[0])

    def test_select(self):
        plan = H.build_plan(opts())
        self.assertEqual([t["id"] for t in H.select(plan, "H01")], ["H01-R1", "H01-R2"])
        self.assertEqual([t["id"] for t in H.select(plan, "H07-R2")], ["H07-R2"])
        self.assertEqual([t["id"] for t in H.select(plan, None, "H08")], ["H08", "H09", "H10", "H11", "H12"])
        self.assertEqual(H.select(plan)[0]["id"], "H01-R1")
        with self.assertRaises(SystemExit):
            H.select(plan, "H99")
        with self.assertRaises(SystemExit):
            H.select(plan, None, "H99")


class FrozenCommandTest(unittest.TestCase):
    def test_every_command_is_the_frozen_one_plus_labels(self):
        plan = H.build_plan(opts())
        H.check_commands(plan)
        for t in plan:
            argv = H.viewer_argv(t)
            self.assertEqual(argv[:13], ["radar_dash_viewer.py", "--live", "sensors.mac.json", "--freerun", "--no-classify",
                                         "--record", "--room", "lab", "--xy-cluster", "--eps", "0.6", "--max-misses", "50"])
            self.assertEqual(argv[13:15], ["--scenario", t["scenario"]])
            self.assertTrue(H.command_text(t).startswith(PREFIX), t["id"])
            self.assertNotIn("--sparse", argv)
            self.assertEqual(argv.count("--no-classify"), 1)

    def test_the_viewer_parses_every_command_with_the_candidate_settings(self):
        for t in H.build_plan(opts()):
            a = V.build_parser().parse_args(H.viewer_argv(t)[1:])
            self.assertTrue(a.xy_cluster and a.no_classify and a.record and a.freerun and not a.sparse, t["id"])
            self.assertEqual((a.eps, a.max_misses, a.room, a.live, a.scenario), (0.6, 50, "lab", "sensors.mac.json",
                                                                              t["scenario"]))
            self.assertIn(a.scenario, V.SCENARIOS)
            self.assertEqual(a.people, ",".join(t["people"]))
            self.assertIn(t["id"], a.notes)

    def test_options_cannot_change_the_frozen_flags(self):
        self.assertEqual(H.CANDIDATE, ["--xy-cluster", "--eps", "0.6", "--max-misses", "50"])
        for flag in ("--eps", "--max-misses", "--xy-cluster", "--sparse"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                opts([flag, "0.4"])

    def test_negative_trials_have_no_people(self):
        by_id = {t["id"]: t for t in H.build_plan(opts())}
        for k in ("H09", "H11", "H12"):
            self.assertNotIn("--people", H.viewer_argv(by_id[k]))


class GeometryTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(H.parse_geometry("1,2"), [((1.0, 2.0), (1.0, 2.0))])
        self.assertEqual(H.parse_geometry("-2.0,0:2,0.5;0,0:1,1"), [((-2.0, 0.0), (2.0, 0.5)), ((0.0, 0.0), (1.0, 1.0))])
        self.assertIsNone(H.parse_geometry("the tape marks by the door"))
        self.assertEqual(H.geometry_text(H.parse_geometry("1,2")), "at (1, 2) m")

    def test_clearance_from_the_tripods(self):
        self.assertAlmostEqual(H.seg_dist((0, 1), (-1, 0), (1, 0)), 1.0)
        self.assertAlmostEqual(H.seg_dist((3, 0), (-1, 0), (1, 0)), 2.0)         # beyond the end
        geo = H.resolve_geometry(opts())
        self.assertAlmostEqual(geo["H01"]["clearance_m"], 0.733, places=2)
        self.assertEqual(geo["H01"]["nearest"][0:1], "S")
        self.assertAlmostEqual(geo["H03"]["clearance_m"], 0.67, places=2)
        self.assertEqual(geo["H03"]["nearest"], "S1")
        self.assertTrue(all(g["clearance_m"] >= H.MIN_CLEARANCE_M for g in geo.values()))

    def test_two_lanes_are_one_metre_apart_and_opposite(self):
        a, b = (H.parse_geometry(H.GEOMETRY_DEFAULT[k]) for k in ("H07-A", "H07-B"))
        self.assertAlmostEqual(abs(a[0][0][0] - b[0][0][0]), 1.0)
        self.assertEqual((a[0][0][1] < a[0][1][1]), not (b[0][0][1] < b[0][1][1]))   # opposite directions
        by_id = {t["id"]: t for t in H.build_plan(opts())}
        self.assertEqual([(g["who"], g["key"]) for g in by_id["H07-R1"]["geometry"]],
                         [("Raghav", "H07-A"), ("Participant2", "H07-B")])

    def test_geometry_is_configurable_and_too_close_is_flagged(self):
        o = opts(["--geometry", "H01=-1.27,-0.6:1.27,-0.6", "--geometry", "H07-A=my own tape"])
        geo = H.resolve_geometry(o)
        self.assertLess(geo["H01"]["clearance_m"], H.MIN_CLEARANCE_M)
        self.assertIsNone(geo["H07-A"]["clearance_m"])                         # free text: not checkable
        text = "\n".join(H.geometry_lines(geo))
        self.assertIn("TOO CLOSE", text)
        self.assertIn("NOT checked", text)
        by_id = {t["id"]: t for t in H.build_plan(o)}
        self.assertEqual(by_id["H04-R1"]["geometry"][0]["spec"], "-1.27,-0.6:1.27,-0.6")   # H04-H06 follow H01
        self.assertIn("-1.27", H.trial_notes(by_id["H01-R1"]))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            H.resolve_geometry(opts(["--geometry", "H99=1,1"]))


class FrozenBlockTest(unittest.TestCase):
    def test_hashes_and_modification_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            (here / "tracking.py").write_text("x = 1\n")
            clean = lambda _here, *a: "a" * 40 + "\n" if a[0] == "rev-parse" else ""
            dirty = lambda _here, *a: "a" * 40 + "\n" if a[0] == "rev-parse" else " M src/implementation/tracking.py\n"
            block = H.frozen_block(here, clean)
            self.assertEqual(block["candidate_flags"], H.CANDIDATE)
            self.assertEqual(block["common_flags"], R.COMMON)
            self.assertEqual(len(block["sha256"]["tracking.py"]), 64)
            self.assertEqual(block["git_head"], "a" * 40)
            self.assertFalse(block["tracking_py_modified"])
            (here / "tracking.py").write_text("x = 2\n")
            block2 = H.frozen_block(here, dirty)
            self.assertTrue(block2["tracking_py_modified"])
            self.assertEqual(block2["git_modified_tracked_files"], ["src/implementation/tracking.py"])
            self.assertNotEqual(block["sha256"]["tracking.py"], block2["sha256"]["tracking.py"])
            other = lambda _here, *a: " M src/implementation/eval_detection.py\n" if a[0] == "status" else ""
            self.assertFalse(H.frozen_block(here, other)["tracking_py_modified"])
            self.assertIsNone(H.frozen_block(here, lambda *_: "")["git_head"])

    def test_interval_from_events(self):
        ev = [(1.0, "trial:H01-R1"), (5.0, "go"), (30.0, "done"), (40.0, "go")]
        self.assertEqual(H.interval_from_events(ev, "go", "done"),
                         {"start_label": "go", "end_label": "done", "start_epoch": 5.0, "end_epoch": 30.0,
                          "duration_s": 25.0, "marks_recorded": True})
        self.assertFalse(H.interval_from_events(ev[:2], "go", "done")["marks_recorded"])
        self.assertFalse(H.interval_from_events([(9.0, "clean_end"), (10.0, "clean_start")],
                                                "clean_start", "clean_end")["marks_recorded"])


class DashLabelsTest(unittest.TestCase):
    def test_trial_and_clean_marks_reach_events_csv_verbatim(self):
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
                session = ctl.last_path
                for label in ("trial:H01-R1", "fan_on_cue", "chair_move_cue", "clean_start", "clean_end"):
                    self.assertIn("Marked", dash.click("mark-event", label))
                dash.click("activity-btn")
                dash.click("activity-btn")
                ctl.stop()
                self.assertEqual([lb for _, lb in R.read_events(session)],
                                 ["trial:H01-R1", "fan_on_cue", "chair_move_cue", "clean_start", "clean_end", "go", "done"])
            finally:
                if server:
                    server.shutdown()
                eng.halt.set()


class FlowTest(unittest.TestCase):
    def run_holdout(self, answers, args=None, loader=None, fast=False, after=None, **viewer_kw):
        """args=None: the fast timings; otherwise the DEFAULT timings plus the given options
        (fast=True: the fast timings plus them). after(exp, tmp) runs before the temp folder goes."""
        args = FAST if args is None else (FAST if fast else DETAILS) + list(args)
        FakeViewer.sessions, FakeViewer.log = 0, []
        said, self.prompts, self.spoken = [], [], []

        def say(text):
            said.append(text)
            FakeViewer.log.append(("say", text))

        def sleep(seconds):
            FakeViewer.log.append(("sleep", seconds))

        answers = iter(answers)
        with tempfile.TemporaryDirectory() as tmp:
            exp = H.Holdout(opts(args), tmp, frozen=FROZEN,
                            viewer_factory=lambda a, p: HoldoutFakeViewer(a, p, tmp, **viewer_kw),
                            ask=lambda p: (self.prompts.append(p), next(answers))[1], say=say, sleep=sleep,
                            clock=iter(float(x) for x in range(1000, 200000)).__next__,
                            frames_loader=loader or make_loader(), speak=self.spoken.append)
            exp.run()
            manifest = json.loads(exp.manifest_path.read_text())
            self.labels = {t["id"] + f"#{t['attempt']}": [lb for _, lb in R.read_events(t["session_abs"])]
                           for t in manifest["trials"] if t.get("session_abs")}
            self.manifest_name = exp.manifest_path.name
            self.files = sorted(f.name for f in Path(tmp).iterdir())
            self.after_result = after(exp, Path(tmp)) if after else None
        return manifest, "\n".join(said)

    # tape verified, begin; then per trial: ready, validity (y = followed procedure / n = nothing moved), log note
    def full_answers(self):
        per = {"H09": "n", "H11": "n", "H12": "n"}
        out = ["y", "y", ""]
        for tid in ORDER:
            out += ["", per.get(tid, "y"), ""]
        return out

    def test_the_whole_collection_runs_in_order_with_separate_sessions(self):
        manifest, out = self.run_holdout(self.full_answers())
        trials = manifest["trials"]
        self.assertEqual([t["id"] for t in trials], ORDER)
        self.assertTrue(all(t["status"] == "valid" for t in trials))
        self.assertEqual(len({t["session_dir"] for t in trials}), 19)           # 19 separate raw sessions
        self.assertTrue(all(t["recording_closed"] for t in trials))
        starts = [v for k, v in FakeViewer.log if k == "start"]
        self.assertEqual(len(starts), 19)
        for s in starts:
            self.assertTrue(s.startswith(PREFIX.replace("python3 ", "")), s)
            self.assertNotIn("--sparse", s)
        self.assertIn("19 of 19 trials collected", out)
        # marks in events.csv
        self.assertEqual(self.labels["H01-R1#1"], ["trial:H01-R1", "go", "done"])
        self.assertEqual(self.labels["H07-R2#1"], ["trial:H07-R2", "go", "done"])
        self.assertEqual(self.labels["H08#1"], ["trial:H08", "go", "done"])
        self.assertEqual(self.labels["H10#1"], ["trial:H10", "go", "done"])
        self.assertEqual(self.labels["H09#1"], ["trial:H09", "clean_start", "clean_end"])
        self.assertEqual(self.labels["H11#1"], ["trial:H11", "chair_move_cue", "clean_start", "clean_end"])
        self.assertEqual(self.labels["H12#1"], ["trial:H12", "fan_on_cue", "clean_start", "clean_end"])

    def test_manifest_records_frozen_settings_intervals_and_details(self):
        manifest, _ = self.run_holdout(self.full_answers())
        self.assertEqual(manifest["frozen"]["candidate_flags"], H.CANDIDATE)
        self.assertEqual(manifest["frozen"]["git_head"], "a" * 40)
        self.assertEqual(manifest["audio_check"], {"spoken": H.AUDIO_TEXT, "heard": True})
        self.assertEqual(len(manifest["trial_plan"]), 19)
        self.assertIn("IDs/person", manifest["analysis_plan"])
        self.assertTrue(manifest["fixed_command_prefix"].endswith("--max-misses 50"))
        self.assertTrue(any("234454" in s for s in manifest["diagnostic_sessions_not_to_pool"]))
        by_id = {t["id"]: t for t in manifest["trials"]}
        for t in manifest["trials"]:
            self.assertEqual(t["tracking_flags"], H.CANDIDATE)
            self.assertIn(t["id"], t["notes_argument"])
            self.assertTrue(t["interval"]["marks_recorded"])
            self.assertEqual([m["label"] for m in t["marks"]][0], f"trial:{t['id']}")
        a = by_id["H01-R1"]
        self.assertEqual((a["interval"]["start_label"], a["interval"]["end_label"]), ("go", "done"))
        self.assertEqual((a["interval"]["start_epoch"], a["interval"]["end_epoch"], a["interval"]["duration_s"]),
                         (1010.0, 1035.0, 25.0))
        self.assertEqual((a["n_people"], a["expected_tracks"], a["scenario"], a["pace"]), (1, 1, "walk", "normal"))
        self.assertEqual(a["geometry"][0]["spec"], "-2.0,0.0:2.0,0.0")
        self.assertEqual(a["geometry"][0]["segments"], [[[-2.0, 0.0], [2.0, 0.0]]])
        self.assertEqual(by_id["H04-R1"]["pace"], "slow")
        self.assertEqual(by_id["H05-R1"]["pace"], "brisk")
        self.assertEqual(by_id["H06-R2"]["people"], ["Participant2"])
        two = by_id["H07-R1"]
        self.assertEqual((two["n_people"], two["scenario"]), (2, "two_people"))
        self.assertEqual([(g["who"], g["spec"]) for g in two["geometry"]],
                         [("Raghav", "-0.5,-1.4:-0.5,0.8"), ("Participant2", "0.5,0.8:0.5,-1.4")])
        for k in ("H09", "H11", "H12"):
            iv = by_id[k]["interval"]
            self.assertEqual((iv["start_label"], iv["end_label"]), ("clean_start", "clean_end"))
            self.assertTrue(by_id[k]["clean_marks_recorded"])
        self.assertEqual(by_id["H12"]["details"], {"fan_location": "floor (1.5, 1.0) m", "fan_setting": "medium"})
        self.assertEqual(by_id["H11"]["details"], {"chair_position_a": "(0, 0) m", "chair_position_b": "(1.0, -1.0) m"})
        self.assertIn("fan location: floor (1.5, 1.0) m", by_id["H12"]["notes_argument"])

    def test_the_manifest_exists_with_the_freeze_before_trial_one(self):
        manifest, _ = self.run_holdout(["y", "y", "q"])            # audio heard, checklist done, then quit at "begin"
        self.assertEqual(manifest["trials"], [])
        self.assertEqual(manifest["frozen"]["candidate_flags"], H.CANDIDATE)
        self.assertEqual(len(manifest["trial_plan"]), 19)

    def test_an_unfinished_checklist_stops_before_any_recording(self):
        manifest, out = self.run_holdout(["y", "n"])
        self.assertEqual(manifest["trials"], [])
        self.assertEqual(manifest["aborted"], "checklist not completed")
        self.assertFalse([1 for k, _ in FakeViewer.log if k == "start"])      # no viewer was started

    def test_active_trial_learns_outside_then_enter_go_timed_done_stop(self):
        self.run_holdout(["y", "y", "", "", "y", ""], args=["--only", "H01-R1"])
        trace = FakeViewer.log
        said = [(i, v) for i, (k, v) in enumerate(trace) if k == "say"]

        def at(text):
            return next(i for i, v in said if text in v)

        def slept(lo, hi):
            return sum(v for k, v in trace[lo:hi] if k == "sleep")
        outside, enter, go = at("STAY COMPLETELY OUTSIDE"), at("ENTER  --"), at("GO  --  walk the marked line")
        clicks = [(i, v) for i, (k, v) in enumerate(trace) if k == "click"]
        self.assertEqual([v for _, v in clicks], ["trial:H01-R1", "go", "done"])
        stop = at("STOP  --  stand still")
        end = next(i for i, (k, _) in enumerate(trace) if k == "stop")
        self.assertTrue(outside < enter < go < clicks[1][0] < clicks[2][0] < stop < end)
        self.assertEqual(slept(outside, enter), 35)                  # empty-room learning, outside
        self.assertEqual(slept(enter, go), 5)                        # walk to the start mark, still
        self.assertEqual(slept(clicks[1][0], clicks[2][0]), 25)      # timed active interval
        self.assertEqual(slept(stop, end), 10)                       # still after STOP
        self.assertFalse([p for p in self.prompts if "Walk your path" in p or "press Enter (" in p])   # nobody returns to the laptop

    def test_seated_trial_gets_the_longer_entry_time(self):
        self.run_holdout(["y", "y", "", "", "y", ""], args=["--only", "H10"])
        trace = FakeViewer.log
        enter = next(i for i, (k, v) in enumerate(trace) if k == "say" and "sit on the chair" in v)
        go = next(i for i, (k, v) in enumerate(trace) if k == "say" and "stay completely still until STOP" in v)
        self.assertEqual(sum(v for k, v in trace[enter:go] if k == "sleep"), 10)

    def test_two_people_are_told_when_to_enter_and_when_to_start(self):
        _, out = self.run_holdout(["y", "y", "", "", "y", ""], args=["--only", "H07-R1"])
        self.assertIn("BOTH PEOPLE: ENTER NOW", out)
        self.assertIn("Raghav: H07-A", out)
        self.assertIn("Participant2: H07-B", out)
        self.assertIn("GO  --  BOTH start walking your own lane now", out)
        self.assertIn("Opposite directions, about 1 m apart", out)
        self.assertIn("Both people, enter now, and stand still on your start marks.", self.spoken)
        self.assertIn("Go. Both start walking your own lane.", self.spoken)
        self.assertLess(out.index("BOTH PEOPLE: ENTER NOW"), out.index("BOTH start walking"))

    def test_fan_is_off_while_learning_then_cued_on_then_buffer_then_clean(self):
        manifest, out = self.run_holdout(["y", "y", "", "", "n", ""], args=["--only", "H12"])
        trace = FakeViewer.log
        said = [(i, v) for i, (k, v) in enumerate(trace) if k == "say"]

        def at(text):
            return next(i for i, v in said if text in v)

        def slept(lo, hi):
            return sum(v for k, v in trace[lo:hi] if k == "sleep")
        learn, cue, clean = at("learning the empty room (the fan is OFF)"), at("TURN THE FAN ON NOW"), at("CLEAN INTERVAL STARTS NOW")
        back = at("YOU MAY RETURN NOW")
        clicks = [(i, v) for i, (k, v) in enumerate(trace) if k == "click"]
        self.assertEqual([v for _, v in clicks], ["trial:H12", "fan_on_cue", "clean_start", "clean_end"])
        self.assertTrue(learn < cue < clicks[1][0] < clean < clicks[2][0] < clicks[3][0] < back)
        self.assertEqual(slept(learn, cue), 35)                      # learned with the fan OFF
        self.assertEqual(slept(cue, clean), 45)                      # exit / contamination buffer
        self.assertEqual(slept(clicks[2][0], clicks[3][0]), 180)     # fan keeps running the whole clean interval
        self.assertIn("LEAVE THE RADAR AREA IMMEDIATELY", out)
        self.assertIn("Turn the fan on now, then leave the radar area immediately.", self.spoken)
        self.assertLess(out.index("TURN THE FAN ON NOW"), out.index("CLEAN INTERVAL STARTS NOW"))
        self.assertGreater(out.index("YOU MAY RETURN NOW"), out.index("CLEAN INTERVAL STARTS NOW"))
        rec = manifest["trials"][0]
        self.assertEqual(rec["details"]["fan_setting"], "medium")
        self.assertGreaterEqual(rec["disturbance_cue_offset_s"], 0)
        self.assertLess(rec["disturbance_cue_epoch"], rec["clean_start_epoch"])

    def test_chair_is_at_a_while_learning_then_moved_to_b_then_buffer_then_clean(self):
        manifest, out = self.run_holdout(["y", "y", "", "", "n", ""], args=["--only", "H11"])
        trace = FakeViewer.log
        said = [(i, v) for i, (k, v) in enumerate(trace) if k == "say"]

        def at(text):
            return next(i for i, v in said if text in v)
        learn, cue, clean = at("(the chair is at position A)"), at("MOVE THE CHAIR TO POSITION B NOW"), at("CLEAN INTERVAL STARTS")
        self.assertLess(learn, cue)
        self.assertLess(cue, clean)
        self.assertEqual(sum(v for k, v in trace[learn:cue] if k == "sleep"), 35)
        self.assertEqual(sum(v for k, v in trace[cue:clean] if k == "sleep"), 45)
        self.assertEqual(manifest["trials"][0]["details"]["chair_position_b"], "(1.0, -1.0) m")
        self.assertIn("Move the chair to position B now, then leave immediately.", self.spoken)

    def test_empty_trial_leaves_at_once_then_a_marked_clean_interval(self):
        manifest, out = self.run_holdout(["y", "y", "", "", "n", ""], args=["--only", "H09"])
        trace = FakeViewer.log
        said = [(i, v) for i, (k, v) in enumerate(trace) if k == "say"]
        leave = next(i for i, v in said if "LEAVE THE RADAR AREA IMMEDIATELY" in v)
        clean = next(i for i, v in said if "CLEAN INTERVAL STARTS NOW" in v)
        self.assertEqual(sum(v for k, v in trace[leave:clean] if k == "sleep"), 45)
        stop = next(i for i, (k, _) in enumerate(trace) if k == "stop")
        self.assertEqual(sum(v for k, v in trace[clean:stop] if k == "sleep"), 300)
        self.assertEqual(manifest["trials"][0]["interval"]["duration_s"], 80.0)    # the fake viewer's marks

    def test_negative_questions_and_procedure_question_say_not_to_judge_detection(self):
        self.run_holdout(["y", "y", "", "", "y", ""], args=["--only", "H01-R1"])
        self.assertTrue([p for p in self.prompts if "not about how the live tracking looked" in p])

    def test_missing_go_done_is_invalid_and_timed_trials_never_ask_for_a_manual_click(self):
        manifest, _ = self.run_holdout(["y", "y", "", "", "q"], args=["--only", "H01-R1"], fail_go=True)
        rec = manifest["trials"][0]
        self.assertEqual((rec["status"], rec["go_done_recorded"]), ("invalid", False))
        self.assertIn("GO/DONE marks missing: trial invalid", rec["notes"])
        self.assertFalse([p for p in self.prompts if "Start activity" in p or "End activity" in p])
        self.assertEqual(manifest["trials"][1]["status"], "not_started")     # H01-R1 is rerun, not skipped

    def test_operator_reported_procedure_failure_is_kept_and_rerun(self):
        manifest, _ = self.run_holdout(["y", "y", "", "", "n", "wrong lane", "", "y", ""], args=["--only", "H01-R1"])
        t = manifest["trials"]
        self.assertEqual([(x["attempt"], x["status"]) for x in t], [(1, "invalid"), (2, "valid")])
        self.assertIn("operator: wrong lane", t[0]["notes"])
        self.assertNotEqual(t[0]["session_dir"], t[1]["session_dir"])

    def test_a_contaminated_clean_interval_is_invalid(self):
        manifest, _ = self.run_holdout(["y", "y", "", "", "y", "someone walked in", "", "n", ""], args=["--only", "H09"])
        t = manifest["trials"]
        self.assertEqual([x["status"] for x in t], ["invalid", "valid"])

    def test_an_unhealthy_sensor_invalidates_without_asking(self):
        manifest, _ = self.run_holdout(["y", "y", "", "", "q"], args=["--only", "H01-R1"],
                                       frames_by_sensor={"0": 100, "1": 1000, "2": 1000})
        self.assertEqual(manifest["trials"][0]["status"], "invalid")
        self.assertTrue(manifest["trials"][0]["sensor_problems"])

    def test_a_sensor_dropout_inside_the_active_interval_invalidates(self):
        manifest, _ = self.run_holdout(["y", "y", "", "", "q"], args=["--only", "H01-R1"], loader=make_loader(dead=0, gap=10.0))
        self.assertEqual(manifest["trials"][0]["status"], "invalid")

    # ---- shakedown ---------------------------------------------------------
    def test_shakedown_is_one_pilot_trial_outside_the_holdout(self):
        manifest, out = self.run_holdout(["y", "y", "", "", "y", ""], args=["--shakedown"])
        self.assertEqual([t["id"] for t in manifest["trials"]], ["SHAKEDOWN"])
        rec = manifest["trials"][0]
        self.assertEqual(rec["status"], "valid")
        self.assertTrue(rec["excluded_from_holdout"] and manifest["excluded_from_holdout"])
        self.assertEqual(manifest["analysis_plan"], [])
        self.assertEqual([x["id"] for x in manifest["trial_plan"]], ["SHAKEDOWN"])
        self.assertEqual(rec["scenario"], "shakedown")
        self.assertTrue(rec["session_name"].endswith("_shakedown"))
        self.assertEqual(self.labels["SHAKEDOWN#1"], ["trial:SHAKEDOWN", "go", "done"])
        self.assertIn("NOT HOLDOUT DATA", rec["notes_argument"])
        self.assertNotIn("H01-R1", json.dumps(manifest["trials"]))
        self.assertTrue(self.manifest_name.startswith("shakedown_"))
        self.assertFalse([f for f in self.files if f.startswith("holdout_")])     # never in a holdout manifest
        self.assertIn("SHAKEDOWN: not holdout data", out)
        self.assertIn("does NOT count as H01-R1", out)

    def test_shakedown_command_is_h01_with_only_a_different_label(self):
        plan = H.build_plan(opts())
        sd = H.shakedown_trial(plan)
        h01 = next(t for t in plan if t["id"] == "H01-R1")
        self.assertEqual(len(plan), 19)
        self.assertNotIn("SHAKEDOWN", [t["id"] for t in plan])
        self.assertNotIn("shakedown", {t["scenario"] for t in plan})
        a, b = H.viewer_argv(sd), H.viewer_argv(h01)
        self.assertEqual(a[:13], b[:13])                                     # the frozen flags
        self.assertEqual((a[a.index("--scenario") + 1], b[b.index("--scenario") + 1]), ("shakedown", "walk"))
        self.assertEqual(a[a.index("--people"):a.index("--notes")][2:], b[b.index("--people"):b.index("--notes")][2:])
        self.assertEqual(sd["geometry"][0]["spec"], h01["geometry"][0]["spec"])
        self.assertEqual((sd["duration_s"], sd["enter_s"], sd["speed"]), (h01["duration_s"], h01["enter_s"], h01["speed"]))
        H.check_commands([sd])
        self.assertNotIn("holdout H01", H.trial_notes(sd))

    def test_shakedown_cannot_be_combined_and_dry_run_prints_the_checklist(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            H.main(["--shakedown", "--only", "H01"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(H.main(["--shakedown", "--dry-run"]), 0)
        text = buf.getvalue()
        self.assertIn("1 trial,", text)
        self.assertIn("SHAKEDOWN", text)
        self.assertIn("PHYSICAL SETUP CHECKLIST", text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            H.main(["--dry-run"])
        self.assertIn("19 trials", buf.getvalue())
        self.assertIn("PHYSICAL SETUP CHECKLIST", buf.getvalue())

    # ---- checklist and audio ---------------------------------------------------
    def test_checklist_is_printed_before_the_run(self):
        _, out = self.run_holdout(["y", "n"])
        for phrase in ("PHYSICAL SETUP CHECKLIST", "Tripods and sensors untouched", "H01 line taped", "H02 diagonal taped",
                       "H03 line", "two parallel lanes", "H08 / H10 centre", "chair positions A and B", "H12 fan position",
                       "tripod legs, walls, furniture and cables", "volume up"):
            self.assertIn(phrase, out, phrase)
        self.assertEqual(len(H.CHECKLIST), 10)

    def test_audio_check_is_spoken_and_recorded(self):
        manifest, _ = self.run_holdout(["y", "y", "q"])
        self.assertEqual(self.spoken[0], H.AUDIO_TEXT)
        self.assertEqual(manifest["audio_check"], {"spoken": H.AUDIO_TEXT, "heard": True})

    def test_inaudible_cues_stop_the_run(self):
        manifest, _ = self.run_holdout(["n"])
        self.assertIn("not audible", manifest["aborted"])
        self.assertEqual(manifest["trials"], [])

    # ---- collection integrity inspector -----------------------------------------
    def integrity(self, tamper=None, answers=None, extra=(), **kw):
        def after(exp, tmp):
            m = json.loads(exp.manifest_path.read_text())
            if tamper:
                tamper(exp, tmp, m, Path(m["trials"][0]["session_abs"]))
            return H.integrity_report(exp.manifest_path, loader=make_loader(), viewer_parser=V.build_parser)
        self.run_holdout(answers or ["y", "y", "", "", "y", ""], args=["--only", "H01-R1", "--walk-s", "25", *extra],
                         fast=True, after=after, **kw)
        return self.after_result

    @staticmethod
    def failures(report):
        return [text for level, text in report if level == "FAIL"]

    def test_a_clean_trial_passes_every_integrity_check(self):
        report = self.integrity()
        self.assertEqual([x for x in report if x[0] != "OK"], [])
        text = "\n".join(x[1] for x in report)
        for phrase in ("trial mark trial:H01-R1 is the first event", "go and done present in events.csv",
                       "interval 25.0 s vs planned 25 s", "recording closed cleanly", "launch command = frozen flags",
                       "session directory recorded correctly", "sensor 0: 10.0 fps", "sensor 1: 10.0 fps",
                       "sensor 2: 10.0 fps", "no runner errors", "meta.json notes carry the trial label"):
            self.assertIn(phrase, text, phrase)

    def test_the_verify_command_prints_and_returns_zero_for_a_clean_trial(self):
        buf = io.StringIO()

        def after(exp, tmp):
            with contextlib.redirect_stdout(buf):
                return H.print_integrity(H.integrity_report(exp.manifest_path, loader=make_loader(),
                                                            viewer_parser=V.build_parser))
        self.run_holdout(["y", "y", "", "", "y", ""], args=["--only", "H01-R1", "--walk-s", "25"], fast=True, after=after)
        self.assertEqual(self.after_result, 0)
        self.assertIn("0 FAIL", buf.getvalue())
        self.assertIn("nothing about tracking or detections was looked at", buf.getvalue())

    def test_missing_done_is_caught(self):
        def tamper(exp, tmp, m, sess):
            rows = [r for r in (sess / "events.csv").read_text().splitlines() if not r.endswith(",done")]
            (sess / "events.csv").write_text("\n".join(rows) + "\n")
        fails = "\n".join(self.failures(self.integrity(tamper)))
        self.assertIn("go/done missing in events.csv", fails)

    def test_an_unclosed_session_is_caught(self):
        def tamper(exp, tmp, m, sess):
            meta = json.loads((sess / "meta.json").read_text())
            del meta["end_epoch"]
            (sess / "meta.json").write_text(json.dumps(meta))
        self.assertTrue([f for f in self.failures(self.integrity(tamper)) if "not closed cleanly" in f])

    def test_changed_frozen_flags_are_caught(self):
        def tamper(exp, tmp, m, sess):
            argv = m["trials"][0]["executed_argv"]
            argv[argv.index("--eps") + 1] = "0.4"
            exp.manifest_path.write_text(json.dumps(m))
        self.assertTrue([f for f in self.failures(self.integrity(tamper)) if "frozen flags" in f])

    def test_a_missing_trial_mark_is_caught(self):
        def tamper(exp, tmp, m, sess):
            rows = [r for r in (sess / "events.csv").read_text().splitlines() if "trial:" not in r]
            (sess / "events.csv").write_text("\n".join(rows) + "\n")
        self.assertTrue([f for f in self.failures(self.integrity(tamper)) if "first event" in f])

    def test_a_wrong_interval_length_is_caught(self):
        def tamper(exp, tmp, m, sess):
            rows = (sess / "events.csv").read_text().splitlines()
            rows = [("1020.0,go" if r.endswith(",go") else r) for r in rows]        # 15 s instead of 25 s
            (sess / "events.csv").write_text("\n".join(rows) + "\n")
        self.assertTrue([f for f in self.failures(self.integrity(tamper)) if "differs from planned 25 s" in f])

    def test_a_traceback_in_the_viewer_log_is_caught(self):
        def tamper(exp, tmp, m, sess):
            log = next(Path(tmp).glob("*.viewer.log"))
            log.write_text("Traceback (most recent call last):\n")
        self.assertTrue([f for f in self.failures(self.integrity(tamper)) if "traceback" in f])

    def test_an_unhealthy_sensor_is_caught_in_the_report_too(self):
        report = self.integrity(answers=["y", "y", "", "", "q"], frames_by_sensor={"0": 100, "1": 1000, "2": 1000})
        self.assertTrue([f for f in self.failures(report) if "sensor 0:" in f])

    def test_early_go_means_the_room_was_not_learned_first(self):
        def tamper(exp, tmp, m, sess):
            m["settings"]["learn_s"] = 35.0                    # claims 35 s of learning; GO is 11 s after the start
            exp.manifest_path.write_text(json.dumps(m))
        self.assertTrue([f for f in self.failures(self.integrity(tamper)) if "needs" in f])

    def test_spoken_cues_can_be_turned_off(self):
        exp = H.Holdout(opts(["--no-speak"]), tempfile.mkdtemp())
        self.assertIsNone(exp.speak)
        exp.cue("hello")                                           # must not raise
        exp.audio_check()                                          # nothing to ask when nothing is spoken
        self.assertEqual(exp.manifest["audio_check"], {"skipped": "--no-speak"})


if __name__ == "__main__":
    unittest.main()
