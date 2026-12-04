"""Headless tests for the dashboard's recording controls (no hardware, temp folders only).

Callbacks are called through the Dash app's Flask test client, exactly as the browser calls
them; LiveSource's real recorder handoff runs with fake serial links.
"""
import colorsys
import contextlib
import copy
import io
import json
import re
import signal
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from dash import html

import radar_dash_viewer as V
from load_session import load_session


class FakeLink:
    """Stands in for RadarLink: drain() returns one raw frame per call."""

    def __init__(self, i):
        self.i, self.n = i, 0
        self.rng = np.random.default_rng(i)

    def drain(self):
        self.n += 1
        pts = np.column_stack([self.rng.normal(0, 0.5, (5, 2)) + [0, 1.5],
                               self.rng.normal(0, 0.3, 5), self.rng.normal(0, 0.5, 5)]).astype(np.float32)
        return [{"t": time.time(), "frame": self.n, "pts": pts,
                 "snr": np.full(5, 20.0, np.float32), "noise": np.full(5, 40.0, np.float32)}]


def fake_live_source():
    """A real LiveSource object (its next_frame and set_recorder), with fake links."""
    src = V.LiveSource.__new__(V.LiveSource)
    src.sensors = [dict(s, cli=f"cli{i}", data=f"data{i}", cfg="mapping_v2.cfg")
                   for i, s in enumerate(V.default_sensors())]
    src.links = [FakeLink(i) for i in range(len(src.sensors))]
    src.sched = types.SimpleNamespace(active=None)
    src.continuous = True
    src.label = "LIVE test"
    src._rec_lock = threading.Lock()
    src.recorder = None
    src.recorded_frames = 0
    return src


def mock_args(argv=()):
    return V.build_parser().parse_args(list(argv))


class Client:
    """Posts callback requests the way the browser does."""

    def __init__(self, app):
        self.c = app.server.test_client()
        self.deps = json.loads(self.c.get("/_dash-dependencies").data)

    def call(self, output_part, inputs, state=()):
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
        r = self.c.post("/_dash-update-component", json=body)
        if r.status_code == 204:
            return None
        assert r.status_code == 200, (r.status_code, r.data[:500])
        return json.loads(r.data)["response"]

    def action(self, trigger, n=1, **fields):
        state = {"rec-scenario.value": fields.get("scenario"), "rec-people.value": fields.get("people"),
                 "rec-room.value": fields.get("room"), "rec-notes.value": fields.get("notes"),
                 "event-text.value": fields.get("text"), "rec-ack.data": 0}
        r = self.call("rec-msg.children", {f"{trigger}.n_clicks": n}, state)
        return r["rec-msg"]["children"]

    def status(self):
        return self.call("rec-badge.children", {"slow-tick.n_intervals": 1, "rec-ack.data": 1})


class StubRecorder:
    def __init__(self):
        self.marks, self.closed = [], False
        self.path = Path("stub_session")
        self.start_epoch = time.time()

    def mark(self, label):
        self.marks.append(label)

    def close(self):
        self.closed = True


class ActivityStateMachineTest(unittest.TestCase):
    def controller(self):
        src = types.SimpleNamespace(live=True, sensors=[], set_recorder=lambda r: None)
        ctl = V.RecordingController(src, root="unused")
        ctl.recorder = StubRecorder()
        return ctl

    def test_go_done_toggle_with_debounce(self):
        ctl = self.controller()
        rec = ctl.recorder
        self.assertIn("go", ctl.toggle_activity(100.0))
        self.assertIn("Ignored", ctl.toggle_activity(100.4))      # double click: no done
        self.assertIn("done", ctl.toggle_activity(101.5))
        self.assertIn("Ignored", ctl.toggle_activity(101.7))      # DONE pressed twice: once only
        self.assertIn("go", ctl.toggle_activity(103.0))
        self.assertEqual(rec.marks, ["go", "done", "go"])

    def test_stop_during_activity_logs_done_and_event_box_refuses_go_done(self):
        ctl = self.controller()
        rec = ctl.recorder
        ctl.toggle_activity(10.0)
        self.assertIn("Use the activity button", ctl.mark("done"))
        self.assertIn("Use the activity button", ctl.mark(" Go "))
        self.assertIn("Marked", ctl.mark("chair moved"))
        ctl.stop()
        self.assertEqual(rec.marks, ["go", "chair moved", "done"])
        self.assertTrue(rec.closed)
        self.assertIsNone(ctl.recorder)
        self.assertIn("Start a recording first", ctl.toggle_activity(20.0))
        self.assertIn("Not recording", ctl.mark("x"))

    def test_two_step_stop(self):
        ctl = self.controller()
        self.assertIn("again", ctl.request_stop(50.0))
        self.assertTrue(ctl.status(51.0)["armed"])
        self.assertIn("again", ctl.request_stop(56.0))             # too late: re-armed, not stopped
        self.assertIsNotNone(ctl.recorder)
        self.assertIn("Stopped", ctl.request_stop(57.0))
        self.assertIsNone(ctl.recorder)


class RecordingCallbacksTest(unittest.TestCase):
    def test_start_stop_recording_from_the_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = fake_live_source()
            eng = V.Engine(src, 1.0, 0.4, 0.1, classify=False)
            eng.start()
            try:
                ctl = V.RecordingController(src, root=tmp)
                app = V.create_app(src, eng, ctl, mock_args(["--sparse"]))
                cl = Client(app)

                st = cl.status()
                self.assertTrue(st["rec-stop"]["disabled"])
                self.assertFalse(st["rec-start"]["disabled"])
                self.assertTrue(st["activity-btn"]["disabled"])
                self.assertIn("Choose a scenario", cl.action("rec-start"))
                self.assertEqual(list(Path(tmp).iterdir()), [])

                msg = cl.action("rec-start", scenario="walk", people="raghav", room="lab", notes="ui test")
                self.assertIn("Recording to", msg)
                sessions = list(Path(tmp).iterdir())
                self.assertEqual(len(sessions), 1)
                meta = json.loads((sessions[0] / "meta.json").read_text())
                self.assertEqual((meta["scenario"], meta["people"], meta["room"]), ("walk", "raghav", "lab"))
                self.assertTrue(meta["notes"].startswith("ui test | rig: sides S1-S2 2.540 m"), meta["notes"])
                self.assertIn("sensor heights S1 1.37 m", meta["notes"])
                self.assertEqual(len(meta["sensor_layout"]), 3)

                st = cl.status()
                self.assertTrue(st["rec-start"]["disabled"])
                self.assertTrue(st["rec-scenario"]["disabled"])
                self.assertFalse(st["activity-btn"]["disabled"])
                self.assertIn("REC", st["rec-badge"]["children"])

                self.assertIn("go", cl.action("activity-btn", n=1))
                self.assertIn("Ignored", cl.action("activity-btn", n=2))
                st = cl.status()
                self.assertTrue(st["activity-btn"]["children"].startswith("End activity"))
                time.sleep(1.1)
                self.assertIn("done", cl.action("activity-btn", n=3))
                self.assertIn("Ignored", cl.action("activity-btn", n=4))   # DONE twice -> once
                self.assertIn("Use the activity button", cl.action("mark-event", text="done"))
                self.assertIn("Marked", cl.action("mark-event", text="chair moved"))

                time.sleep(0.5)                       # let frames flow to the recorder
                st = cl.status()
                frames_shown = int(st["rec-info"]["children"].split("|")[1].split()[0])
                self.assertGreater(frames_shown, 0)
                labels = [m["props"]["children"].split(" ", 1)[1] for m in st["last-marks"]["children"]]
                self.assertEqual(labels, ["go", "done", "chair moved"])
                classes = [m["props"]["className"] for m in st["last-marks"]["children"]]
                self.assertEqual(classes, ["mark mark-go", "mark mark-done", "mark mark-other"])

                self.assertIn("again", cl.action("rec-stop", n=1))
                self.assertEqual(cl.status()["rec-stop"]["children"], "Confirm stop")
                self.assertIsNotNone(ctl.recorder)
                self.assertIn("Stopped", cl.action("rec-stop", n=2))
                self.assertIsNone(ctl.recorder)
                self.assertIsNone(src.recorder)
                n_after_stop = src.recorded_frames
                time.sleep(0.3)
                self.assertEqual(src.recorded_frames, n_after_stop)   # nothing reaches a closed recorder

                meta, frames, events = load_session(sessions[0])
                self.assertIn("end_time", meta)
                self.assertGreater(meta["frame_count"], 0)
                self.assertEqual(len(frames), meta["frame_count"])
                self.assertEqual([e[1] for e in events], ["go", "done", "chair moved"])
                self.assertEqual([e[1] for e in events if e[1] in ("go", "done")], ["go", "done"])
                st = cl.status()
                self.assertFalse(st["rec-start"]["disabled"])
                self.assertIn("last session", st["rec-info"]["children"])
            finally:
                eng.halt.set()
                eng.join(2)

    def test_mock_mode_cannot_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = V.MockSource()
            eng = V.Engine(src, 30.0, 0.4, 0.1, classify=False)
            ctl = V.RecordingController(src, root=tmp)
            self.assertFalse(ctl.can_record)
            app = V.create_app(src, eng, ctl, mock_args())
            cl = Client(app)
            layout = cl.c.get("/_dash-layout").data.decode()
            self.assertIn("Recording needs live sensors", layout)
            st = cl.status()
            for cid in ("rec-start", "rec-stop", "rec-scenario", "rec-people", "activity-btn", "mark-event"):
                self.assertTrue(st[cid]["disabled"], cid)
            self.assertIn("live sensors", cl.action("rec-start", scenario="walk"))
            self.assertEqual(list(Path(tmp).iterdir()), [])


def settings_call(cl, field, value, preset=None):
    """Change one Detection control through the real settings callback."""
    return cl.call("cfg-msg.children", {field: value}, {"cfg-preset.value": preset})


class SettingsTest(unittest.TestCase):
    def test_config_validation_and_labels(self):
        cfg = V.EngineConfig(mode="sparse", window_s=0.5, min_sensors=2)
        self.assertEqual(cfg.update(window_s=5, eps="x", mode="bogus", min_sensors=9),
                         {"window_s": 2.0, "min_sensors": 3})
        self.assertEqual(cfg.update(window_s=2.0), {})              # unchanged -> nothing to log
        self.assertEqual(V.settings_label({"window_s": 0.5, "min_sensors": 2}),
                         "settings window_s=0.5 min_sensors=2")
        self.assertEqual(V.settings_label({"classify": False, "mode": "sparse"}),
                         "settings mode=sparse classifier=off")
        self.assertEqual(V.settings_label({"show_s": 1.0}), "")      # display only: not logged

    def test_settings_change_alters_detections_in_the_sparse_mock(self):
        """Through the callback, on a fake clock: min sensors 2 -> 3 at tick 300, then window
        0.5 -> 0 at tick 600. Each change holds from the very next tick."""
        clock = types.SimpleNamespace(t=8000.0)
        real_time = V.time
        V.time = types.SimpleNamespace(time=lambda: clock.t, strftime=real_time.strftime,
                                       localtime=real_time.localtime)
        try:
            mock = V.MockSource(n_people=2)
            mock.rng = np.random.default_rng(11)
            log = []                                 # (tick, gated sensor counts, n dets)

            class Replay:
                live, sensors, label = False, mock.sensors, "test"

                def background_points(self):
                    return mock.background_points()

                def next_frame(self):
                    k = len(log)
                    if eng.state.get("history") is not None:
                        log.append((k, [g[3] for g in eng.state["gated"]], len(eng.state["dets"])))
                    if k == 300:
                        settings_call(cl, "cfg-minsens.value", 3)
                    if k == 600:
                        settings_call(cl, "cfg-window.value", 0.0)
                    if k >= 900:
                        eng.halt.set()
                    clock.t += 0.1
                    return mock.sparse_frame(clock.t)

            args = mock_args(["--sparse"])
            eng = V.Engine(Replay(), 30.0, 0.4, 0.1, config=V.EngineConfig.from_args(
                V.build_parser().parse_args(["--sparse", "--no-classify"])))
            cl = Client(V.create_app(Replay(), eng, V.RecordingController(Replay()), args))
            eng.run()
        finally:
            V.time = real_time
        before = [g for k, gs, _ in log if 30 <= k <= 300 for g in gs]
        mid = [g for k, gs, _ in log if 301 < k <= 600 for g in gs]
        self.assertIn(2, before)                     # 2-sensor detections exist before
        self.assertTrue(mid and min(mid) >= 3)       # none from the first tick after the change
        dets_mid = np.mean([n for k, _, n in log if 301 < k <= 600])
        dets_after = np.mean([n for k, _, n in log if 601 < k])
        self.assertLess(dets_after, dets_mid / 5)    # no pooling: sparse points rarely cluster
        self.assertEqual(eng.config.snapshot()["window_s"], 0.0)

    def test_mode_switch_reset_and_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = V.MockSource()
            args = mock_args()
            eng = V.Engine(src, 30.0, 0.4, 0.1, config=V.EngineConfig.from_args(args))
            cl = Client(V.create_app(src, eng, V.RecordingController(src), args, presets_dir=tmp))
            r = settings_call(cl, "cfg-mode.value", "sparse")
            self.assertEqual((r["cfg-mode"]["value"], r["cfg-window"]["value"], r["cfg-minsens"]["value"]),
                             ("sparse", 0.5, 2))
            self.assertEqual(r["show-tracks"]["value"], [])
            self.assertEqual(eng.config.snapshot()["mode"], "sparse")
            settings_call(cl, "cfg-eps.value", 0.8)
            save = cl.call("cfg-preset-msg.children", {"cfg-save.n_clicks": 1}, {"cfg-preset-name.value": "wide_eps"})
            self.assertIn("Saved", save["cfg-preset-msg"]["children"])
            self.assertEqual(json.loads((Path(tmp) / "wide_eps.json").read_text())["eps"], 0.8)
            bad = cl.call("cfg-preset-msg.children", {"cfg-save.n_clicks": 2}, {"cfg-preset-name.value": "../x"})
            self.assertIn("letters, digits", bad["cfg-preset-msg"]["children"])
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["wide_eps.json"])

            r = settings_call(cl, "cfg-reset.n_clicks", 1)
            self.assertEqual(eng.config.snapshot(), eng.config.defaults)
            self.assertEqual((r["cfg-mode"]["value"], r["cfg-eps"]["value"], r["show-tracks"]["value"]),
                             ("classic", 0.4, ["on"]))
            r = settings_call(cl, "cfg-load.n_clicks", 1, preset="wide_eps")
            self.assertEqual((eng.config.snapshot()["mode"], eng.config.snapshot()["eps"]), ("sparse", 0.8))
            self.assertIn("loaded", r["cfg-msg"]["children"])
            (Path(tmp) / "broken.json").write_text("{not json")
            r = settings_call(cl, "cfg-load.n_clicks", 2, preset="broken")
            self.assertIn("Not loaded", r["cfg-msg"]["children"])
            self.assertEqual(eng.config.snapshot()["eps"], 0.8)       # unchanged by a bad preset

    def test_settings_changes_are_marked_while_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = fake_live_source()
            args = mock_args(["--sparse"])
            eng = V.Engine(src, 1.0, 0.4, 0.1, config=V.EngineConfig.from_args(args))
            ctl = V.RecordingController(src, root=tmp)
            cl = Client(V.create_app(src, eng, ctl, args, presets_dir=tmp))
            r = settings_call(cl, "cfg-window.value", 1.0)            # not recording: no mark
            self.assertNotIn("marked", r["cfg-msg"]["children"])
            cl.action("rec-start", scenario="walk", people="raghav", room="lab")
            r = settings_call(cl, "cfg-window.value", 0.5)
            self.assertIn("(marked)", r["cfg-msg"]["children"])
            settings_call(cl, "cfg-minsens.value", 3)
            settings_call(cl, "cfg-classify.value", [])                   # --sparse: already off, no mark
            settings_call(cl, "cfg-classify.value", ["on"])
            settings_call(cl, "show-s.value", 1.0)                    # display only: not marked
            settings_call(cl, "cfg-mode.value", "classic")
            path = ctl.recorder.path
            ctl.stop()
            _, _, events = load_session(path)
            self.assertEqual([e[1] for e in events],
                             ["settings window_s=0.5", "settings min_sensors=3", "settings classifier=on",
                              "settings mode=classic window_s=0 min_sensors=1"])

    def test_learning_progress(self):
        src = fake_live_source()
        args = mock_args()
        eng = V.Engine(src, 0.6, 0.4, 0.1, config=V.EngineConfig.from_args(args))
        cl = Client(V.create_app(src, eng, V.RecordingController(src), args))
        eng.start()
        try:
            time.sleep(0.2)
            r = cl.call("learn-bar.style", {"tick.n_intervals": 1})
            self.assertNotEqual(r["learn-bar"]["style"]["width"], "100%")
            self.assertIn("learning", r["learn-text"]["children"])
            time.sleep(1.0)
            r = cl.call("learn-bar.style", {"tick.n_intervals": 2})
            self.assertEqual(r["learn-bar"]["style"]["width"], "100%")
            self.assertIn("background learned", r["learn-text"]["children"])
        finally:
            eng.halt.set()
            eng.join(2)


class ProductBasicsTest(unittest.TestCase):
    def test_local_by_default_lan_warns(self):
        src = V.MockSource()
        args = mock_args()
        self.assertEqual(V.server_host(args), "127.0.0.1")
        self.assertIn("Local only", V.startup_banner(args, src))
        lan = mock_args(["--lan"])
        self.assertEqual(V.server_host(lan), "0.0.0.0")
        banner = V.startup_banner(lan, src)
        self.assertIn("WARNING", banner)
        self.assertIn("no authentication", banner)

    def test_alert_strip_for_a_silent_sensor(self):
        src = fake_live_source()
        args = mock_args()
        eng = V.Engine(src, 30.0, 0.4, 0.1, config=V.EngineConfig.from_args(args))
        cl = Client(V.create_app(src, eng, V.RecordingController(src), args))
        now = time.time()
        eng.health.t_start = now - 10
        eng.health.add([(0, now, 5), (1, now, 5), (2, now - 5.0, 5)])
        r = cl.call("alert-strip.children", {"slow-tick.n_intervals": 1})
        self.assertEqual(r["alert-strip"]["className"], "alert-strip")
        text = r["alert-strip"]["children"]
        self.assertIn("S3: silent for 5 s", text)
        self.assertIn(time.strftime("%H:%M:%S", time.localtime(now - 5.0)), text)
        self.assertNotIn("S1", text)
        eng.health.add([(2, time.time(), 5)])                   # S3 is back
        r = cl.call("alert-strip.children", {"slow-tick.n_intervals": 2})
        self.assertEqual(r["alert-strip"]["className"], "alert-strip hidden")

        msrc = V.MockSource()                                   # mock: never an alert
        meng = V.Engine(msrc, 30.0, 0.4, 0.1)
        mcl = Client(V.create_app(msrc, meng, V.RecordingController(msrc), args))
        r = mcl.call("alert-strip.children", {"slow-tick.n_intervals": 1})
        self.assertEqual(r["alert-strip"]["className"], "alert-strip hidden")

    def test_title_and_favicon(self):
        src = V.MockSource()
        app = V.create_app(src, V.Engine(src, 30.0, 0.4, 0.1), V.RecordingController(src), mock_args())
        c = app.server.test_client()
        html_page = c.get("/").data.decode()
        self.assertIn("<title>Radar Array</title>", html_page)
        self.assertIn("assets/favicon.ico", html_page)
        icon = c.get("/assets/favicon.ico")
        try:
            self.assertEqual(icon.status_code, 200)
            self.assertEqual(icon.data[:4], b"\x00\x00\x01\x00")   # ICO header
        finally:
            icon.close()

    def test_shutdown_closes_the_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = fake_live_source()
            src.close = lambda: setattr(src, "closed", True)
            eng = V.Engine(src, 0.5, 0.4, 0.1)
            ctl = V.RecordingController(src, root=tmp)
            ctl.start("walk", "raghav", "lab", "")
            eng.start()
            time.sleep(0.4)
            ctl.toggle_activity(time.time())                    # activity still open at shutdown
            V.shutdown(eng, ctl, src)
            self.assertFalse(eng.is_alive())
            self.assertIsNone(ctl.recorder)
            self.assertTrue(getattr(src, "closed", False))
            meta, frames, events = load_session(ctl.last_path)
            self.assertIn("end_time", meta)
            self.assertEqual(len(frames), meta["frame_count"])
            self.assertGreater(meta["frame_count"], 0)
            self.assertEqual([e[1] for e in events], ["go", "done"])


class TrackingOptionsTest(unittest.TestCase):
    """Opt-in --xy-cluster / --max-misses / --max-misses-still; defaults unchanged."""

    def test_parser_defaults_and_flags(self):
        a = mock_args()
        self.assertEqual((a.xy_cluster, a.max_misses, a.max_misses_still), (False, 25, None))
        a = mock_args(["--xy-cluster", "--max-misses", "50", "--max-misses-still", "300"])
        self.assertEqual((a.xy_cluster, a.max_misses, a.max_misses_still), (True, 50, 300))

    def test_sparse_turns_the_classifier_off(self):
        classify = lambda argv: V.EngineConfig.from_args(mock_args(argv)).snapshot()["classify"]
        self.assertTrue(classify([]))
        self.assertFalse(classify(["--no-classify"]))
        self.assertFalse(classify(["--sparse"]))
        self.assertFalse(classify(["--sparse", "--no-classify"]))
        src = V.MockSource()
        self.assertIn("--sparse: classifier off", V.startup_banner(mock_args(["--sparse"]), src))
        self.assertNotIn("classifier off", V.startup_banner(mock_args(), src))

    def test_engine_passes_options_to_every_tracker(self):
        src = V.MockSource()
        eng = V.Engine(src, 30.0, 0.4, 0.1)
        self.assertEqual((eng.xy_cluster, eng.tracker.max_misses, eng.tracker.max_misses_still),
                         (False, 25, None))
        eng = V.Engine(src, 30.0, 0.4, 0.1, xy_cluster=True, max_misses=50, max_misses_still=300)
        eng.src = types.SimpleNamespace(live=True)        # relearn only resets live sources
        eng.relearn()
        self.assertEqual((eng.tracker.max_misses, eng.tracker.max_misses_still), (50, 300))

    def run_engine(self, **options):
        """60 ticks on a fake clock of 6 moving points close in xy but 1 m apart in z; returns
        the number of tracks per tick."""
        clock = types.SimpleNamespace(t=9000.0)
        real_time = V.time
        V.time = types.SimpleNamespace(time=lambda: clock.t, strftime=real_time.strftime,
                                       localtime=real_time.localtime)
        rng, counts = np.random.default_rng(5), []
        try:
            mock = V.MockSource()

            class Replay:
                live, sensors, label = False, mock.sensors, "test"

                def background_points(self):
                    return np.empty((0, 3))

                def next_frame(self):
                    if eng.state.get("history") is not None:
                        counts.append(len(eng.state["tracks"]))
                    if len(counts) >= 60:
                        eng.halt.set()
                    clock.t += 0.1
                    xyz = np.column_stack([rng.normal(0.5, 0.05, (6, 2)), np.resize([0.4, 1.4], 6)])
                    return {"xyz": xyz, "vel": np.full(6, 0.5), "snr": np.full(6, 20.0),
                            "sid": np.arange(6) % 3, "frames": []}

            eng = V.Engine(Replay(), 30.0, 0.4, 0.1, classify=False, window_s=0.0, **options)
            eng.run()
        finally:
            V.time = real_time
        return counts

    def test_xy_cluster_reaches_the_pipeline(self):
        self.assertEqual(max(self.run_engine()), 0)                  # 3-D: two 3-point groups
        self.assertEqual(self.run_engine(xy_cluster=True)[10:], [1] * 50)


RECOMMENDED = dict(mode="classic", window_s=0.0, min_sensors=1, eps=0.6, vmove=0.1,
                   classify=False, xy_cluster=True, max_misses=50)
BASELINE = dict(mode="classic", window_s=0.0, min_sensors=1, eps=0.4, vmove=0.1,
                classify=True, xy_cluster=False, max_misses=25)


def subset(cfg, want):
    return {k: cfg[k] for k in want}


def preset_app(argv=(), source=None):
    """The web app as main() builds it: parse_cli, EngineConfig.from_args, Engine, create_app."""
    args = V.parse_cli(list(argv))
    src = source or V.MockSource()
    eng = V.Engine(src, 30.0, args.eps, args.vmove, config=V.EngineConfig.from_args(args),
                   max_misses_still=args.max_misses_still)
    return args, eng, V.create_app(src, eng, V.RecordingController(src), args, presets_dir="/nonexistent")


class TrackingPresetTest(unittest.TestCase):
    """Recommended / Original-Baseline / Custom tracking modes in the web app."""

    def shown(self, r):
        """(preset key, explanation, effective text, chip) the browser would show after a callback."""
        return (r["trk-preset"]["value"], r["trk-explain"]["children"], r["trk-effective"]["children"],
                r["preset-chip"]["children"])

    def assert_ui_matches_engine(self, r, eng):
        view = V.tracking_view(eng.config.snapshot(), eng.max_misses_still)
        self.assertEqual(self.shown(r), (view["key"], view["about"], view["effective"], view["label"]))
        c = eng.config.snapshot()
        self.assertEqual((r["cfg-eps"]["value"], r["cfg-maxmiss"]["value"], r["cfg-xy"]["value"],
                          r["cfg-classify"]["value"]),
                         (c["eps"], c["max_misses"], ["on"] if c["xy_cluster"] else [],
                          ["on"] if c["classify"] else []))
        self.assertEqual(r["preset-chip"]["className"], V.TRACKING_PRESETS[view["key"]]["chip"])

    # ---- defaults --------------------------------------------------------------
    def test_recommended_is_the_web_app_default(self):
        args, eng, app = preset_app()
        self.assertEqual(args.tracking_start, "recommended")
        self.assertEqual(subset(eng.config.snapshot(), RECOMMENDED), RECOMMENDED)
        self.assertEqual((args.xy_cluster, args.eps, args.max_misses, args.no_classify, args.sparse),
                         (True, 0.6, 50, True, False))
        self.assertEqual((eng.xy_cluster, eng.tracker.max_misses, eng.max_misses_still), (True, 50, None))
        self.assertEqual(V.DEFAULT_TRACKING_PRESET, "recommended")
        self.assertEqual(app.layout["trk-preset"].value, "recommended")
        self.assertEqual(app.layout["preset-chip"].children, "Recommended Tracking")
        eff = app.layout["trk-effective"].children
        for part in ("XY clustering", "eps 0.6 m", "max misses 50", "classifier off"):
            self.assertIn(part, eff)
        self.assertEqual(app.layout["trk-explain"].children, V.TRACKING_PRESETS["recommended"]["about"])
        self.assertEqual([o["label"] for o in app.layout["trk-preset"].options],
                         ["Recommended Tracking", "Original / Baseline Tracking", "Custom / Advanced"])
        self.assertEqual(app.layout["cfg-xy"].value, ["on"])
        self.assertEqual(app.layout["cfg-maxmiss"].value, 50)
        self.assertEqual(app.layout["cfg-classify"].value, [])
        self.assertEqual(Client(app).c.get("/").status_code, 200)

    def test_main_starts_the_web_app_with_recommended_tracking(self):
        seen = {}
        real_create = V.create_app

        def spy(source, engine, rec_ctl, args, **kw):
            seen["engine"] = engine
            seen["app"] = real_create(source, engine, rec_ctl, args, **kw)
            return seen["app"]

        saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        out = io.StringIO()
        try:
            with mock.patch.object(V, "create_app", spy), mock.patch.object(V.Dash, "run", lambda *a, **k: None), \
                    contextlib.redirect_stdout(out):
                V.main([])
        finally:
            for s, h in saved.items():
                signal.signal(s, h)
        self.assertEqual(subset(seen["engine"].config.snapshot(), RECOMMENDED), RECOMMENDED)
        self.assertEqual(seen["app"].layout["trk-preset"].value, "recommended")
        self.assertIn("Tracking: Recommended Tracking (default)", out.getvalue())

    def test_baseline_values_are_the_old_defaults(self):
        old = V.EngineConfig.from_args(V.build_parser().parse_args([])).snapshot()
        self.assertEqual(subset(old, BASELINE), BASELINE)
        self.assertEqual(V.TRACKING_PRESETS["baseline"]["values"], BASELINE)
        self.assertEqual(V.TRACKING_PRESETS["recommended"]["values"], RECOMMENDED)
        args, eng, app = preset_app(["--tracking-preset", "baseline"])
        self.assertEqual(args.tracking_start, "baseline")
        self.assertEqual(eng.config.snapshot(), V.EngineConfig.from_args(V.build_parser().parse_args([])).snapshot())
        self.assertEqual((eng.xy_cluster, eng.tracker.max_misses), (False, 25))
        self.assertEqual(app.layout["preset-chip"].children, "Original / Baseline Tracking")

    # ---- the command line stays explicit -------------------------------------------
    def test_explicit_cli_options_are_used_exactly_as_typed(self):
        cases = [["--no-classify"], ["--eps", "0.5"], ["--xy-cluster"], ["--max-misses", "30"],
                 ["--max-misses-still", "9"], ["--sparse"], ["--sparse", "--no-classify"], ["--window-s", "0.5"],
                 ["--vmove", "0.2"], ["--model", "m.json"], ["--ep", "0.5"],
                 ["--live", "s.json", "--freerun", "--no-classify", "--record", "--room", "lab"]]   # the A/B flags
        for argv in cases:
            legacy = V.build_parser().parse_args(argv)
            args = V.parse_cli(argv)
            self.assertEqual(args.tracking_start, "command-line", argv)
            self.assertEqual(vars(args).keys() - {"tracking_start"}, vars(legacy).keys(), argv)
            for k, v in vars(legacy).items():
                self.assertEqual(getattr(args, k), v, (argv, k))
            self.assertEqual(V.EngineConfig.from_args(args).snapshot(), V.EngineConfig.from_args(legacy).snapshot())

    def test_frozen_holdout_flags_are_recommended_and_unrelated_flags_do_not_count(self):
        frozen = ["--live", "sensors.mac.json", "--freerun", "--no-classify", "--record", "--room", "lab",
                  "--xy-cluster", "--eps", "0.6", "--max-misses", "50"]
        args = V.parse_cli(frozen)
        self.assertEqual(args.tracking_start, "command-line")
        cfg = V.EngineConfig.from_args(args).snapshot()
        self.assertEqual(V.active_tracking_preset(cfg, args.max_misses_still), "recommended")
        self.assertEqual(subset(cfg, RECOMMENDED), RECOMMENDED)
        self.assertEqual(V.explicit_tracking_options(["--live", "s.json", "--freerun", "--port", "9", "--record",
                                                      "--learn", "5", "--scenario", "walk"]), [])
        self.assertEqual(V.parse_cli(["--port", "9", "--record", "--room", "lab"]).tracking_start, "recommended")

    def test_tracking_preset_option_cannot_mix_with_explicit_options(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            V.parse_cli(["--tracking-preset", "recommended", "--eps", "0.5"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            V.parse_cli(["--tracking-preset", "custom"])

    def test_cli_defaults_of_the_parser_are_unchanged(self):
        a = V.build_parser().parse_args([])
        self.assertEqual((a.xy_cluster, a.eps, a.max_misses, a.max_misses_still, a.no_classify, a.sparse),
                         (False, 0.4, 25, None, False, False))
        self.assertTrue(V.EngineConfig.from_args(a).snapshot()["classify"])
        eng = V.Engine(V.MockSource(), 30.0, 0.4, 0.1)                 # direct construction: as before
        want = dict(BASELINE, window_s=0.5)                            # (Engine's own window default)
        self.assertEqual(subset(eng.config.snapshot(), want), want)

    def test_banner_names_the_tracking_mode(self):
        src = V.MockSource()
        self.assertIn("Tracking: Recommended Tracking (default)", V.startup_banner(V.parse_cli([]), src))
        self.assertIn("classifier off", V.startup_banner(V.parse_cli([]), src))
        self.assertIn("Tracking: Original / Baseline Tracking (--tracking-preset)",
                      V.startup_banner(V.parse_cli(["--tracking-preset", "baseline"]), src))
        b = V.startup_banner(V.parse_cli(["--no-classify"]), src)
        self.assertIn("Tracking: Custom / Advanced (command-line tracking options)", b)
        self.assertNotIn("Tracking:", V.startup_banner(mock_args(), src))      # plain parse: no preset line

    # ---- switching in the UI -----------------------------------------------------------
    def test_switching_presets_changes_every_setting_and_the_ui_matches_the_engine(self):
        args, eng, app = preset_app()
        cl = Client(app)
        r = cl.call("cfg-msg.children", {"trk-preset.value": "baseline"})
        self.assertEqual(subset(eng.config.snapshot(), BASELINE), BASELINE)
        self.assertEqual(self.shown(r)[0], "baseline")
        self.assertEqual(r["preset-chip"]["children"], "Original / Baseline Tracking")
        self.assertEqual(r["trk-explain"]["children"], V.TRACKING_PRESETS["baseline"]["about"])
        self.assertEqual((r["cfg-xy"]["value"], r["cfg-maxmiss"]["value"], r["cfg-eps"]["value"],
                          r["cfg-classify"]["value"]), ([], 25, 0.4, ["on"]))
        self.assertIn("Original / Baseline Tracking applied", r["cfg-msg"]["children"])
        self.assert_ui_matches_engine(r, eng)
        r = cl.call("cfg-msg.children", {"trk-preset.value": "recommended"})
        self.assertEqual(subset(eng.config.snapshot(), RECOMMENDED), RECOMMENDED)
        self.assertEqual((r["cfg-xy"]["value"], r["cfg-maxmiss"]["value"], r["cfg-eps"]["value"],
                          r["cfg-classify"]["value"]), (["on"], 50, 0.6, []))
        self.assert_ui_matches_engine(r, eng)
        r = cl.call("cfg-msg.children", {"trk-preset.value": "recommended"})      # already active: no change
        self.assertIn("Recommended Tracking applied", r["cfg-msg"]["children"])
        self.assert_ui_matches_engine(r, eng)

    def test_a_preset_overrides_every_other_setting(self):
        """From a messy state (sparse mode, pooled window, 2 sensors, other vmove) both presets give
        exactly their own values."""
        args, eng, app = preset_app()
        cl = Client(app)
        settings_call(cl, "cfg-mode.value", "sparse")
        settings_call(cl, "cfg-minsens.value", 3)
        settings_call(cl, "cfg-vmove.value", 0.4)
        settings_call(cl, "cfg-classify.value", ["on"])
        for key, want in (("recommended", RECOMMENDED), ("baseline", BASELINE)):
            settings_call(cl, "cfg-mode.value", "sparse")
            settings_call(cl, "cfg-vmove.value", 0.4)
            r = cl.call("cfg-msg.children", {"trk-preset.value": key})
            self.assertEqual(subset(eng.config.snapshot(), V.EngineConfig.PROCESSING), want)
            self.assertEqual(r["show-tracks"]["value"], ["on"])             # back in classic mode
            self.assert_ui_matches_engine(r, eng)

    def test_editing_a_setting_makes_the_mode_custom_and_back(self):
        args, eng, app = preset_app()
        cl = Client(app)
        r = settings_call(cl, "cfg-eps.value", 0.7)
        self.assertEqual(self.shown(r)[0], "custom")
        self.assertEqual(r["preset-chip"]["children"], "Custom / Advanced")
        self.assertEqual(r["trk-explain"]["children"], V.TRACKING_PRESETS["custom"]["about"])
        self.assertIn("eps 0.7 m", r["trk-effective"]["children"])
        self.assert_ui_matches_engine(r, eng)
        r = settings_call(cl, "cfg-maxmiss.value", 80)
        self.assertEqual((eng.config.snapshot()["max_misses"], self.shown(r)[0]), (80, "custom"))
        r = settings_call(cl, "cfg-xy.value", [])
        self.assertFalse(eng.config.snapshot()["xy_cluster"])
        settings_call(cl, "cfg-eps.value", 0.6)
        settings_call(cl, "cfg-maxmiss.value", 50)
        r = settings_call(cl, "cfg-xy.value", ["on"])
        self.assertEqual(self.shown(r)[0], "recommended")                  # equals the preset again
        self.assert_ui_matches_engine(r, eng)
        r = cl.call("cfg-msg.children", {"trk-preset.value": "custom"})   # picked by hand: nothing changes
        self.assertEqual(subset(eng.config.snapshot(), RECOMMENDED), RECOMMENDED)
        self.assertEqual((self.shown(r)[0], r["preset-chip"]["children"]), ("custom", "Custom / Advanced"))
        self.assertIn("eps 0.6 m", r["trk-effective"]["children"])
        r = settings_call(cl, "cfg-reset.n_clicks", 1)                     # defaults = how the app started
        self.assertEqual(self.shown(r)[0], "recommended")
        self.assert_ui_matches_engine(r, eng)

    def test_a_command_line_still_limit_always_shows_custom(self):
        args, eng, app = preset_app(["--xy-cluster", "--eps", "0.6", "--max-misses", "50", "--no-classify",
                                     "--max-misses-still", "300"])
        self.assertEqual(app.layout["preset-chip"].children, "Custom / Advanced")
        self.assertIn("--max-misses-still", app.layout["trk-effective"].children)
        r = Client(app).call("cfg-msg.children", {"trk-preset.value": "recommended"})
        self.assertEqual(self.shown(r)[0], "custom")          # the still limit is fixed for the run
        self.assert_ui_matches_engine(r, eng)

    def test_new_settings_are_validated_labelled_and_marked(self):
        cfg = V.EngineConfig()
        self.assertEqual(cfg.update(max_misses=9999, xy_cluster=1), {"max_misses": 500, "xy_cluster": True})
        self.assertEqual(cfg.update(max_misses="x"), {})
        self.assertEqual(V.settings_label({"xy_cluster": True, "max_misses": 50}),
                         "settings xy_cluster=on max_misses=50")
        with tempfile.TemporaryDirectory() as tmp:
            src = fake_live_source()
            args = V.parse_cli([])
            eng = V.Engine(src, 1.0, 0.6, 0.1, config=V.EngineConfig.from_args(args))
            ctl = V.RecordingController(src, root=tmp)
            cl = Client(V.create_app(src, eng, ctl, args, presets_dir=tmp))
            cl.action("rec-start", scenario="walk", people="raghav", room="lab")
            r = cl.call("cfg-msg.children", {"trk-preset.value": "baseline"})
            self.assertIn("(marked)", r["cfg-msg"]["children"])
            self.assertIn("xy_cluster=off", r["cfg-msg"]["children"])
            cl.action("rec-stop")
            cl.action("rec-stop")
            _, _, events = load_session(ctl.last_path)
            self.assertTrue(any(e[1].startswith("settings") and "max_misses=25" in e[1] for e in events))

    def test_engine_applies_a_live_preset_switch_from_the_very_next_tick(self):
        """Points that only cluster in xy: no tracks under Baseline, a track under Recommended."""
        clock = types.SimpleNamespace(t=9500.0)
        real_time = V.time
        V.time = types.SimpleNamespace(time=lambda: clock.t, strftime=real_time.strftime,
                                       localtime=real_time.localtime)
        rng, log = np.random.default_rng(5), []                 # (tick, tracks, tracker.max_misses)
        try:
            mock_src = V.MockSource()

            class Replay:
                live, sensors, label = False, mock_src.sensors, "test"

                def background_points(self):
                    return np.empty((0, 3))

                def next_frame(self):
                    k = len(log)
                    if eng.state.get("history") is not None:
                        log.append((k, len(eng.state["tracks"]), eng.tracker.max_misses))
                    if k == 20:
                        cl.call("cfg-msg.children", {"trk-preset.value": "recommended"})
                    if k == 40:
                        cl.call("cfg-msg.children", {"trk-preset.value": "baseline"})
                    if k >= 80:
                        eng.halt.set()
                    clock.t += 0.1
                    xyz = np.column_stack([rng.normal(0.5, 0.05, (6, 2)), np.resize([0.4, 1.4], 6)])
                    return {"xyz": xyz, "vel": np.full(6, 0.5), "snr": np.full(6, 20.0),
                            "sid": np.arange(6) % 3, "frames": []}

            args = V.parse_cli(["--tracking-preset", "baseline", "--learn", "30"])
            eng = V.Engine(Replay(), 30.0, args.eps, args.vmove, config=V.EngineConfig.from_args(args))
            cl = Client(V.create_app(Replay(), eng, V.RecordingController(Replay()), args, presets_dir="/nonexistent"))
            eng.run()
        finally:
            V.time = real_time
        by_tick = {k: (n, m) for k, n, m in log}
        self.assertEqual(max(n for k, (n, m) in by_tick.items() if k <= 20), 0)      # Baseline: nothing clusters
        self.assertTrue(all(m == 25 for k, (n, m) in by_tick.items() if k <= 20))
        self.assertEqual(by_tick[21][1], 50)                                         # next tick: 50 misses
        self.assertTrue(all(n == 1 for k, (n, m) in by_tick.items() if 30 <= k <= 40))
        self.assertTrue(all(m == 50 for k, (n, m) in by_tick.items() if 21 <= k <= 40))
        self.assertEqual(by_tick[41][1], 25)                                         # back to Baseline
        self.assertEqual(by_tick[len(log) - 1][0], 0)                                # its track timed out

    def test_a_legacy_preset_loads_the_same_whatever_mode_was_active(self):
        """Presets saved before xy_cluster / max_misses existed: the two missing fields get the
        documented legacy defaults (off, 25), never the previous mode's values."""
        legacy = dict(mode="classic", window_s=0.0, min_sensors=1, eps=0.8, vmove=0.3, classify=False, show_s=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "old_wide.json").write_text(json.dumps(legacy, indent=2) + "\n")
            results = {}
            for start in ("recommended", "baseline", "custom"):
                args = V.parse_cli(["--tracking-preset", start] if start != "custom" else ["--eps", "0.7", "--xy-cluster"])
                src = V.MockSource()
                eng = V.Engine(src, 30.0, args.eps, args.vmove, config=V.EngineConfig.from_args(args))
                cl = Client(V.create_app(src, eng, V.RecordingController(src), args, presets_dir=tmp))
                r = settings_call(cl, "cfg-load.n_clicks", 1, preset="old_wide")
                results[start] = eng.config.snapshot()
                c = results[start]
                self.assertEqual((c["xy_cluster"], c["max_misses"], c["eps"], c["vmove"], c["classify"]),
                                 (False, 25, 0.8, 0.3, False), start)
                self.assertEqual(self.shown(r)[0], "custom", start)
                self.assertEqual(r["preset-chip"]["children"], "Custom / Advanced")
                self.assertIn("older preset", r["cfg-msg"]["children"])
                self.assertIn("xy_cluster=off, max_misses=25 assumed", r["cfg-msg"]["children"])
                eff = r["trk-effective"]["children"]
                for part in ("XYZ clustering", "eps 0.8 m", "max misses 25", "classifier off"):
                    self.assertIn(part, eff, (start, eff))
                self.assertEqual((r["cfg-xy"]["value"], r["cfg-maxmiss"]["value"]), ([], 25))
                self.assert_ui_matches_engine(r, eng)
            self.assertEqual(results["recommended"], results["baseline"])
            self.assertEqual(results["recommended"], results["custom"])
        self.assertEqual(V.LEGACY_PRESET_DEFAULTS, {"xy_cluster": False, "max_misses": 25})

    def test_new_format_presets_keep_their_own_tracking_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, eng, app = preset_app(["--tracking-preset", "baseline"])
            app = V.create_app(V.MockSource(), eng, V.RecordingController(V.MockSource()), args, presets_dir=tmp)
            cl = Client(app)
            cl.call("cfg-msg.children", {"trk-preset.value": "recommended"})
            cl.call("cfg-preset-msg.children", {"cfg-save.n_clicks": 1}, {"cfg-preset-name.value": "rec_copy"})
            saved = json.loads((Path(tmp) / "rec_copy.json").read_text())
            self.assertEqual((saved["xy_cluster"], saved["max_misses"]), (True, 50))
            cl.call("cfg-msg.children", {"trk-preset.value": "baseline"})
            r = settings_call(cl, "cfg-load.n_clicks", 1, preset="rec_copy")
            self.assertEqual(subset(eng.config.snapshot(), RECOMMENDED), RECOMMENDED)
            self.assertNotIn("older preset", r["cfg-msg"]["children"])
            self.assertEqual(self.shown(r)[0], "recommended")                # equal to the preset by value
            self.assert_ui_matches_engine(r, eng)
            values, legacy = V.load_preset(tmp, "rec_copy")
            self.assertFalse(legacy)

    def test_the_wording_users_see(self):
        rec, base, cust = (V.TRACKING_PRESETS[k] for k in ("recommended", "baseline", "custom"))
        self.assertEqual((rec["label"], base["label"], cust["label"]),
                         ("Recommended Tracking", "Original / Baseline Tracking", "Custom / Advanced"))
        for phrase in ("Current recommended configuration from our rig-v2 testing", "XY clustering",
                       "larger clustering radius", "track persistence", "The classifier filter is off",
                       "duplicate tracks for one person"):
            self.assertIn(phrase, rec["about"])
        self.assertNotIn("Best-performing", rec["about"])
        for phrase in ("before the sparse-human tracking improvements", "comparison and debugging",
                       "often failed to create tracks from the sparse human point clouds"):
            self.assertIn(phrase, base["about"])
        self.assertNotIn("broken", base["about"].lower())
        for phrase in ("Manually adjust clustering and tracker parameters", "no longer using the validated recommended preset"):
            self.assertIn(phrase, cust["about"])


def ids_in(component):
    return [c.id for c in [component, *component._traverse()] if getattr(c, "id", None)]


def details_named(app, summary):
    for c in app.layout._traverse():
        if isinstance(c, html.Details) and c.children[0].children == summary:
            return c
    raise AssertionError(f"no <details> named {summary!r}")


def callback_ids(client):
    """Every component id any callback uses as Output, Input or State."""
    found = set()
    for dep in client.deps:
        out = dep["output"]
        found |= {o.split(".")[0] for o in out.strip(".").split("...")}
        found |= {i["id"] for i in dep["inputs"] + dep["state"]}
    return found


class LayoutRedesignTest(unittest.TestCase):
    """The light editorial layout: structure only; every id callbacks use must still exist once."""

    def apps(self):
        yield "mock classic", preset_app()[2]
        yield "mock sparse", preset_app(["--sparse"])[2]
        yield "live sensors", preset_app(source=fake_live_source())[2]
        yield "record flag", preset_app(["--record"])[2]

    def test_every_callback_id_exists_exactly_once_in_the_layout(self):
        for name, app in self.apps():
            ids = ids_in(app.layout)
            self.assertEqual(len(ids), len(set(ids)), f"{name}: duplicate ids")
            missing = callback_ids(Client(app)) - set(ids)
            self.assertEqual(missing, set(), f"{name}: callback ids missing from the layout")
            self.assertTrue({"theme", "theme-toggle", "app-root"} <= set(ids), name)

    def test_floor_plan_is_the_default_view(self):
        args, eng, app = preset_app()
        self.assertEqual(app.layout["view-mode"].value, "floor")
        self.assertEqual(app.layout["views"].className, "views single")
        self.assertEqual(app.layout["floor-wrap"].className, "card view-pane")
        self.assertEqual(app.layout["d3-wrap"].className, "card view-pane hidden")
        self.assertEqual([o["value"] for o in app.layout["view-mode"].options], ["floor", "3d", "both"])
        cl = Client(app)                                          # the callback agrees with the layout
        r = cl.call("floor-wrap.className", {"view-mode.value": "floor"})
        self.assertEqual((r["floor-wrap"]["className"], r["d3-wrap"]["className"], r["views"]["className"]),
                         ("card view-pane", "card view-pane hidden", "views single"))
        r = cl.call("floor-wrap.className", {"view-mode.value": "both"})
        self.assertEqual((r["d3-wrap"]["className"], r["views"]["className"]), ("card view-pane", "views both"))
        r = cl.call("floor-wrap.className", {"view-mode.value": "3d"})
        self.assertEqual((r["floor-wrap"]["className"], r["d3-wrap"]["className"]),
                         ("card view-pane hidden", "card view-pane"))

    def test_advanced_settings_are_collapsed_and_keep_every_control(self):
        args, eng, app = preset_app()
        adv = details_named(app, "Advanced settings")
        self.assertFalse(adv.open)
        inside = set(ids_in(adv))
        for cid in ("cfg-mode", "cfg-window", "cfg-minsens", "cfg-eps", "cfg-xy", "cfg-maxmiss", "cfg-vmove",
                    "cfg-classify", "show-s", "cfg-reset", "cfg-msg", "relearn", "cfg-preset", "cfg-load",
                    "cfg-preset-name", "cfg-save", "cfg-preset-msg"):
            self.assertIn(cid, inside, cid)
        for cid in ("learn-bar", "learn-text", "trk-preset", "trk-effective", "view-mode", "show-tracks"):
            self.assertNotIn(cid, inside, cid)                    # learning stays outside Advanced

    def test_learning_progress_lives_in_the_primary_status(self):
        args, eng, app = preset_app()
        status = set(ids_in(app.layout["presence-card"]))
        self.assertTrue({"presence-text", "presence-sub", "learn-bar", "learn-text", "presence-note"} <= status)

    def test_recording_is_collapsed_unless_launched_with_record(self):
        for argv, want in (([], False), (["--record"], True)):
            args, eng, app = preset_app(argv)
            rec = details_named(app, "Recording")
            self.assertEqual(rec.open, want, argv)
            inside = set(ids_in(rec))
            for cid in ("rec-info", "rec-scenario", "rec-people", "rec-room", "rec-notes", "rec-start", "rec-stop",
                        "rec-msg", "activity-btn", "event-text", "mark-event", "last-marks"):
                self.assertIn(cid, inside, cid)
            self.assertNotIn("rec-badge", inside)                 # the REC state lives in the header

    def test_header_carries_connection_and_rec_state(self):
        args, eng, app = preset_app()
        header = next(c for c in app.layout._traverse() if getattr(c, "className", None) == "header")
        hid = set(ids_in(header))
        self.assertTrue({"conn-state", "rec-badge", "clock"} <= hid)
        self.assertEqual(app.layout["rec-badge"].className, "rec-badge off")
        r = Client(app).call("rec-badge.children", {"slow-tick.n_intervals": 1, "rec-ack.data": 1})
        self.assertEqual(r["rec-badge"]["className"], "rec-badge off")

    def test_technical_details_hold_the_effective_line_and_tracking_stays_below_the_history(self):
        args, eng, app = preset_app()
        tech = details_named(app, "Technical details")
        self.assertFalse(tech.open)
        self.assertIn("trk-effective", ids_in(tech))
        page = next(c for c in app.layout._traverse() if getattr(c, "className", None) == "page")
        order = [next((i for i in ids_in(ch)), None) if not isinstance(ch, html.Details) else ch.id
                 for ch in page.children]
        classes = [getattr(ch, "className", "") for ch in page.children]
        self.assertEqual([c.split()[0] for c in classes], ["band", "main", "section", "section", "disclosure", "disclosure"])
        self.assertIn("timeline", ids_in(page.children[2]))
        self.assertIn("trk-preset", ids_in(page.children[3]))
        self.assertEqual(order[-2:], ["advanced-section", "recording-section"])

    def test_the_sensor_rail_holds_only_sensor_health(self):
        args, eng, app = preset_app(source=fake_live_source())
        rail = next(c for c in app.layout._traverse() if "rail" in str(getattr(c, "className", "")).split())
        ids = ids_in(rail)
        self.assertEqual(len(ids), 6 * 3)
        for i in range(3):
            for k in ("sdot", "sstate", "sfps", "sppf", "sage", "spark"):
                self.assertIn(f"{k}-{i}", ids)
        self.assertFalse([x for x in ids if x.startswith(("trk-", "cfg-", "rec-"))])

    def test_sensor_colours_are_the_light_theme_set_everywhere(self):
        self.assertEqual(V.SENSOR_COLORS, ["#B45F06", "#0072B2", "#A8467F"])
        args, eng, app = preset_app(source=fake_live_source())
        swatches = [c for c in app.layout._traverse() if str(getattr(c, "className", "")).startswith("swatch")]
        self.assertEqual([s.className for s in swatches], ["swatch s1", "swatch s2", "swatch s3"])   # --s1..3 in the CSS
        for i, color in enumerate(V.SENSOR_COLORS):
            self.assertEqual(app.layout[f"spark-{i}"].figure["data"][0]["line"]["color"], color)
        floor, _ = V.build_floor_figure(V.MockSource().sensors, 4.0)
        wedges = [t for t in floor.data if t.fill == "toself"]
        self.assertEqual([t.line.color.replace(" ", "") for t in wedges],
                         [V.rgba(c, 0.6).replace(" ", "") for c in V.SENSOR_COLORS])
        self.assertEqual(list(floor.data[-1].marker.color), V.SENSOR_COLORS)
        self.assertFalse(set(V.TRACK_COLORS) & set(V.SENSOR_COLORS))

    def test_plot_styling_is_light_and_the_trace_structure_is_unchanged(self):
        src = V.MockSource()
        floor, sf = V.build_floor_figure(src.sensors, 4.0, zone=True)
        d3, s3 = V.build_base_figure(src.sensors, 4.0, zone=True)
        self.assertEqual(list(sf), ["wedge0", "wedge1", "wedge2", "map", "static", "moving", "trail", "label",
                                    "gbox", "gbox_label", "zones", "zone_label", "sensors"])
        self.assertEqual(list(s3), ["map", "static", "moving", "clus", "box", "label", "trail", "grid", "fov",
                                    "sensors", "zone_disk", "zone_ring", "zone_label"])
        self.assertEqual((floor.layout.paper_bgcolor, floor.layout.plot_bgcolor), (V.COL["surface"],) * 2)
        self.assertEqual(d3.layout.scene.bgcolor, V.COL["surface"])
        self.assertIn("201, 195, 181", floor.layout.xaxis.gridcolor)       # COL["grid"]
        self.assertIn("201, 195, 181", d3.layout.scene.xaxis.gridcolor)
        self.assertEqual(V.COL["bg"], "#F3F0E8")
        for hex_color in (V.COL["muted"], V.COL["text"]):
            self.assertGreater(contrast(hex_color, "#FFFDF8"), 4.5)        # readable on the plot surface
        for color in V.SENSOR_COLORS:
            self.assertGreater(contrast(color, "#FFFDF8"), 4.4)
        self.assertGreater(contrast(V.COL["danger"], "#FFFDF8"), 4.5)

    def test_presence_wording_is_about_tracks_and_motion_not_people(self):
        def say(argv, state):
            args, eng, app = preset_app(argv)
            eng.state = dict(state)
            r = Client(app).call("presence-card.className", {"tick.n_intervals": 3})
            return r["presence-card"]["className"], r["presence-text"]["children"], r["presence-sub"]["children"]
        base = {"learning": False, "left": 0.0, "tracks": [], "zones": []}
        cls, text, sub = say([], dict(base, learning=True, left=12.0))
        self.assertEqual((cls, text), ("card presence learning", "LEARNING THE ROOM"))
        self.assertIn("12 s left", sub)
        cls, text, sub = say([], base)
        self.assertEqual((cls, text, sub), ("card presence no", "NO ACTIVE TRACKS", "no tracks right now"))
        cls, text, sub = say([], dict(base, tracks=[{}]))
        self.assertEqual((cls, text), ("card presence yes", "ACTIVE TRACK"))
        self.assertIn("1 active track", sub)
        self.assertEqual(sub, "1 active track \u00b7 human classification off")   # Recommended: classifier off
        cls, text, sub = say([], dict(base, tracks=[{}, {}]))
        self.assertEqual(sub, "2 active tracks \u00b7 human classification off")
        cls, text, sub = say(["--tracking-preset", "baseline"], dict(base, tracks=[{}, {}]))
        self.assertEqual((text, sub), ("ACTIVE TRACK", "2 active tracks"))   # classifier on: no disclaimer
        cls, text, sub = say(["--sparse"], dict(base, mode="sparse"))
        self.assertEqual((cls, text, sub), ("card presence no", "NO MOTION", "no motion zones"))
        cls, text, sub = say(["--sparse"], dict(base, mode="sparse", zones=[(0.5, 1.0, 3), (-1.0, 0.0, 2)]))
        self.assertEqual((cls, text), ("card presence yes", "MOTION DETECTED"))
        self.assertIn("2 motion zones", sub)
        for banned in ("PERSON", "PEOPLE", "HUMAN"):
            for s in ("ACTIVE TRACK", "NO ACTIVE TRACKS", "MOTION DETECTED", "NO MOTION", "LEARNING THE ROOM"):
                self.assertNotIn(banned, s)

    def test_stylesheet_keeps_the_class_names_callbacks_set(self):
        css = (Path(V.__file__).resolve().parent / "assets" / "style.css").read_text()
        for selector in (".presence.yes", ".presence.no", ".presence.learning", ".chip.ok", ".chip.danger", ".dot.ok",
                         ".dot.stale", ".dot.idle", ".cell.yes", ".cell.no", ".cell.learn", ".view-pane.hidden",
                         ".views.both", ".views.single", ".rec-badge.on", ".rec-badge.off", ".btn.go", ".btn.done",
                         ".btn.armed", ".mark-go", ".mark-done", ".mark-other", ".alert-strip", ".hidden"):
            self.assertIn(selector, css, selector)
        for banned in ("backdrop-filter", "gradient(", "text-shadow", "#0B0F1A", "#38BDF8"):
            self.assertNotIn(banned, css, banned)
        self.assertNotIn("@import", css)                                    # no external fonts
        self.assertNotIn("url(", css)


def apply_patch(fig, patch):
    """Apply a Dash Patch response (Assign operations only) to a plain figure dict."""
    assert patch["__dash_patch_update"] == "__dash_patch_update"
    out = copy.deepcopy(fig)
    for op in patch["operations"]:
        assert op["operation"] == "Assign", op
        *path, last = op["location"]
        node = out
        for k in path:
            node = node[k]
        node[last] = op["params"]["value"]
    return out


def css_blocks():
    """(whole stylesheet, light token block, dark token block)."""
    css = (Path(V.__file__).resolve().parent / "assets" / "style.css").read_text()
    light = css[css.index(":root {"):css.index("}", css.index(":root {"))]
    start = css.index(":root:has(.app.theme-dark)")
    dark = css[start:css.index("}", start)]
    return css, light, dark


def css_tokens(block):
    return dict(re.findall(r"(--[a-z0-9-]+):\s*([^;]+?);", block))


def hue(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360


class ThemeTest(unittest.TestCase):
    """Light (default) and dark themes: state, persistence, CSS tokens and the Plotly colours."""

    SENSORS = V.MockSource().sensors

    def figs(self, theme):
        return (V.build_base_figure(self.SENSORS, 4.0, zone=True, theme=theme)[0].to_plotly_json(),
                V.build_floor_figure(self.SENSORS, 4.0, zone=True, theme=theme)[0].to_plotly_json())

    def test_default_theme_is_light_and_stored_in_the_browser(self):
        args, eng, app = preset_app()
        store = app.layout["theme"]
        self.assertEqual((store.data, store.storage_type), ("light", "local"))   # local = survives refresh
        self.assertEqual(V.DEFAULT_THEME, "light")
        self.assertEqual((app.layout.id, app.layout.className), ("app-root", "app"))             # no theme class until the callback runs
        cl = Client(app)
        for stored in ("light", None, "sepia", 3):                            # anything unknown means light
            r = cl.call("app-root.className", {"theme.data": stored})
            self.assertEqual(r["app-root"]["className"], "app theme-light", stored)
            self.assertEqual((r["theme-toggle"]["children"], r["theme-toggle"]["title"]),
                             ("Dark", "Switch to dark theme"))

    def test_switching_to_dark_and_back(self):
        args, eng, app = preset_app()
        cl = Client(app)
        self.assertEqual(cl.call("theme.data", {"theme-toggle.n_clicks": 1}, {"theme.data": "light"})["theme"]["data"], "dark")
        r = cl.call("app-root.className", {"theme.data": "dark"})
        self.assertEqual(r["app-root"]["className"], "app theme-dark")
        self.assertEqual((r["theme-toggle"]["children"], r["theme-toggle"]["title"]),
                         ("Light", "Switch to light theme"))
        self.assertEqual(cl.call("theme.data", {"theme-toggle.n_clicks": 2}, {"theme.data": "dark"})["theme"]["data"], "light")
        self.assertEqual(cl.call("app-root.className", {"theme.data": "light"})["app-root"]["className"], "app theme-light")
        # a stale or invalid stored value toggles to dark, never crashes
        self.assertEqual(cl.call("theme.data", {"theme-toggle.n_clicks": 1}, {"theme.data": "x"})["theme"]["data"], "dark")

    def test_a_stored_dark_choice_is_restored_on_load(self):
        args, eng, app = preset_app()
        cl = Client(app)
        deps = {d["output"]: d for d in cl.deps}
        apply_dep = next(d for o, d in deps.items() if "app-root.className" in o)
        fig_dep = next(d for o, d in deps.items() if "floor-plot.figure@" in o)
        self.assertFalse(apply_dep.get("prevent_initial_call"))                # runs on load with the stored value
        self.assertEqual(fig_dep.get("prevent_initial_call"), False)           # initial_duplicate: also runs on load
        self.assertEqual([i["id"] for i in fig_dep["inputs"]], ["theme"])
        # the load-time call, with the stored value dark, turns the light figures dark
        r = cl.call("floor-plot.figure@", {"theme.data": "dark"})
        light3, lightf = self.figs("light")
        dark3, darkf = self.figs("dark")
        got = apply_patch(lightf, r["floor-plot"]["figure"])
        self.assertEqual(got["layout"]["paper_bgcolor"], V.DARK_COL["surface"])
        self.assertEqual(got["layout"]["font"]["color"], V.DARK_COL["text"])
        html_text = cl.c.get("/").data.decode()                               # no light flash while Dash starts
        self.assertIn('localStorage.getItem("theme")', html_text)
        self.assertIn("boot-dark", html_text)

    def test_the_light_figures_become_the_dark_ones_and_back_without_touching_data(self):
        args, eng, app = preset_app()
        cl = Client(app)
        light3, lightf = self.figs("light")
        dark3, darkf = self.figs("dark")
        live = []
        for fig in (light3, lightf):                                          # pretend live data, ranges and camera
            f = copy.deepcopy(fig)
            for i, tr in enumerate(f["data"]):
                if tr.get("mode") in ("markers", "markers+text") and tr.get("name") != "Sensors":
                    tr["x"], tr["y"] = [i + 0.5] * 3, [i + 1.5] * 3
                    if "z" in tr:
                        tr["z"] = [0.25] * 3
            live.append(f)
        live3, livef = live
        live3["layout"]["scene"]["xaxis"]["range"] = [-1.5, 1.5]              # a user zoom / follow window
        livef["layout"]["xaxis"]["range"] = [-2.0, 3.0]
        live3["layout"]["scene"]["camera"] = {"eye": {"x": 9, "y": 9, "z": 9}}
        r = cl.call("floor-plot.figure@", {"theme.data": "dark"})
        for live_fig, dark_fig, key, three_d in ((live3, dark3, "radar-plot", True), (livef, darkf, "floor-plot", False)):
            got = apply_patch(live_fig, r[key]["figure"])
            self.assertEqual(len(got["data"]), len(dark_fig["data"]))
            for i, (g, d, before) in enumerate(zip(got["data"], dark_fig["data"], live_fig["data"])):
                self.assertEqual(g.get("name"), d.get("name"), i)                  # trace order
                for attr in V.THEME_TRACE_KEYS:                                    # every colour now dark
                    self.assertEqual(g.get(attr), d.get(attr), (key, i, attr))
                for attr in ("x", "y", "z", "text", "i", "j", "k"):                # data untouched
                    self.assertEqual(g.get(attr), before.get(attr), (key, i, attr))
            lay, dark_lay = got["layout"], dark_fig["layout"]
            self.assertEqual((lay["paper_bgcolor"], lay["plot_bgcolor"], lay["font"]["color"]),
                             (dark_lay["paper_bgcolor"], dark_lay["plot_bgcolor"], dark_lay["font"]["color"]))
            axes = lay["scene"] if three_d else lay
            for ax in (("xaxis", "yaxis", "zaxis") if three_d else ("xaxis", "yaxis")):
                for attr in V.THEME_AXIS_KEYS:
                    self.assertEqual(axes[ax][attr], (dark_lay["scene"] if three_d else dark_lay)[ax][attr], (ax, attr))
            self.assertEqual(lay["uirevision"], "keep")
        gl3 = apply_patch(live3, r["radar-plot"]["figure"])["layout"]["scene"]
        self.assertEqual(gl3["xaxis"]["range"], [-1.5, 1.5])                     # ranges and camera are the user's
        self.assertEqual(gl3["yaxis"]["range"], [-4.0, 4.0])
        self.assertEqual(gl3["camera"], {"eye": {"x": 9, "y": 9, "z": 9}})
        self.assertEqual(apply_patch(livef, r["floor-plot"]["figure"])["layout"]["xaxis"]["range"], [-2.0, 3.0])
        self.assertEqual(apply_patch(livef, r["floor-plot"]["figure"])["layout"]["yaxis"]["scaleanchor"], "x")
        # and back to light
        back = cl.call("floor-plot.figure@", {"theme.data": "light"})
        round_trip = apply_patch(apply_patch(lightf, r["floor-plot"]["figure"]), back["floor-plot"]["figure"])
        for g, d in zip(round_trip["data"], lightf["data"]):
            for attr in V.THEME_TRACE_KEYS:
                self.assertEqual(g.get(attr), d.get(attr))
        self.assertEqual(round_trip["layout"]["paper_bgcolor"], V.COL["surface"])

    def test_plotly_theme_values(self):
        for theme, pal in (("light", V.COL), ("dark", V.DARK_COL)):
            d3, floor = self.figs(theme)
            for lay, axes in ((floor["layout"], [floor["layout"]["xaxis"], floor["layout"]["yaxis"]]),
                              (d3["layout"], [d3["layout"]["scene"][a] for a in ("xaxis", "yaxis", "zaxis")])):
                self.assertEqual((lay["paper_bgcolor"], lay["plot_bgcolor"]), (pal["surface"],) * 2, theme)
                self.assertEqual(lay["font"]["color"], pal["text"], theme)
                for ax in axes:
                    self.assertEqual(ax["color"], pal["muted"], theme)                         # tick text
                    self.assertEqual(ax["gridcolor"], V.rgba(pal["grid"], 0.9), theme)           # grid
                    self.assertEqual(ax["zerolinecolor"], V.rgba(pal["text"], 0.3), theme)       # zero lines
            self.assertEqual(d3["layout"]["legend"]["font"]["color"], pal["muted"], theme)
            by_name = {tr.get("name"): tr for tr in floor["data"] if tr.get("name")}
            self.assertEqual(by_name["Room map"]["marker"]["color"], pal["muted"], theme)         # room / static points
            self.assertEqual(by_name["Static points"]["marker"]["color"], pal["muted"], theme)
            self.assertEqual(by_name["Moving points"]["marker"]["color"], pal["accent"], theme)
            zones = by_name[V.ZONES_NAME]                                                         # zone fill / ring
            self.assertEqual((zones["fillcolor"], zones["line"]["color"]), (V.rgba(pal["live"], 0.5), pal["text"]), theme)
            labels = [tr for tr in floor["data"] if tr.get("mode") == "text"]
            self.assertTrue(labels and all(tr["textfont"]["color"] in (pal["text"], pal["muted"]) for tr in labels), theme)
            disk = next(tr for tr in d3["data"] if tr["type"] == "mesh3d")
            self.assertEqual(disk["color"], pal["live"], theme)
            wedges = [tr for tr in floor["data"] if tr.get("fill") == "toself" and tr.get("name") != V.ZONES_NAME]
            sensors = V.PALETTES[theme]["sensors"]
            self.assertEqual([w["line"]["color"] for w in wedges], [V.rgba(c, 0.6) for c in sensors], theme)
            self.assertEqual(list(floor["data"][-1]["marker"]["color"]), sensors, theme)
            self.assertEqual(list(d3["data"][V.build_base_figure(self.SENSORS, 4.0, True)[1]["sensors"]]["marker"]["color"]), sensors, theme)
        self.assertNotEqual(self.figs("light")[1]["layout"]["paper_bgcolor"], self.figs("dark")[1]["layout"]["paper_bgcolor"])
        self.assertEqual(V.norm_theme("nope"), "light")
        self.assertEqual(V.build_floor_figure(self.SENSORS, 4.0)[0].data[-1].marker.color,             # default arg = light
                         V.build_floor_figure(self.SENSORS, 4.0, theme="light")[0].data[-1].marker.color)

    def test_sensor_and_track_colours_suit_each_theme(self):
        for theme in ("light", "dark"):
            pal = V.PALETTES[theme]
            surface = pal["col"]["surface"]
            for c in pal["sensors"]:
                self.assertGreater(contrast(c, surface), 4.4, (theme, c))
            for c in pal["tracks"]:
                self.assertGreater(contrast(c, surface), 3.0, (theme, c))
            self.assertFalse(set(pal["tracks"]) & set(pal["sensors"]), theme)
            s1, s2, s3 = (hue(c) for c in pal["sensors"])                    # the identity survives: amber, blue, pink
            self.assertTrue(20 <= s1 <= 45 and 195 <= s2 <= 215 and 315 <= s3 <= 340, (theme, s1, s2, s3))
            for i in range(3):
                self.assertEqual(V.sensor_color(i, theme), pal["sensors"][i])
        self.assertEqual(V.DARK_SENSOR_COLORS, ["#F0A23A", "#58A6E7", "#D678AB"])
        self.assertEqual(V.sensor_color(0), V.SENSOR_COLORS[0])                  # default stays light
        self.assertEqual(V.sensor_color(4, "dark"), V.DARK_SENSOR_COLORS[1])
        dark_muted_on_surface = contrast(V.DARK_COL["muted"], V.DARK_COL["surface"])
        self.assertGreater(dark_muted_on_surface, 4.5)
        self.assertGreater(contrast(V.DARK_COL["text"], V.DARK_COL["bg"]), 12)
        self.assertGreater(contrast(V.DARK_COL["danger"], V.DARK_COL["surface"]), 4.5)

    def test_live_points_sparklines_and_tracks_use_the_chosen_theme(self):
        src = V.MockSource()
        eng = V.Engine(src, 30.0, 0.4, 0.1, classify=False)
        eng.start()
        try:
            time.sleep(0.8)
            app = V.create_app(src, eng, V.RecordingController(src, root="/nonexistent"), mock_args([]))
            cl = Client(app)
            slots = V.build_floor_figure(src.sensors, 4.0, zone=True)[1]
            for theme, pal in (("dark", V.DARK_SENSOR_COLORS), ("light", V.SENSOR_COLORS), (None, V.SENSOR_COLORS)):
                st = {"follow.value": "free", "zoom.value": 2.5, "show-s.value": 1.0, "view-mode.value": "floor",
                      "cam-top.n_clicks": 0, "cam-iso.n_clicks": 0, "show-tracks.value": ["on"], "theme.data": theme}
                colors = set()
                for _ in range(20):
                    patch = cl.call("floor-plot.figure", {"tick.n_intervals": 31}, st)["floor-plot"]["figure"]
                    for op in patch["operations"]:
                        if op["location"] == ["data", slots["moving"], "marker", "color"]:
                            colors |= set(op["params"]["value"])
                    if colors:
                        break
                    time.sleep(0.2)
                self.assertTrue(colors, theme)
                self.assertLessEqual(colors, set(pal), theme)
                r = cl.call("clock.children", {"slow-tick.n_intervals": 3, "theme.data": theme})
                for i in range(3):
                    self.assertEqual(r[f"spark-{i}"]["figure"]["data"][0]["line"]["color"], pal[i], (theme, i))
        finally:
            eng.halt.set()
            eng.join(2)

    def test_theme_does_not_touch_tracking_or_recording(self):
        args, eng, app = preset_app()
        cl = Client(app)
        before = eng.config.snapshot()
        for theme in ("dark", "light", "dark"):
            cl.call("theme.data", {"theme-toggle.n_clicks": 1}, {"theme.data": theme})
            cl.call("app-root.className", {"theme.data": theme})
            cl.call("floor-plot.figure@", {"theme.data": theme})
        self.assertEqual(eng.config.snapshot(), before)
        self.assertEqual(cl.status()["rec-badge"]["className"], "rec-badge off")
        theme_cbs = [d for d in cl.deps if any(i["id"] in ("theme", "theme-toggle") for i in d["inputs"])]
        for d in theme_cbs:                                                     # only presentation props are written
            outs = [o.split(".")[0] for o in d["output"].strip(".").split("...")]
            self.assertTrue(set(outs) <= {"theme", "app-root", "theme-toggle", "radar-plot", "floor-plot",
                                          "alert-strip", "clock", "conn-state", "timeline",
                                          *[f"{k}-{i}" for i in range(3) for k in ("sdot", "sstate", "sfps", "sppf", "sage", "spark")]}, outs)

    def test_theme_control_sits_quietly_in_the_header(self):
        args, eng, app = preset_app()
        header = next(c for c in app.layout._traverse() if getattr(c, "className", None) == "header")
        self.assertIn("theme-toggle", ids_in(header))
        ids = [i for i in ids_in(header)]
        self.assertEqual(ids.index("theme-toggle"), ids.index("clock") + 1)     # next to the clock
        btn = app.layout["theme-toggle"]
        self.assertEqual(btn.className, "theme-toggle")
        css, _, _ = css_blocks()
        rule = css[css.index(".theme-toggle {"):css.index("}", css.index(".theme-toggle {"))]
        self.assertIn("background: transparent", rule)
        self.assertIn("border: 0", rule)

    def test_css_tokens_match_the_plotly_palettes_and_components_use_only_tokens(self):
        css, light_block, dark_block = css_blocks()
        light, dark = css_tokens(light_block), css_tokens(dark_block)
        for tokens, pal, sensors in ((light, V.COL, V.SENSOR_COLORS), (dark, V.DARK_COL, V.DARK_SENSOR_COLORS)):
            for token, key in (("--bg", "bg"), ("--surface", "surface"), ("--surface-2", "surface2"),
                               ("--text", "text"), ("--muted", "muted"), ("--border", "border"),
                               ("--border-strong", "grid"), ("--live", "live"), ("--danger", "danger"),
                               ("--ok", "ok")):
                self.assertEqual(tokens[token].upper(), pal[key].upper(), token)
            for i, c in enumerate(sensors):
                self.assertEqual(tokens[f"--s{i + 1}"].upper(), c.upper(), i)
        self.assertEqual(dark["--accent"].upper(), "#FF6840")
        for name in ("--bg", "--surface", "--surface-2", "--text", "--muted", "--border", "--accent", "--live",
                     "--danger", "--s1", "--s2", "--s3"):
            self.assertIn(name, light, name)
            self.assertIn(name, dark, name)
        self.assertEqual({k for k in dark if k not in light}, set())              # dark only overrides existing names
        rest = re.sub(r"/\*.*?\*/", "", css.replace(light_block, "").replace(dark_block, ""), flags=re.S)   # component rules only
        self.assertEqual(re.findall(r"#[0-9A-Fa-f]{3,8}\b|rgba?\(", rest), [])    # no literal colour in a component rule
        self.assertNotIn("theme-dark", rest.replace(":root:has(.app.theme-dark)", ""))   # no per-component dark overrides
        for banned in ("backdrop-filter", "gradient(", "text-shadow", "#0B0F1A", "#38BDF8", "@import", "url(", "box-shadow: 0 0"):
            self.assertNotIn(banned, css, banned)
        self.assertIn("color-scheme: dark", dark_block)

    def test_active_track_keeps_the_lime_block_in_both_themes(self):
        css, light_block, dark_block = css_blocks()
        light, dark = css_tokens(light_block), css_tokens(dark_block)
        rule = css[css.index(".presence.yes .value {"):]
        rule = rule[:rule.index("}")]
        self.assertIn("background: var(--live)", rule)
        self.assertIn("color: var(--on-live)", rule)                              # near-black text on the lime block
        self.assertEqual(light["--live"], dark["--live"])                         # the same lime
        for tokens in (light, dark):
            self.assertGreater(contrast(tokens["--on-live"], tokens["--live"]), 12)
            self.assertLess(sum(int(tokens["--on-live"][i:i + 2], 16) for i in (1, 3, 5)), 150)   # dark text
        self.assertEqual(re.findall(r"[^-]color:\s*var\(--live\)", css), [])        # lime is never text
        self.assertIn(".presence.no .value { color: var(--muted); }", css)         # NO ACTIVE TRACKS stays quiet
        self.assertIn("box-shadow: inset 0 -0.14em 0 var(--accent)", css)          # learning: orange
        self.assertIn(".rec-badge.on { background: var(--danger)", css)            # REC / error: red
        self.assertIn(".alert-strip { padding: 12px 40px; background: var(--danger)", css)
        for tokens in (light, dark):                                              # text on red and on orange stays readable
            self.assertGreater(contrast(tokens["--on-danger"], tokens["--danger"]), 4.5)
            self.assertGreater(contrast(tokens["--on-accent"], tokens["--accent"]), 4.5)
        self.assertGreater(contrast(dark["--accent-text"], dark["--surface"]), 4.5)

    def test_presence_strings_do_not_depend_on_the_theme(self):
        args, eng, app = preset_app()
        eng.state = {"learning": False, "left": 0.0, "tracks": [{}], "zones": []}
        r = Client(app).call("presence-card.className", {"tick.n_intervals": 3})
        self.assertEqual((r["presence-card"]["className"], r["presence-text"]["children"]),
                         ("card presence yes", "ACTIVE TRACK"))                  # the lime block comes from CSS, in both themes


def contrast(fg, bg):
    def lum(h):
        h = h.lstrip("#")
        c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class MockModeUnchangedTest(unittest.TestCase):
    def test_dense_mock_still_tracks_two_people(self):
        """Dense mock on a fake clock (fixed times, seeded): the classic pipeline keeps 2 tracks."""
        clock = types.SimpleNamespace(t=7000.0)
        real_time = V.time
        V.time = types.SimpleNamespace(time=lambda: clock.t, strftime=real_time.strftime,
                                       localtime=real_time.localtime)
        try:
            mock = V.MockSource(dense=True)
            mock.rng = np.random.default_rng(3)
            counts = []

            class Replay:                         # mock frames, advancing the fake clock 0.1 s
                live, sensors, label = False, mock.sensors, "test"

                def background_points(self):
                    return mock.background_points()

                def next_frame(self):
                    if eng.state.get("history") is not None:
                        counts.append(len(eng.state["tracks"]))
                    if len(counts) >= 300:
                        eng.halt.set()
                    clock.t += 0.1
                    return mock.next_frame()

            eng = V.Engine(Replay(), 30.0, 0.4, 0.1, classify=True)
            eng.run()                             # in this thread; stops itself after 300 ticks
        finally:
            V.time = real_time
        self.assertGreaterEqual(float(np.mean(counts[20:])), 1.9)

    def test_all_callbacks_answer_in_mock_modes(self):
        for argv, dense in (([], False), (["--mock-dense"], True), (["--sparse"], False)):
            src = V.MockSource(dense=dense)
            eng = V.Engine(src, 30.0, 0.4, 0.1, classify=False, sparse="--sparse" in argv)
            eng.start()
            try:
                time.sleep(0.6)
                app = V.create_app(src, eng, V.RecordingController(src, root="/nonexistent"), mock_args(argv))
                cl = Client(app)
                self.assertEqual(cl.c.get("/").status_code, 200)
                self.assertEqual(cl.c.get("/_dash-layout").status_code, 200)
                st = {"follow.value": "free", "zoom.value": 2.5, "show-s.value": 0.1, "view-mode.value": "both",
                      "cam-top.n_clicks": 0, "cam-iso.n_clicks": 0,
                      "show-tracks.value": [] if "--sparse" in argv else ["on"]}
                self.assertIsNotNone(cl.call("floor-plot.figure", {"tick.n_intervals": 30}, st))
                self.assertIsNotNone(cl.call("presence-card.className", {"tick.n_intervals": 3}))
                self.assertIsNotNone(cl.call("clock.children", {"slow-tick.n_intervals": 3}))
                self.assertIsNotNone(cl.call("floor-wrap.className", {"view-mode.value": "floor"}))
                self.assertIsNotNone(cl.status())
            finally:
                eng.halt.set()
                eng.join(2)


if __name__ == "__main__":
    unittest.main()
