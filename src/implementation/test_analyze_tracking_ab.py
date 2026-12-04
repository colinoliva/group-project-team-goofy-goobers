"""Tests for analyze_tracking_ab.py and the replay(trace=) hook it relies on. Synthetic,
deterministic data (the helpers come from test_tracking.py); nothing here reads data/."""
import unittest

import numpy as np

import analyze_tracking_ab as ab
import eval_detection as ed
from test_tracking import synthetic_session, z_split_points


def walker_session(n_ticks=60):
    """A moving 'person' that DBSCAN in 3D cannot cluster (points spread in z), x-y clusters."""
    rng = np.random.default_rng(3)
    return synthetic_session(lambda k: (z_split_points(rng), np.full(6, 0.5)), n_ticks=n_ticks)


def trace_row(t, present=(), matched=(), n_det=0):
    return {"t": t, "n_det": n_det, "present": {i: np.zeros(2) for i in present},
            "matched": {i: {"n": 6, "n_moving": 6, "sensors": {0: 3, 1: 3}, "xy": np.zeros(2)} for i in matched},
            "fg": np.zeros(3, int)}


class ConfigTest(unittest.TestCase):
    def test_ablation_is_the_eight_requested_settings(self):
        got = {label: (c["xy-cluster"], c["eps"], c["max-misses"]) for label, c in ab.PRESETS["ablation"]}
        self.assertEqual(got, {
            "baseline": (0, 0.4, 25), "xy": (1, 0.4, 25), "eps": (0, 0.6, 25), "persist": (0, 0.4, 50),
            "xy+eps": (1, 0.6, 25), "xy+persist": (1, 0.4, 50), "eps+persist": (0, 0.6, 50),
            "xy+eps+persist": (1, 0.6, 50)})

    def test_configs_only_touch_the_three_parameters(self):
        for presets in ab.PRESETS.values():
            for _, over in presets:
                self.assertEqual(set(over), {"xy-cluster", "eps", "max-misses"})
        base = ab.params(dict(ab.PRESETS["ab"])["baseline"])
        self.assertEqual(base, ed.DEFAULTS)         # baseline is the library default today

    def test_ab_improved_is_the_viewer_combination(self):
        self.assertEqual(dict(ab.PRESETS["ab"])["improved"], {"xy-cluster": 1, "eps": 0.6, "max-misses": 50})

    def test_parse_config(self):
        self.assertEqual(ab.parse_config("x:xy-cluster=1,eps=0.5,max-misses=7"),
                         ("x", {"xy-cluster": 1, "eps": 0.5, "max-misses": 7}))
        for bad in ("nolabel", "x:", "x:nope=1", "x:eps="):
            with self.assertRaises(SystemExit):
                ab.parse_config(bad)


class EmptyIntervalTest(unittest.TestCase):
    ev = [[5.0, "go"], [10.0, "clean_empty_start"], [310.0, "clean_empty_end"]]

    def test_reads_the_marks(self):
        self.assertEqual(ab.empty_interval(self.ev, "clean_empty_start", "clean_empty_end"), (10.0, 310.0))

    def test_missing_or_reversed_marks_are_refused(self):
        with self.assertRaises(SystemExit):
            ab.empty_interval(self.ev[:2], "clean_empty_start", "clean_empty_end")
        with self.assertRaises(SystemExit):
            ab.empty_interval([[9.0, "clean_empty_end"], [10.0, "clean_empty_start"]],
                              "clean_empty_start", "clean_empty_end")


class ReplayTraceTest(unittest.TestCase):
    def test_trace_does_not_change_the_replay(self):
        sess = walker_session()
        for p in (ed.DEFAULTS, dict(ed.DEFAULTS, **{"xy-cluster": 1})):
            plain = ed.replay(sess, p)
            trace = []
            traced = ed.replay(sess, p, trace=trace)
            for key in ("ticks", "per_tick", "share", "ids", "ids_per_min"):
                self.assertEqual(plain[key], traced[key])
            self.assertEqual(len(trace), len(sess["ticks"]))

    def test_trace_contents(self):
        trace = []
        ed.replay(walker_session(), dict(ed.DEFAULTS, **{"xy-cluster": 1}), trace=trace)
        self.assertTrue(any(r["matched"] for r in trace))
        r = next(r for r in trace if r["matched"])
        tid = next(iter(r["matched"]))
        self.assertIn(tid, r["present"])
        self.assertEqual(sum(r["matched"][tid]["sensors"].values()), r["matched"][tid]["n"])
        self.assertEqual(len(r["fg"]), 3)
        self.assertTrue(all(len(r_["fg"]) == 3 for r_ in trace))

    def test_metrics_follow_the_replay_and_the_setting(self):
        sess = walker_session()
        a1 = sess["active"][1]
        off = ab.replay_metrics(sess, ab.params(ab.PRESETS["ab"][0][1]), 0.0, a1)   # cross-checks replay()
        on = ab.replay_metrics(sess, ab.params(ab.PRESETS["ab"][1][1]), 0.0, a1)
        self.assertEqual((off["ids"], off["n_present"], off["n_real"], off["n_any_det"]), (0, 0, 0, 0))
        self.assertEqual(on["ids"], 1)
        self.assertGreater(on["n_real"], 0.8 * on["n"])
        self.assertEqual(on["n_multi"], 0)
        self.assertEqual(on["gaps"], [])

    def test_window_selects_ticks(self):
        sess = walker_session()
        m = ab.replay_metrics(sess, ab.params(ab.IMPROVED), 2.0, 4.0)
        self.assertEqual(m["n"], 20)
        self.assertEqual(m["dur"], 2.0)


class TrackMetricsTest(unittest.TestCase):
    def make(self):
        # 10 ticks of 0.1 s: id1 on 0-3, nobody 4-5, id2 on 6-9, id3 on 8-9 (a duplicate of id2)
        present = {0: [1], 1: [1], 2: [1], 3: [1], 4: [], 5: [], 6: [2], 7: [2], 8: [2, 3], 9: [2, 3]}
        matched = {0: [1], 2: [1], 6: [2], 9: [2, 3]}
        return [trace_row(k * 0.1, present[k], matched.get(k, ()), n_det=1 if k in matched or k == 5 else 0)
                for k in range(10)]

    def test_hand_built_trace(self):
        m = ab.track_metrics(self.make(), 0.0, 1.0 - 1e-9)
        self.assertEqual(m["n"], 10)
        self.assertEqual((m["n_present"], m["n_real"], m["n_multi"], m["max_sim"]), (8, 4, 2, 2))
        self.assertEqual(m["n_any_det"], 5)
        self.assertEqual(m["ids"], 3)
        self.assertEqual({k: round(v, 3) for k, v in m["life"].items()}, {1: 0.4, 2: 0.4, 3: 0.2})
        self.assertEqual({k: round(v, 3) for k, v in m["detected_s"].items()}, {1: 0.2, 2: 0.2, 3: 0.1})
        self.assertAlmostEqual(m["sum_tracks"] / m["n"], 1.0)
        self.assertEqual([round(g, 3) for g in m["gaps"]], [0.2])
        self.assertEqual(m["first_s"], 0.0)
        self.assertEqual(m["ended_inside"], 1)          # id1 ended before the window end
        self.assertEqual(m["overlap_pairs"], 0)         # id2/id3 overlap only 2 ticks (< 1 s)

    def test_first_track_offset_and_empty_window(self):
        rows = [trace_row(k * 0.1, [1] if k >= 4 else []) for k in range(10)]
        self.assertAlmostEqual(ab.track_metrics(rows, 0.0, 1.0)["first_s"], 0.4)
        self.assertIsNone(ab.track_metrics([trace_row(0.0)], 0.0, 1.0)["first_s"])
        with self.assertRaises(ValueError):
            ab.track_metrics(rows, 5.0, 6.0)

    def test_overlapping_ids(self):
        rows = [trace_row(k * 0.1, [1, 2]) for k in range(12)]
        self.assertEqual(ab.track_metrics(rows, 0.0, 2.0)["overlap_pairs"], 1)

    def test_pool_adds_up_ticks_not_ratios(self):
        a = ab.track_metrics([trace_row(k * 0.1, [1]) for k in range(10)], 0.0, 1.0)
        b = ab.track_metrics([trace_row(k * 0.1, [], n_det=0) for k in range(30)], 0.0, 3.0)
        p = ab.pool([a, b])
        self.assertEqual(p["n"], 40)
        self.assertAlmostEqual(p["cover"], 10 / 40)
        self.assertAlmostEqual(p["ids_min"], 1 / (4.0 / 60))
        self.assertEqual(p["first"], [0.0])
        self.assertEqual(p["max_life"], 1.0)
        self.assertIsNone(ab.pool([b])["med_life"])

    def test_false_track_report(self):
        rows = [trace_row(k * 0.1, [7] if k >= 3 else [], [7] if k >= 3 else [], n_det=1) for k in range(10)]
        m = ab.track_metrics(rows, 0.0, 1.0)
        (line,) = ab.false_tracks(m, 0.0, {0: "S1", 1: "S2"})
        self.assertIn("#7", line)
        self.assertIn("appears 0.3 s", line)
        self.assertIn("S1:21", line)                    # 7 ticks x 3 points
        self.assertIn("S2:21", line)


class SpatialAndRawTest(unittest.TestCase):
    def test_spatial_statistics(self):
        # sensors 0 and 1 each see two moving points on a line, 0.1 m apart per sensor
        pts = np.array([[0.0, 0, 1], [0.1, 0, 1], [0.2, 0, 1], [0.3, 0, 1]])
        ticks = [(pts, np.full(4, 0.5), np.array([0, 0, 1, 1]))] * 12
        sess = {"ticks": ticks, "start": 0.0}
        st = ab.spatial_stats(sess, 0.0, 1.2)
        self.assertGreater(st["pools"], 0)
        self.assertAlmostEqual(st["nn_any"], 0.0)              # the same point repeats across the pool
        self.assertAlmostEqual(st["nn_x"], 0.15)               # 0.1 and 0.2 m to the other sensor
        self.assertAlmostEqual(st["centroid"], 0.2)
        self.assertEqual(list(st["pairs"]), [(0, 1)])

    def test_raw_rates(self):
        def frame(t, sensor, vels, dist=2.0):
            pts = np.zeros((len(vels), 6))
            pts[:, 1], pts[:, 3] = dist, vels
            return {"t": t, "sensor": sensor, "pts": pts}
        frames = [frame(0.1 * k, 0, [0.5, 0.0]) for k in range(10)] + [frame(0.5, 1, [0.5], dist=0.2)]
        out = ab.raw_rates(frames, 0.0, 1.0, 3)
        self.assertEqual(out[0]["frames"], 10)
        self.assertAlmostEqual(out[0]["pts"], 2.0)
        self.assertAlmostEqual(out[0]["mov"], 1.0)
        self.assertAlmostEqual(out[0]["vmax"], 0.5)
        self.assertEqual(out[0]["near"], 0.0)
        self.assertEqual(out[1]["near"], 1.0)                  # inside the 0.3 m range filter
        self.assertEqual(out[2]["frames"], 0)
        self.assertAlmostEqual(out[2]["gap"], 1.0)

    def test_kept_rates_use_the_filtered_ticks(self):
        pts = np.zeros((2, 3))
        ticks = [(pts, np.array([0.5, 0.0]), np.array([0, 0]))] * 10
        sess = {"ticks": ticks, "start": 0.0, "n_frames": np.ones((10, 2), int)}
        self.assertAlmostEqual(ab.kept_rates(sess, 0.0, 1.0)[0], 1.0)
        self.assertAlmostEqual(ab.kept_rates(sess, 0.0, 1.0)[1], 0.0)


if __name__ == "__main__":
    unittest.main()
