"""Unit tests for the opt-in tracking options: xy-only clustering and a separate miss limit
for still tracks (tracking.py), and the matching eval_detection.py parameters. Synthetic,
deterministic data; the defaults must behave exactly as before."""
import unittest

import numpy as np
from sklearn.cluster import DBSCAN

import eval_detection as ed
from tracking import Background, Tracker, cluster


def z_split_points(rng, centre=(0.5, 0.5), n=6, z=(0.4, 1.4)):
    """n points close together in xy, alternating between two heights 1 m apart."""
    xy = np.asarray(centre) + rng.normal(0, 0.05, (n, 2))
    return np.column_stack([xy, np.resize(z, n)])


def misses_until_dropped(tracker, dets_per_hit):
    """Feed one detection per hit, then empty frames; return how many empty frames it took
    for the track to disappear (a limit of L misses gives L + 1)."""
    t = 0.0
    for d in dets_per_hit:
        tracker.update([d], t)
        t += 0.1
    n = 0
    while tracker.tracks and n < 1000:
        tracker.update([], t)
        t += 0.1
        n += 1
    return n


def det(n_moving=None, c=(1.0, 1.0, 1.0), n=6):
    d = {"c": np.asarray(c, float), "n": n}
    if n_moving is not None:
        d["n_moving"] = n_moving
    return d


class ClusterTest(unittest.TestCase):
    def test_default_is_plain_3d_dbscan(self):
        xyz = np.random.default_rng(0).normal(0, 0.5, (60, 3))
        expected = DBSCAN(eps=0.4, min_samples=4).fit_predict(xyz)
        np.testing.assert_array_equal(cluster(xyz), expected)
        np.testing.assert_array_equal(cluster(xyz, 0.4, 4, xy_only=False), expected)

    def test_xy_only_ignores_height(self):
        xyz = z_split_points(np.random.default_rng(1))
        self.assertTrue(np.all(cluster(xyz) == -1))          # 3 + 3 points, 1 m apart in z
        lab = cluster(xyz, xy_only=True)
        self.assertTrue(np.all(lab == lab[0]) and lab[0] != -1)

    def test_xy_only_separates_by_xy(self):
        rng = np.random.default_rng(2)
        xyz = np.vstack([z_split_points(rng, (0, 0)), z_split_points(rng, (2, 0))])
        lab = cluster(xyz, eps=0.6, xy_only=True)
        self.assertEqual(len(set(lab[:6].tolist())), 1)
        self.assertEqual(len(set(lab[6:].tolist())), 1)
        self.assertNotEqual(lab[0], lab[6])

    def test_too_few_points_are_noise(self):
        xyz = np.zeros((3, 3))
        self.assertTrue(np.all(cluster(xyz, xy_only=True) == -1))


class TrackerMissesTest(unittest.TestCase):
    def test_defaults_unchanged(self):
        tr = Tracker()
        self.assertEqual((tr.max_misses, tr.max_misses_still), (25, None))
        for d in (det(), det(n_moving=0), det(n_moving=3)):
            self.assertEqual(misses_until_dropped(Tracker(), [d] * 6), 26)

    def test_max_misses_is_honoured(self):
        self.assertEqual(misses_until_dropped(Tracker(max_misses=50), [det()] * 3), 51)

    def test_still_track_uses_the_still_limit(self):
        mk = lambda: Tracker(max_misses=5, max_misses_still=20, still_hits=3)  # noqa: E731
        self.assertEqual(misses_until_dropped(mk(), [det(n_moving=0)] * 3), 21)
        self.assertEqual(misses_until_dropped(mk(), [det(n_moving=2)] * 3), 6)

    def test_detections_without_n_moving_count_as_moving(self):
        tr = Tracker(max_misses=5, max_misses_still=20, still_hits=3)
        self.assertEqual(misses_until_dropped(tr, [det()] * 3), 6)

    def test_still_needs_still_hits_detections_without_motion(self):
        mk = lambda: Tracker(max_misses=5, max_misses_still=20, still_hits=3)  # noqa: E731
        self.assertEqual(misses_until_dropped(mk(), [det(n_moving=0)] * 2), 6)      # too few hits
        recent_motion = [det(n_moving=0)] * 4 + [det(n_moving=1), det(n_moving=0)]
        self.assertEqual(misses_until_dropped(mk(), recent_motion), 6)
        settled = [det(n_moving=1)] + [det(n_moving=0)] * 3
        self.assertEqual(misses_until_dropped(mk(), settled), 21)

    def test_still_limit_can_be_shorter(self):
        tr = Tracker(max_misses=25, max_misses_still=2, still_hits=3)
        self.assertEqual(misses_until_dropped(tr, [det(n_moving=0)] * 3), 3)

    def test_still_tracks_keep_their_id(self):
        tr = Tracker(max_misses=5, max_misses_still=20, still_hits=3, confirm_hits=1)
        for k in range(3):
            tr.update([det(n_moving=0)], k * 0.1)
        for k in range(3, 18):                 # 15 misses: past max_misses, within the still limit
            tr.update([], k * 0.1)
        confirmed, assign = tr.update([det(n_moving=0)], 1.8)
        self.assertEqual([t.id for t in confirmed], [1])
        self.assertEqual(assign, {0: 1})


def synthetic_session(frames, n_ticks=50):
    """eval_detection.prepare-style session: frames(k) -> (xyz, vel) for tick k, all sensors,
    empty frozen background, whole replay inside the active window."""
    ticks = []
    for k in range(n_ticks):
        xyz, vel = frames(k)
        ticks.append((xyz, vel, np.arange(len(xyz)) % 3))
    bg = Background()
    bg.freeze()
    return {"ticks": ticks, "bg": bg, "n_learn": 0, "start": 0.0,
            "active": (0.0, n_ticks * ed.TICK_S), "role": "person"}


class EvalOptionsTest(unittest.TestCase):
    def test_defaults_unchanged(self):
        self.assertEqual(ed.DEFAULTS["xy-cluster"], 0)
        self.assertEqual(ed.DEFAULTS["max-misses-still"], -1)
        self.assertEqual((ed.DEFAULTS["eps"], ed.DEFAULTS["max-misses"]), (0.4, 25))

    def test_xy_cluster_option(self):
        rng = np.random.default_rng(3)
        sess = synthetic_session(lambda k: (z_split_points(rng), np.full(6, 0.5)))
        self.assertEqual(ed.replay(sess, ed.DEFAULTS)["share"], 0.0)
        on = ed.replay(sess, dict(ed.DEFAULTS, **{"xy-cluster": 1}))
        self.assertGreater(on["share"], 0.9)
        self.assertEqual(on["ids"], 1)

    def test_max_misses_still_option(self):
        """10 ticks of a person, then 40 empty ticks; confirmed from tick 2."""
        rng = np.random.default_rng(4)

        def frames(vel):
            def f(k):
                if k >= 10:
                    return np.empty((0, 3)), np.empty(0)
                return np.column_stack([rng.normal(0.5, 0.05, (6, 2)), np.ones(6)]), np.full(6, vel)
            return f

        still, moving = synthetic_session(frames(0.0)), synthetic_session(frames(0.5))
        off = ed.DEFAULTS
        on = dict(ed.DEFAULTS, **{"max-misses-still": 100})
        self.assertAlmostEqual(ed.replay(still, off)["share"], 33 / 50)     # ticks 2..34
        self.assertAlmostEqual(ed.replay(still, on)["share"], 48 / 50)      # ticks 2..49
        self.assertAlmostEqual(ed.replay(moving, on)["share"], 33 / 50)     # moving: unchanged


if __name__ == "__main__":
    unittest.main()
