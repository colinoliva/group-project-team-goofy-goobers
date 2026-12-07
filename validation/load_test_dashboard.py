#!/usr/bin/env python3
"""Local load/stress test for the Dash dashboard, on MOCK data (no radar hardware).

What it does (production code is not modified):
  * starts the real `radar_dash_viewer.main()` in a child process (default mock source),
    with one wrapper that only counts Engine ticks (it logs a timestamp per MockSource.next_frame);
  * idle phase: no clients, only CPU/RSS sampling (separates engine cost from request cost);
  * baseline phase: 1 simulated browser at the dashboard's real callback rates;
  * stress phase: N simulated browsers (default 8) at the same per-browser rates;
  * samples the child's CPU% and RSS every few seconds (psutil) and writes JSON + Markdown.

A simulated browser posts to /_dash-update-component the way the real page does: every
`tick` interval it fires each callback that has `tick.n_intervals` as an Input, every `slow-tick`
interval it fires each callback that has `slow-tick.n_intervals` as an Input. Interval lengths
and State values are read from the running app's own layout/dependencies. Callbacks inside one
simulated browser run one after another (a real browser may overlap them).

Requires numpy and psutil (psutil is a dev-only dependency; it is not in requirements.txt).

    cd src/implementation
    python3 ../../validation/load_test_dashboard.py --baseline-s 600 --stress-s 120 --clients 8
"""
import argparse
import datetime
import http.client
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IMPL = REPO / "src" / "implementation"
HOST = "127.0.0.1"
TIMEOUT_S = 5.0


# ---------------------------------------------------------------- child: the real viewer
def serve(port, tick_log):
    """Run the unmodified viewer; the only addition is a tick counter around next_frame."""
    os.chdir(IMPL)
    sys.path.insert(0, str(IMPL))
    import radar_dash_viewer as V
    log = open(tick_log, "w", buffering=1)
    original = V.MockSource.next_frame

    def counted(self):
        log.write(f"{time.time():.6f}\n")
        return original(self)

    V.MockSource.next_frame = counted
    V.main(["--port", str(port)])


# ---------------------------------------------------------------- helpers
def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def lat_stats(lat_s):
    ms = [x * 1000 for x in lat_s]
    return {"n": len(ms), "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95), "p99_ms": pct(ms, 99),
            "max_ms": max(ms) if ms else None, "mean_ms": float(np.mean(ms)) if ms else None}


def get_json(port, path):
    c = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT_S)
    c.request("GET", path)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, json.loads(data)


def layout_defaults(node, out):
    """Every `id.prop -> value` the served layout starts with (what a freshly loaded page holds)."""
    if isinstance(node, list):
        for x in node:
            layout_defaults(x, out)
    elif isinstance(node, dict) and "props" in node:
        props = node["props"]
        if isinstance(props.get("id"), str):
            for k, v in props.items():
                out[f"{props['id']}.{k}"] = v
        layout_defaults(props.get("children"), out)
    return out


def build_callbacks(deps, defaults, trigger):
    """[(label, request builder)] for every callback with `trigger` among its Inputs."""
    out = []
    for d in deps:
        ins = [f"{i['id']}.{i['property']}" for i in d["inputs"]]
        if trigger not in ins:
            continue
        o = d["output"]
        outs = ([{"id": x.split(".")[0], "property": x.split(".")[1]} for x in o.strip(".").split("...")]
                if o.startswith("..") else [{"id": o.split(".")[0], "property": o.split(".")[1]}])
        outs = outs if o.startswith("..") else outs[0]
        label = (o.strip(".").split("...")[0] if o.startswith("..") else o)[:48]

        def build(n, d=d, o=o, outs=outs):
            given = dict(defaults, **{trigger: n})
            body = {"output": o, "outputs": outs,
                    "inputs": [{"id": i["id"], "property": i["property"],
                                "value": given.get(f"{i['id']}.{i['property']}")} for i in d["inputs"]],
                    "state": [{"id": i["id"], "property": i["property"],
                               "value": given.get(f"{i['id']}.{i['property']}")} for i in d["state"]],
                    "changedPropIds": [trigger]}
            return json.dumps(body)
        out.append((label, build))
    return out


class Browser(threading.Thread):
    """One simulated browser: fixed-schedule tick rounds plus slow-tick rounds, one thread."""

    def __init__(self, port, tick_cbs, slow_cbs, tick_s, slow_s, deadline):
        super().__init__(daemon=True)
        self.port, self.tick_cbs, self.slow_cbs = port, tick_cbs, slow_cbs
        self.tick_s, self.slow_s, self.deadline = tick_s, slow_s, deadline
        self.records = []              # (label, latency_s, status or None, resp_bytes, req_bytes, error)
        self.rounds = self.late_rounds = self.slow_rounds = 0
        self.expected_rounds = 0

    def post(self, label, body):
        t0 = time.perf_counter()
        try:
            c = http.client.HTTPConnection(HOST, self.port, timeout=TIMEOUT_S)
            c.request("POST", "/_dash-update-component", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            c.close()
            status, err = r.status, ("http" if r.status not in (200, 204) else None)
            size = len(data)
        except socket.timeout:
            status, size, err = None, 0, "timeout"
        except Exception:
            status, size, err = None, 0, "connection"
        self.records.append((label, time.perf_counter() - t0, status, size, len(body), err))

    def run(self):
        start = time.time()
        nxt, slow_next, n, slow_n = start, start, 0, 0
        while time.time() < self.deadline:
            n += 1
            for label, build in self.tick_cbs:
                self.post(label, build(n))
            self.rounds += 1
            if time.time() >= slow_next:
                slow_n += 1
                for label, build in self.slow_cbs:
                    self.post(label, build(slow_n))
                self.slow_rounds += 1
                slow_next += self.slow_s
            nxt += self.tick_s
            wait = nxt - time.time()
            if wait > 0:
                time.sleep(wait)
            else:                       # fell behind: skip ahead (no burst), count it
                self.late_rounds += 1
                nxt = time.time()
        self.expected_rounds = int((self.deadline - start) / self.tick_s)


class Sampler(threading.Thread):
    def __init__(self, child_pid, every_s):
        super().__init__(daemon=True)
        import psutil
        self.child, self.me = psutil.Process(child_pid), psutil.Process()
        self.every, self.phase, self.samples, self.stop = every_s, "startup", [], threading.Event()
        self.child.cpu_percent(None)
        self.me.cpu_percent(None)

    def run(self):
        while not self.stop.wait(self.every):
            try:
                self.samples.append({"t": time.time(), "phase": self.phase,
                                     "cpu_pct": self.child.cpu_percent(None),
                                     "rss_mb": self.child.memory_info().rss / 1e6,
                                     "loadgen_cpu_pct": self.me.cpu_percent(None),
                                     "threads": self.child.num_threads()})
            except Exception:
                break


def free_port():
    s = socket.socket()
    s.bind((HOST, 0))
    port = s.getsockname()[1]
    s.close()
    return port


def git_info():
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": [ln for ln in run("status", "--porcelain").splitlines()]}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline-s", type=float, default=600.0)
    ap.add_argument("--stress-s", type=float, default=120.0)
    ap.add_argument("--idle-s", type=float, default=60.0)
    ap.add_argument("--clients", type=int, default=8, help="simulated browsers in the stress phase")
    ap.add_argument("--sample-s", type=float, default=5.0)
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--tag", default="", help="suffix for the output file names (diagnostic runs)")
    ap.add_argument("--child-env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment variable for the viewer process (diagnostics only, e.g. KMP_BLOCKTIME=0)")
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--tick-log", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.serve:
        return serve(args.port, args.tick_log)

    import psutil  # noqa: F401  (fail early with a clear message)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_date = datetime.date.today().strftime("%Y%m%d")
    stem = out_dir / f"dashboard_load_{run_date}{'_' + args.tag if args.tag else ''}"
    child_env = dict(kv.split("=", 1) for kv in args.child_env)
    port, tick_log = free_port(), out_dir / f".ticks_{os.getpid()}.log"
    server_log = out_dir / f".server_{os.getpid()}.log"
    t_run0 = time.time()
    with open(server_log, "w") as slog:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve", "--port", str(port),
                                  "--tick-log", str(tick_log)], cwd=IMPL, stdout=slog, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **child_env))
    try:
        for _ in range(120):
            try:
                if get_json(port, "/_dash-layout")[0] == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise SystemExit("viewer did not start; see " + str(server_log))
        _, layout = get_json(port, "/_dash-layout")
        _, deps = get_json(port, "/_dash-dependencies")
        defaults = layout_defaults(layout, {})
        tick_s = defaults["tick.interval"] / 1000.0
        slow_s = defaults["slow-tick.interval"] / 1000.0
        tick_cbs = build_callbacks(deps, defaults, "tick.n_intervals")
        slow_cbs = build_callbacks(deps, defaults, "slow-tick.n_intervals")
        print(f"viewer pid {child.pid} on port {port}; tick {tick_s*1000:g} ms x {len(tick_cbs)} callbacks, "
              f"slow-tick {slow_s*1000:g} ms x {len(slow_cbs)} callbacks")

        sampler = Sampler(child.pid, args.sample_s)
        sampler.start()
        phases = []

        def phase(name, seconds, clients):
            sampler.phase = name
            start = time.time()
            browsers = [Browser(port, tick_cbs, slow_cbs, tick_s, slow_s, start + seconds) for _ in range(clients)]
            for b in browsers:
                b.start()
            time.sleep(seconds)
            for b in browsers:
                b.join(timeout=TIMEOUT_S * (len(tick_cbs) + len(slow_cbs)) + 5)
            end = time.time()
            phases.append({"name": name, "clients": clients, "start": start, "end": end, "browsers": browsers})
            print(f"  {name}: {end - start:.0f} s, {sum(len(b.records) for b in browsers)} requests")

        phase("idle", args.idle_s, 0)
        phase("baseline", args.baseline_s, 1)
        phase("stress", args.stress_s, args.clients)
        sampler.stop.set()
        sampler.join(2)
    finally:
        child.terminate()
        try:
            child.wait(10)
        except subprocess.TimeoutExpired:
            child.kill()
    t_run1 = time.time()

    ticks = np.array([float(x) for x in tick_log.read_text().split()]) if tick_log.exists() else np.empty(0)
    results = {"phases": {}}
    for ph in phases:
        name, t0, t1 = ph["name"], ph["start"], ph["end"]
        dur = t1 - t0
        recs = [r for b in ph["browsers"] for r in b.records]
        ok = [r for r in recs if r[5] is None]
        errs = [r for r in recs if r[5] is not None]
        per_cb = {}
        for label in sorted({r[0] for r in recs}):
            rr = [r for r in recs if r[0] == label]
            per_cb[label] = {**lat_stats([r[1] for r in rr if r[5] is None]), "responses_200": sum(r[2] == 200 for r in rr),
                             "responses_204": sum(r[2] == 204 for r in rr),
                             "mean_response_bytes": float(np.mean([r[3] for r in rr])),
                             "mean_request_bytes": float(np.mean([r[4] for r in rr]))}
        exp_per_browser = (len(tick_cbs) / tick_s + len(slow_cbs) / slow_s)
        tk = ticks[(ticks >= t0) & (ticks < t1)]
        gaps = np.diff(tk) * 1000 if len(tk) > 1 else np.empty(0)
        sm = [s for s in sampler.samples if s["phase"] == name]
        cpu = [s["cpu_pct"] for s in sm]
        rss = [s["rss_mb"] for s in sm]
        slope = slope2 = None
        if len(sm) >= 3:
            slope = float(np.polyfit([(s["t"] - sm[0]["t"]) / 60 for s in sm], rss, 1)[0])
        half = sm[len(sm) // 2:]
        if len(half) >= 3:
            slope2 = float(np.polyfit([(s["t"] - half[0]["t"]) / 60 for s in half], [s["rss_mb"] for s in half], 1)[0])
        results["phases"][name] = {
            "clients": ph["clients"], "duration_s": dur,
            "requests_total": len(recs), "requests_ok": len(ok),
            "errors": {"total": len(errs), "timeouts": sum(r[5] == "timeout" for r in errs),
                       "connection": sum(r[5] == "connection" for r in errs),
                       "http_status": sum(r[5] == "http" for r in errs)},
            "achieved_req_per_s": len(recs) / dur if dur else None,
            "expected_req_per_s": ph["clients"] * exp_per_browser,
            "tick_rounds_done": sum(b.rounds for b in ph["browsers"]),
            "tick_rounds_expected": sum(b.expected_rounds for b in ph["browsers"]),
            "late_tick_rounds": sum(b.late_rounds for b in ph["browsers"]),
            "requests_over_one_tick_period": sum(r[1] > tick_s for r in ok),
            "latency": lat_stats([r[1] for r in ok]), "per_callback": per_cb,
            "engine": {"ticks": int(len(tk)), "tick_rate_hz": len(tk) / dur if dur else None,
                       "interval_median_ms": pct(gaps, 50), "interval_p95_ms": pct(gaps, 95),
                       "interval_p99_ms": pct(gaps, 99), "interval_max_ms": float(gaps.max()) if len(gaps) else None},
            "cpu_pct": {"samples": len(cpu), "median": pct(cpu, 50), "mean": float(np.mean(cpu)) if cpu else None,
                        "max": max(cpu) if cpu else None,
                        "loadgen_median": pct([s["loadgen_cpu_pct"] for s in sm], 50)},
            "rss_mb": {"first": rss[0] if rss else None, "last": rss[-1] if rss else None,
                       "max": max(rss) if rss else None, "slope_mb_per_min": slope,
                       "slope_second_half_mb_per_min": slope2},
        }
    all_rss = [s["rss_mb"] for s in sampler.samples]
    idle_end = [s["rss_mb"] for s in sampler.samples if s["phase"] == "idle"]
    results["memory_over_run"] = {
        "rss_first_mb": all_rss[0] if all_rss else None, "rss_end_of_idle_mb": idle_end[-1] if idle_end else None,
        "rss_last_mb": all_rss[-1] if all_rss else None, "rss_peak_mb": max(all_rss) if all_rss else None,
        "change_first_to_last_mb": (all_rss[-1] - all_rss[0]) if all_rss else None,
        "change_end_of_idle_to_last_mb": (all_rss[-1] - idle_end[-1]) if all_rss and idle_end else None}
    results["server_threads"] = {"count_last": sampler.samples[-1]["threads"] if sampler.samples else None}

    # plain-language flags: facts only, nothing hidden
    flags = []
    for name, p in results["phases"].items():
        if p["cpu_pct"]["median"] is not None and p["cpu_pct"]["median"] > 100:
            flags.append(f"HIGH CPU in {name}: median {p['cpu_pct']['median']:.0f}% of one core "
                         f"(about {p['cpu_pct']['median'] / 100:.1f} cores), max {p['cpu_pct']['max']:.0f}%.")
        if p["errors"]["total"]:
            flags.append(f"{name}: {p['errors']['total']} failed requests {p['errors']}.")
        if p["late_tick_rounds"]:
            flags.append(f"{name}: {p['late_tick_rounds']} simulated-browser tick rounds were late "
                         f"(requests took longer than the {tick_s * 1000:g} ms refresh).")
        hz = p["engine"]["tick_rate_hz"]
        if hz is not None and hz < 9.0:
            flags.append(f"{name}: engine tick rate {hz:.2f} Hz is below 9 Hz (nominal 10 Hz).")
    results["flags"] = flags

    meta = {"date": run_date, "started_iso": datetime.datetime.fromtimestamp(t_run0).astimezone().isoformat(),
            "finished_iso": datetime.datetime.fromtimestamp(t_run1).astimezone().isoformat(),
            "command": "cd src/implementation && python3 ../../validation/load_test_dashboard.py "
                       f"--baseline-s {args.baseline_s:g} --stress-s {args.stress_s:g} --idle-s {args.idle_s:g} "
                       f"--clients {args.clients}" + "".join(f" --child-env {kv}" for kv in args.child_env)
                       + (f" --tag {args.tag}" if args.tag else ""),
            "mode": "mock data (MockSource default), viewer defaults (python3 radar_dash_viewer.py)",
            "child_env_overrides": child_env,
            "refresh_ms": {"tick": tick_s * 1000, "slow_tick": slow_s * 1000},
            "callbacks_per_tick": [l for l, _ in tick_cbs], "callbacks_per_slow_tick": [l for l, _ in slow_cbs],
            "git": git_info(),
            "host": {"platform": platform.platform(), "machine": platform.machine(),
                     "cpu_count_logical": os.cpu_count(), "python": platform.python_version(),
                     "psutil": psutil.__version__, "numpy": np.__version__}}
    from importlib import metadata
    for mod in ("dash", "flask", "plotly"):
        try:
            meta["host"][mod] = metadata.version(mod)
        except metadata.PackageNotFoundError:
            pass
    doc = {"meta": meta, "results": results,
           "samples": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}
                       for s in sampler.samples]}
    Path(str(stem) + ".json").write_text(json.dumps(doc, indent=1))
    Path(str(stem) + ".md").write_text(render_md(meta, results))
    for f in (tick_log, server_log):
        f.unlink(missing_ok=True)
    print("wrote", str(stem) + ".json", "and .md")
    for fl in flags:
        print("FLAG:", fl)


def fmt(v, nd=1, unit=""):
    return "n/a" if v is None else f"{v:.{nd}f}{unit}"


def render_md(meta, res):
    L = []
    L.append(f"# Dashboard load/stress test, {meta['date']}")
    L.append("")
    L.append("Generated by `validation/load_test_dashboard.py` (do not edit by hand). Mock data, one machine, "
             "no radar hardware.")
    L.append("")
    L.append(f"- Run: {meta['started_iso']} to {meta['finished_iso']}")
    L.append(f"- Command: `{meta['command']}`")
    L.append(f"- Server: {meta['mode']}")
    if meta["child_env_overrides"]:
        L.append(f"- **DIAGNOSTIC RUN: viewer started with extra environment {meta['child_env_overrides']}. "
                 "This is not the default configuration.**")
    L.append(f"- Simulated browser: every {meta['refresh_ms']['tick']:g} ms it posts "
             f"{len(meta['callbacks_per_tick'])} `tick` callbacks; every {meta['refresh_ms']['slow_tick']:g} ms "
             f"it posts {len(meta['callbacks_per_slow_tick'])} `slow-tick` callbacks (rates read from the app).")
    g = meta["git"]
    L.append(f"- Code: commit `{g['commit'][:7]}` on `{g['branch']}`; uncommitted paths at run time: "
             f"{', '.join('`' + x.strip() + '`' for x in g['uncommitted_changes']) or 'none'}")
    h = meta["host"]
    L.append(f"- Host: {h['platform']}, {h['machine']}, {h['cpu_count_logical']} logical CPUs, Python {h['python']}, "
             f"dash {h.get('dash', '?')}, flask {h.get('flask', '?')}, numpy {h['numpy']}, psutil {h['psutil']}")
    L.append("")
    L.append("## Results by phase")
    L.append("")
    names = list(res["phases"])
    L.append("| Metric | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    P = res["phases"]

    def row(label, fn):
        L.append(f"| {label} | " + " | ".join(fn(P[n]) for n in names) + " |")
    row("Simulated browsers", lambda p: str(p["clients"]))
    row("Duration (s)", lambda p: fmt(p["duration_s"], 0))
    row("Total requests", lambda p: str(p["requests_total"]))
    row("Errors (all / timeouts)", lambda p: f"{p['errors']['total']} / {p['errors']['timeouts']}")
    row("Achieved req/s", lambda p: fmt(p["achieved_req_per_s"], 1))
    row("Expected req/s (ideal)", lambda p: fmt(p["expected_req_per_s"], 1))
    row("Late tick rounds / rounds done", lambda p: f"{p['late_tick_rounds']} / {p['tick_rounds_done']}")
    row("Latency p50 (ms)", lambda p: fmt(p["latency"]["p50_ms"], 1))
    row("Latency p95 (ms)", lambda p: fmt(p["latency"]["p95_ms"], 1))
    row("Latency p99 (ms)", lambda p: fmt(p["latency"]["p99_ms"], 1))
    row("Latency max (ms)", lambda p: fmt(p["latency"]["max_ms"], 1))
    row("Engine tick rate (Hz, nominal 10)", lambda p: fmt(p["engine"]["tick_rate_hz"], 2))
    row("Engine tick interval p99 / max (ms)",
        lambda p: f"{fmt(p['engine']['interval_p99_ms'], 0)} / {fmt(p['engine']['interval_max_ms'], 0)}")
    row("Server CPU median / max (% of one core)",
        lambda p: f"{fmt(p['cpu_pct']['median'], 0)} / {fmt(p['cpu_pct']['max'], 0)}")
    row("Load generator CPU median (%)", lambda p: fmt(p["cpu_pct"]["loadgen_median"], 0))
    row("Server RSS first / last (MB)", lambda p: f"{fmt(p['rss_mb']['first'], 0)} / {fmt(p['rss_mb']['last'], 0)}")
    row("RSS slope, whole phase (MB/min)", lambda p: fmt(p["rss_mb"]["slope_mb_per_min"], 2))
    row("RSS slope, second half of phase (MB/min)", lambda p: fmt(p["rss_mb"]["slope_second_half_mb_per_min"], 2))
    L.append("")
    m = res["memory_over_run"]
    L.append("## Memory over the whole run")
    L.append("")
    L.append(f"- RSS first sample {fmt(m['rss_first_mb'], 0)} MB, end of idle {fmt(m['rss_end_of_idle_mb'], 0)} MB, "
             f"last {fmt(m['rss_last_mb'], 0)} MB, peak {fmt(m['rss_peak_mb'], 0)} MB")
    L.append(f"- Change, end of idle to last sample: {fmt(m['change_end_of_idle_to_last_mb'], 1)} MB "
             f"(first to last: {fmt(m['change_first_to_last_mb'], 1)} MB)")
    t = res["server_threads"]
    L.append(f"- Server threads at the end: {t['count_last']}")
    L.append("")
    L.append("## Per-callback latency (ms) and response size")
    L.append("")
    for n in names:
        if not P[n]["per_callback"]:
            continue
        L.append(f"**{n}**")
        L.append("")
        L.append("| Callback (first output) | n | p50 | p95 | p99 | max | 200 / 204 | mean response (kB) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for label, c in P[n]["per_callback"].items():
            L.append(f"| `{label}` | {c['n']} | {fmt(c['p50_ms'])} | {fmt(c['p95_ms'])} | {fmt(c['p99_ms'])} | "
                     f"{fmt(c['max_ms'])} | {c['responses_200']} / {c['responses_204']} | "
                     f"{c['mean_response_bytes'] / 1000:.1f} |")
        L.append("")
    L.append("## Flags (reported as measured)")
    L.append("")
    L.extend([f"- {x}" for x in res["flags"]] or ["- none"])
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.extend([
        "- Mock data on one laptop; it says nothing about live radar hardware, USB/serial load or other machines.",
        "- Simulated browsers are HTTP clients, not a real browser: no rendering, no Plotly work in the page, "
        "and callbacks inside one simulated browser run sequentially.",
        "- The load generator runs on the same machine, so it competes with the server for CPU "
        "(its own CPU is reported separately).",
        "- CPU is the percentage of one core (100% = one full core; values above 100% mean several cores).",
        "- Engine tick rate comes from a counter around `MockSource.next_frame`; the wrapper is part of this test "
        "harness only and does not change the viewer.",
        "- Short run (about 13 minutes); no multi-hour soak. A memory slope over this window is an indication, "
        "not proof of no leaks.",
        "- Not run in CI; psutil is a dev-only dependency.",
    ])
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
