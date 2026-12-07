# Radar Functionality Tests

These tests are used to verify the basic functionality of the radar
mapping software without needing the physical radar sensors.
Simulated radar data is used as input to the existing functions
and compared against expected outputs.

## Running the Tests

Install the required dependencies from the root directory:

```bash
python -m pip install -r requirements-ci.txt
```

Run the validation tests:

```bash
python -m pytest validation/ -v
```

## What is Tested

- Minimum and maximum range filtering
- Range filtering without SNR data
- Sensor-to-world coordinate transformation
- World-to-sensor coordinate transformation
- Duplicate points within the same voxel
- Clearing the voxel map

These tests are intended to be run manually after changes are made
to the codebase to check for any regressions. They are separate
from the existing automated tests and do not require changes to
the hardware or sensor configurations.

## Evidence scripts (not pytest tests, not run in CI)

These two scripts produce the report evidence in `validation/results/`.
They need `numpy` and `psutil` (`python -m pip install psutil`; psutil is a
dev-only dependency).

Dashboard load/stress test (mock data, about 13 minutes, no hardware). It runs
the real viewer in a child process, simulates browsers over HTTP, and records
latency, errors, engine tick rate, CPU and memory:

```bash
cd src/implementation
python3 ../../validation/load_test_dashboard.py --baseline-s 600 --stress-s 120 --idle-s 60 --clients 8
```

Hardware evidence summary. It reads the local, git-ignored recordings in
`src/implementation/data/` and writes a small summary (no raw data, names or
ports). It only works on the machine that recorded the sessions:

```bash
python3 validation/summarize_hardware_sessions.py
```