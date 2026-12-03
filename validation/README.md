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