"""
Hardware-independent regression tests for radar mapping.

These tests validate core radar software functionality using
simulated point data without requiring physical radar sensors.

Run manually using:
    python -m pytest validation/ -v
"""

from pathlib import Path
import sys

import numpy as np

# Import the existing radar implementation
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]
        / "src" / "implementation")
)

from radar_core import (
    filter_points,
    pose_to_T,
    apply_T,
    world_to_sensor,
    MultiVoxelMap,
)


# Test 1: Radar range boundaries
def test_filter_points_range_boundaries():
    points = np.array([
        [0.0, 0.4, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [0.0, 3.1, 0.0, 0.0],
    ])

    xyz, keep = filter_points(
        points,
        None,
        min_range=0.5,
        max_range=3.0,
        min_snr=0.0
    )

    # Verify points within the range are accepted
    np.testing.assert_array_equal(
        keep, [False, True, True, False]
    )


# Test 2: Missing SNR data
def test_filter_points_without_snr():
    points = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
    ])

    xyz, keep = filter_points(
        points,
        None,
        min_range=0.5,
        max_range=3.0,
        min_snr=8.0
    )

    # Range filtering should work without SNR
    np.testing.assert_array_equal(
        keep, [True, True, False]
    )


# Test 3: Sensor-to-world coordinate transformation
def test_sensor_to_world_transformation():
    # Simulated sensor position and orientation
    T = pose_to_T(1.0, 2.0, 3.0, yaw=90.0)

    # Point one meter in front of the sensor
    point = np.array([[0.0, 1.0, 0.0]])

    result = apply_T(T, point)

    # Verify the expected world coordinates
    np.testing.assert_allclose(
        result,
        [[0.0, 2.0, 3.0]],
        atol=1e-6
    )


# Test 4: Coordinate transformation round trip
def test_coordinate_transformation_round_trip():
    T = pose_to_T(
        1.0, 2.0, 3.0,
        yaw=45.0,
        pitch=20.0,
        roll=10.0
    )

    original = np.array([[1.0, 2.0, 0.5]])

    # Convert sensor coordinates to world coordinates
    world = apply_T(T, original)

    # Convert world coordinates back to sensor coordinates
    recovered = world_to_sensor(T, world)

    # Verify the original coordinates are recovered
    np.testing.assert_allclose(
        recovered, original, atol=1e-6
    )


# Test 5: Prevent duplicate voxel counting
def test_voxel_map_does_not_double_count():
    voxel_map = MultiVoxelMap(
        voxel=0.5,
        n_sensors=1
    )

    # Three points within the same voxel
    points = np.array([
        [0.1, 0.1, 0.1],
        [0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3],
    ])

    voxel_map.add(points, sensor_idx=0)

    # The voxel should only receive one hit
    assert voxel_map.hits == {(0, 0, 0): [1]}


# Test 6: Reset voxel map
def test_voxel_map_clear():
    voxel_map = MultiVoxelMap(
        voxel=0.5,
        n_sensors=1
    )

    point = np.array([[0.1, 0.1, 0.1]])

    # Populate the map
    voxel_map.add(point, sensor_idx=0)
    voxel_map.add(point, sensor_idx=0)

    positions, owners = voxel_map.occupied(min_hits=2)

    # Verify the map contains an occupied voxel
    assert len(positions) == 1

    # Clear the map
    voxel_map.clear()

    positions, owners = voxel_map.occupied(min_hits=2)

    # Verify all mapping data has been removed
    assert positions.shape == (0, 3)
    assert owners.size == 0
    assert len(voxel_map.hits) == 0