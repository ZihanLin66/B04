"""Theoretical B-track bearings and station-pair arrival-time differences."""

from collections.abc import Mapping
from itertools import combinations

import numpy as np
import pandas as pd


def _sincosd(degrees):
    # Reduce to the nearest quadrant so cardinal directions are exact.
    with np.errstate(invalid="ignore"):
        reduced = np.remainder(degrees, 360.0)
    quadrant = np.floor((reduced + 45.0) / 90.0)
    offset = np.deg2rad(reduced - 90.0 * quadrant)
    sin_offset = np.sin(offset)
    cos_offset = np.cos(offset)
    swap = (quadrant == 1) | (quadrant == 3)
    sine = np.where(swap, cos_offset, sin_offset)
    cosine = np.where(swap, sin_offset, cos_offset)
    sine = np.where((quadrant == 2) | (quadrant == 3), -sine, sine)
    cosine = np.where((quadrant == 1) | (quadrant == 2), -cosine, cosine)
    return sine, cosine


def wgs84_ecef(lat_deg, lon_deg, height_m):
    """Return WGS84 ECEF coordinates and local east and north unit vectors."""
    lat, lon, height = np.broadcast_arrays(
        np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float), np.asarray(height_m, dtype=float)
    )
    sin_lat, cos_lat = _sincosd(lat.ravel(order="F"))
    sin_lon, cos_lon = _sincosd(lon.ravel(order="F"))
    height = height.ravel(order="F")
    semi_major_axis = 6378137.0
    eccentricity_squared = 6.6943799901413165e-3
    curvature = semi_major_axis / np.sqrt(1.0 - eccentricity_squared * sin_lat**2)
    xyz = np.column_stack((
        (curvature + height) * cos_lat * cos_lon,
        (curvature + height) * cos_lat * sin_lon,
        (curvature * (1.0 - eccentricity_squared) + height) * sin_lat,
    ))
    east = np.column_stack((-sin_lon, cos_lon, np.zeros_like(sin_lat)))
    north = np.column_stack((-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat))
    return xyz, east, north


def _build_b_knots(b, max_gap):
    points = b["points"]
    point_indices = points["b_index"].to_numpy()
    times = points["time_sec"].to_numpy(dtype=float)
    ecef, _, _ = wgs84_ecef(points["lat_deg"], points["lon_deg"], points["height_m"])

    knots = []
    for b_index, track in enumerate(b["tracks"].itertuples(index=False), start=1):
        selected = point_indices == b_index
        track_times = times[selected]
        _, first_occurrences = np.unique(track_times, return_index=True)
        first_occurrences.sort()
        unique_times = track_times[first_occurrences]
        knots.append({
            "b_index": np.int32(b_index),
            "scenario_id": track.scenario_id,
            "track_id": np.int32(track.track_id),
            "t": unique_times,
            "xyz": ecef[selected][first_occurrences],
            "validSeg": np.diff(unique_times) <= max_gap,
            "tMin": np.min(unique_times) if unique_times.size else np.empty(0),
            "tMax": np.max(unique_times) if unique_times.size else np.empty(0),
        })
    return knots


def eval_b_track_ecef(knot, query_time_sec):
    """Evaluate ECEF at query times using the track's valid segments."""
    query = np.asarray(query_time_sec, dtype=float).ravel(order="F")
    xyz = np.full((query.size, 3), np.nan)
    valid = np.zeros(query.size, dtype=bool)
    times = knot["t"]
    if not times.size or not query.size:
        return xyz, valid
    if times.size == 1:
        valid = np.abs(query - times[0]) <= 0.5
        xyz[valid] = knot["xyz"][0]
        return xyz, valid

    first_time, last_time = knot["tMin"], knot["tMax"]
    in_span = np.flatnonzero((query >= first_time - 1e-6) & (query <= last_time + 1e-6))
    within_bounds = np.clip(query[in_span], first_time, last_time)
    # MATLAB discretize uses left-closed bins and includes the final right edge.
    segment = np.searchsorted(times, within_bounds, side="right") - 1
    segment = np.minimum(segment, times.size - 2)
    valid_segment = knot["validSeg"][segment]
    segment = segment[valid_segment]
    rows = in_span[valid_segment]
    segment_length = np.maximum(np.finfo(float).eps, times[segment + 1] - times[segment])
    fraction = ((within_bounds[valid_segment] - times[segment]) / segment_length)[:, None]
    xyz[rows] = knot["xyz"][segment] * (1.0 - fraction) + knot["xyz"][segment + 1] * fraction
    valid[rows] = True
    return xyz, valid


def _station_geometry(second, latitude, longitude, height, grid, airborne_height):
    order = np.argsort(second, kind="stable")
    sorted_seconds = second[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_seconds)) + 1]
    ends = np.r_[starts[1:], sorted_seconds.size]
    observed_seconds = sorted_seconds[starts]
    coordinates = (latitude[order], longitude[order], height[order])
    means = np.column_stack([
        [column[start:end].mean() for start, end in zip(starts, ends)]
        for column in coordinates
    ])

    if observed_seconds.size == 1:
        grid_coordinates = np.repeat(means, grid.size, axis=0)
    else:
        # Use the first and last observed segments when extrapolating.
        observed_seconds = observed_seconds.astype(float)
        left = np.searchsorted(observed_seconds, grid, side="right") - 1
        left = np.clip(left, 0, observed_seconds.size - 2)
        offset = (grid - observed_seconds[left])[:, None]
        interval = (observed_seconds[left + 1] - observed_seconds[left])[:, None]
        grid_coordinates = means[left] + offset * ((means[left + 1] - means[left]) / interval)
        in_grid = observed_seconds.astype(np.intp) - int(grid[0])
        grid_coordinates[in_grid] = means

    xyz, east, north = wgs84_ecef(*grid_coordinates.T)
    median_height = np.median(height)
    return {
        "secGrid": grid,
        "tCenter": grid + 0.5,
        "ecef": xyz,
        "east": east,
        "north": north,
        "medianHeightM": median_height,
        "isAirborne": bool(median_height >= airborne_height),
    }


def _distance(delta):
    return np.sqrt(np.sum(delta**2, axis=1))


def _bearing_and_range(delta, east, north):
    distance = _distance(delta)
    accepted = distance >= 1.0
    east_component = np.sum(delta[accepted] * east[accepted], axis=1)
    north_component = np.sum(delta[accepted] * north[accepted], axis=1)
    azimuth = np.mod(np.rad2deg(np.arctan2(east_component, north_component)), 360.0)
    return accepted, azimuth, distance[accepted]


def _eval_pulse_bearing_to_b(a, knots, pulse_indices, b_index):
    if not 1 <= b_index <= len(knots):
        raise IndexError("b_index must be a one-based track row index")
    knot = knots[b_index - 1]
    pulse_rows = np.asarray(pulse_indices, dtype=np.intp).ravel(order="F") - 1
    toa = np.asarray(a["toa_us"]).ravel(order="F")
    if np.any((pulse_rows < 0) | (pulse_rows >= toa.size)):
        raise IndexError("pulse indices must be one-based A row indices")

    track_xyz, track_valid = eval_b_track_ecef(knot, toa[pulse_rows] / 1e6)
    azimuth = np.full(pulse_rows.size, np.nan)
    distance = np.full(pulse_rows.size, np.nan)
    rows = np.flatnonzero(track_valid)
    if rows.size:
        pulses = pulse_rows[rows]
        station_xyz, east, north = wgs84_ecef(
            np.asarray(a["sensor_lat_deg"]).ravel(order="F")[pulses],
            np.asarray(a["sensor_lon_deg"]).ravel(order="F")[pulses],
            np.asarray(a["sensor_height_m"]).ravel(order="F")[pulses],
        )
        accepted, bearings, ranges = _bearing_and_range(track_xyz[rows] - station_xyz, east, north)
        azimuth[rows[accepted]] = bearings
        distance[rows[accepted]] = ranges
    return azimuth, distance, np.isfinite(azimuth)


def stage3(a: Mapping, b: Mapping, options: Mapping | None = None):
    """Build Stage 3 from observable A pulses and B track points.

    The returned evalPulseBearingToB callback accepts one-based pulse row and
    B track indices. bKnots is a list in B track table order.
    """
    options = {} if options is None else options
    light_speed = float(options.get("lightSpeedMps", 299792458.0)) / 1e6
    airborne_height = float(options.get("airborneHeightM", 100.0))
    knots = _build_b_knots(b, float(options.get("maxBGapSec", 3.01)))
    scenario_codes = np.asarray(a["scenarioCode"]).ravel(order="F")
    platform_ids = np.asarray(a["platform_id"], dtype=np.int32).ravel(order="F")
    seconds = np.asarray(a["second"], dtype=np.int32).ravel(order="F")
    latitudes = np.asarray(a["sensor_lat_deg"], dtype=float).ravel(order="F")
    longitudes = np.asarray(a["sensor_lon_deg"], dtype=float).ravel(order="F")
    heights = np.asarray(a["sensor_height_m"], dtype=float).ravel(order="F")
    station_models = {}
    doa_rows = []
    tdoa_rows = []

    for scenario_code, scenario in enumerate(np.asarray(a["scenarios"]).ravel(order="F"), start=1):
        in_scenario = scenario_codes == scenario_code
        if not in_scenario.any():
            continue
        scenario_seconds = seconds[in_scenario]
        grid = np.arange(scenario_seconds.min(), float(scenario_seconds.max()) + 1.0)
        centers = grid + 0.5
        stations = np.unique(platform_ids[in_scenario])
        active = np.zeros((stations.size, grid.size), dtype=bool)
        models = []
        for station_index, station in enumerate(stations):
            selected = in_scenario & (platform_ids == station)
            observed = seconds[selected]
            active[station_index, observed.astype(np.intp) - int(grid[0])] = True
            model = _station_geometry(
                observed, latitudes[selected], longitudes[selected], heights[selected], grid, airborne_height
            )
            station_models[f"{scenario}_{station}"] = model
            models.append(model)

        scenario_tracks = [knot for knot in knots if knot["scenario_id"] == scenario]
        if not scenario_tracks:
            continue
        slant_range = np.full((len(scenario_tracks), stations.size, grid.size), np.nan)
        for track_index, knot in enumerate(scenario_tracks):
            track_xyz, valid_time = eval_b_track_ecef(knot, centers)
            rows = np.flatnonzero(valid_time)
            if not rows.size:
                continue
            for station_index, (station, model) in enumerate(zip(stations, models)):
                delta = track_xyz[rows] - model["ecef"][rows]
                accepted, azimuth, distance = _bearing_and_range(delta, model["east"][rows], model["north"][rows])
                valid_rows = rows[accepted]
                if not valid_rows.size:
                    continue
                slant_range[track_index, station_index, valid_rows] = distance
                doa_rows.append(pd.DataFrame({
                    "scenario_id": scenario,
                    "b_index": np.full(valid_rows.size, knot["b_index"], dtype=np.int32),
                    "b_track_id": np.full(valid_rows.size, knot["track_id"], dtype=np.int32),
                    "platform_id": np.full(valid_rows.size, station, dtype=np.int32),
                    "second": grid[valid_rows].astype(np.int32),
                    "theo_doa_deg": azimuth,
                    "slant_range_m": distance,
                    "station_has_pulses": active[station_index, valid_rows],
                }))

        for first, second in combinations(range(stations.size), 2):
            baseline = _distance(models[second]["ecef"] - models[first]["ecef"]) / light_speed
            for track_index, knot in enumerate(scenario_tracks):
                range_a = slant_range[track_index, first]
                range_b = slant_range[track_index, second]
                rows = np.flatnonzero(np.isfinite(range_a) & np.isfinite(range_b))
                if not rows.size:
                    continue
                tdoa_rows.append(pd.DataFrame({
                    "scenario_id": scenario,
                    "b_index": np.full(rows.size, knot["b_index"], dtype=np.int32),
                    "b_track_id": np.full(rows.size, knot["track_id"], dtype=np.int32),
                    "station_a": np.full(rows.size, stations[first], dtype=np.int32),
                    "station_b": np.full(rows.size, stations[second], dtype=np.int32),
                    "second": grid[rows].astype(np.int32),
                    "theo_tdoa_us": (range_b[rows] - range_a[rows]) / light_speed,
                    "baseline_bound_us": baseline[rows],
                    "both_stations_active": active[first, rows] & active[second, rows],
                }))

    def eval_pulse_bearing(pulse_indices, b_index):
        return _eval_pulse_bearing_to_b(a, knots, pulse_indices, b_index)

    return {
        "bKnots": knots,
        "stationModels": station_models,
        "doaGrid": pd.concat(doa_rows, ignore_index=True) if doa_rows else pd.DataFrame(),
        "tdoaPairsGrid": pd.concat(tdoa_rows, ignore_index=True) if tdoa_rows else pd.DataFrame(),
        "lightSpeedMPerUs": light_speed,
        "evalBTrackEcef": eval_b_track_ecef,
        "evalPulseBearingToB": eval_pulse_bearing,
    }
