"""Held-out tracking validation and a synthetic directional-crowding benchmark."""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.stats import t

from .model import minimum_image
from .tensor3d import TensorParameters, local_mobility


def benchmark(samples=20_000, seed=42, strength=0.5):
    if samples < 2 or seed < 0 or not 0 < strength < 1:
        raise ValueError("benchmark requires samples >= 2, seed >= 0 and 0 < strength < 1")
    p = TensorParameters(vhhs=1, box=30, crowding_radius=6, crowding_drag=0,
                         tensor_mobility=strength)
    position = np.array([[10.0, 10.0, 10.0]])
    obstacles = np.array([[13.5, 10.0, 10.0]])
    dt = 0.001
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(samples, 3))
    results = {}
    for mode in ("off", "scalar", "anisotropic"):
        condition = replace(p, tensor_coupling=mode)
        root, _ = local_mobility(position, obstacles, condition)
        expected = p.diffusion * (root[0] @ root[0].T)
        displacement = np.sqrt(2 * dt * p.diffusion) * noise
        displacement = displacement @ root[0].T
        empirical = displacement.T @ displacement / (2 * dt * samples)
        results[mode] = {"expected": expected.tolist(), "empirical": empirical.tolist(),
                         "axis_diffusion": np.diag(empirical).tolist()}
    difference = np.array(results["anisotropic"]["expected"]) - np.array(results["scalar"]["expected"])
    return {"kind": "synthetic", "samples": samples, "seed": seed, "dt_ns": dt,
            "tensor_mobility": strength, "obstacle_distance_nm": 3.5, "modes": results,
            "anisotropic_minus_scalar_expected": difference.tolist(),
            "anisotropic_minus_scalar_empirical": (
                np.array(results["anisotropic"]["empirical"]) - np.array(results["scalar"]["empirical"])).tolist(),
            "note": "Fixed geometry and matched noise; this tests a directional effect, not cellular validity."}


def read_csv(path, fields):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(fields) <= set(reader.fieldnames):
            raise ValueError(f"{path}: required CSV columns: {', '.join(fields)}")
        rows = []
        for line, row in enumerate(reader, 2):
            try:
                values = [float(row[name]) for name in fields]
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: nonnumeric data") from error
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{path}:{line}: nonfinite data")
            rows.append((line, values))
    return rows


def read_tracks(path, sources=None):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = ("time_ns", "x_nm", "y_nm", "z_nm")
        if reader.fieldnames is None or not {"track_id", *fields} <= set(reader.fieldnames):
            raise ValueError(f"{path}: required CSV columns: track_id, time_ns, x_nm, y_nm, z_nm")
        tracks = {}
        for line, row in enumerate(reader, 2):
            try:
                values = [float(row[name]) for name in fields]
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: nonnumeric data") from error
            if not row["track_id"] or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{path}:{line}: empty track_id or nonfinite data")
            tracks.setdefault(row["track_id"], []).append((line, values))
            if sources is not None:
                sources.add(row.get("source") or "unspecified")
    if not tracks:
        raise ValueError("track CSV contains no data")
    return tracks


def transitions(tracks, box, periodic=True):
    result = {}
    for track, rows in tracks.items():
        ordered = sorted(rows, key=lambda entry: entry[1][0])
        intervals = []
        for (line0, before), (line1, after) in zip(ordered, ordered[1:]):
            dt = after[0] - before[0]
            if dt <= 0:
                raise ValueError(f"track {track}: duplicate time at CSV line {line1}")
            if periodic and not all(0 <= value < box for value in before[1:] + after[1:]):
                raise ValueError(f"track {track}: position outside [0, {box}) at CSV lines {line0}, {line1}")
            displacement = np.array(after[1:]) - before[1:]
            if periodic:
                displacement = minimum_image(displacement, box)
            intervals.append((np.array(before[1:]), displacement, dt))
        if intervals:
            result[track] = intervals
    if not result:
        raise ValueError("tracks contain no consecutive observations")
    return result


def split_tracks(tracks, fraction, seed):
    if not 0 < fraction < 1 or seed < 0:
        raise ValueError("holdout fraction must be in (0,1) and seed nonnegative")
    ids = sorted(tracks)
    if len(ids) < 2:
        raise ValueError("held-out validation needs at least two tracks with transitions")
    rng = np.random.default_rng(seed)
    held = set(rng.permutation(ids)[:min(len(ids) - 1, max(1, round(len(ids) * fraction)))].tolist())
    return ({key: value for key, value in tracks.items() if key not in held},
            {key: value for key, value in tracks.items() if key in held})


def summaries(intervals, mode, p, obstacles):
    observed = np.zeros((3, 3))
    predicted = np.zeros((3, 3))
    count = 0
    xy = xx = 0.0
    for track in intervals.values():
        for position, displacement, dt in track:
            condition = replace(p, tensor_coupling=mode)
            root, _ = local_mobility(position[None, :], obstacles, condition)
            factor = root[0] @ root[0].T
            empirical = np.outer(displacement, displacement) / (2 * dt)
            observed += empirical
            predicted += factor
            xy += np.trace(factor) * np.trace(empirical)
            xx += np.trace(factor) ** 2
            count += 1
    if not count:
        raise ValueError("no tracking intervals in one split")
    return observed / count, predicted / count, xy / xx if xx else 0.0, count


def validate(path, p, obstacle_path=None, fraction=0.3, seed=42, fit=False, periodic=True):
    sources = set()
    raw_tracks = read_tracks(path, sources)
    tracks = transitions(raw_tracks, p.box, periodic)
    training, heldout = split_tracks(tracks, fraction, seed)
    obstacles = np.empty((0, 3))
    if obstacle_path:
        if not periodic:
            raise ValueError("obstacle-aware validation currently requires periodic mode")
        rows = read_csv(obstacle_path, ("x_nm", "y_nm", "z_nm"))
        obstacles = np.array([values for _, values in rows]).reshape(-1, 3)
        if len(obstacles) and not np.all((obstacles >= 0) & (obstacles < p.box)):
            raise ValueError("obstacle positions must be in [0, box)")
    modes = ("off", "scalar", "anisotropic") if len(obstacles) and p.tensor_mobility else ("off",)
    results = {}
    for mode in modes:
        train_obs, train_pred, fitted, train_count = summaries(training, mode, p, obstacles)
        test_obs, test_pred, _, test_count = summaries(heldout, mode, p, obstacles)
        diffusion = fitted if fit else p.diffusion
        prediction = diffusion * test_pred
        error = test_obs - prediction
        directional_gap = float(prediction[0, 0] - (prediction[1, 1] + prediction[2, 2]) / 2)
        results[mode] = {
            "diffusion_nm2_per_ns": diffusion, "training_intervals": train_count,
            "heldout_intervals": test_count, "training_observed": train_obs.tolist(),
            "training_predicted_unit_diffusion": train_pred.tolist(),
            "heldout_observed": test_obs.tolist(), "heldout_predicted": prediction.tolist(),
            "heldout_component_rmse": float(np.sqrt(np.mean(error ** 2))),
            "heldout_trace_rmse": abs(float(np.trace(error))),
            "heldout_directional_gap": directional_gap,
        }
    return {"kind": "tracking_validation", "training_tracks": len(training), "heldout_tracks": len(heldout),
            "heldout_track_ids": sorted(heldout), "fit_diffusion": fit, "modes": results,
            "tracks_without_transitions": len(raw_tracks) - len(tracks),
            "data_sources": sorted(sources),
            "periodic": periodic,
            "heldout_observed_directional_gap": float(test_obs[0, 0] - (test_obs[1, 1] + test_obs[2, 2]) / 2),
            "note": "Tracks are split, not adjacent intervals. This reports empirical covariance and model "
                    "predictions; it does not establish biological validity or account for localization error."}


def synthetic_tracks(output, crowders_output, tracks=40, steps=20, dt=0.01, box=60.0,
                     seed=42, strength=0.5, overwrite=False, obstacle_distance=3.75):
    if tracks < 2 or steps < 1 or seed < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("synthetic tracks require tracks >= 2, steps >= 1, dt > 0 and seed >= 0")
    if not 0 < strength < 1 or not math.isfinite(box) or box <= 20:
        raise ValueError("synthetic tracks require 0 < strength < 1 and box > 20")
    if not math.isfinite(obstacle_distance) or not 3.5 <= obstacle_distance < 6:
        raise ValueError("synthetic obstacle distance must be in [3.5, 6)")
    paths = [Path(output), Path(crowders_output)]
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError("tracking and obstacle outputs must be different paths")
    if not overwrite and any(path.exists() for path in paths):
        raise ValueError("output already exists; choose another path or use --overwrite")
    p = TensorParameters(vhhs=1, box=box, diffusion=0.12, crowding_radius=6, crowding_drag=0,
                         tensor_coupling="anisotropic", tensor_mobility=strength)
    obstacles = np.array([[10.0 + obstacle_distance, 10.0, 10.0]])
    rng = np.random.default_rng(seed)
    with paths[0].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("track_id", "time_ns", "x_nm", "y_nm", "z_nm", "source"))
        for track in range(tracks):
            position = np.array([[10.0 + rng.uniform(-0.25, 0.0), 10.0, 10.0]])
            for step in range(steps + 1):
                writer.writerow((f"synthetic-{track}", f"{step * dt:.8g}",
                                 *(f"{value:.8g}" for value in position[0]), "synthetic"))
                if step == steps:
                    break
                root, drift = local_mobility(position, obstacles, p)
                position += drift * dt + np.sqrt(2 * p.diffusion * dt) * (rng.normal(size=(1, 3)) @ root[0].T)
                position %= box
    with paths[1].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("x_nm", "y_nm", "z_nm", "source"))
        writer.writerow((*obstacles[0], "synthetic"))
    return {"kind": "synthetic_tracking_data", "tracks": tracks, "steps": steps, "dt_ns": dt,
            "box_nm": box, "seed": seed, "tensor_mobility": strength, "output": str(paths[0]),
            "crowders_output": str(paths[1]), "source": "synthetic", "obstacle_distance_nm": obstacle_distance}


def interval_summary(values):
    values = np.array(values, dtype=float)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    ci = None
    if sd is not None:
        margin = float(t.ppf(0.975, len(values) - 1)) * sd / math.sqrt(len(values))
        ci = [mean - margin, mean + margin]
    return {"n": len(values), "mean": mean, "sd": sd, "ci95": ci}


def replicate(seeds=(42, 43, 44, 45, 46), tracks=100, steps=50, strength=0.8,
              obstacle_distance=3.5):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("replication seeds must be distinct and nonnegative")
    p = TensorParameters(box=60, crowding_radius=6, crowding_drag=0, tensor_mobility=strength)
    raw = {}
    with tempfile.TemporaryDirectory() as tmp:
        track_path = Path(tmp) / "tracks.csv"
        obstacle_path = Path(tmp) / "crowders.csv"
        for seed in seeds:
            synthetic_tracks(track_path, obstacle_path, tracks=tracks, steps=steps, seed=seed,
                             strength=strength, overwrite=True, obstacle_distance=obstacle_distance)
            result = validate(track_path, p, obstacle_path, fraction=0.3, seed=seed, fit=True)
            raw[seed] = {
                "observed_directional_gap": result["heldout_observed_directional_gap"],
                "rmse": {key: value["heldout_component_rmse"] for key, value in result["modes"].items()},
                "directional_gap": {key: value["heldout_directional_gap"] for key, value in result["modes"].items()},
            }
    return {
        "kind": "synthetic_replication", "seeds": list(seeds), "tracks_per_seed": tracks, "steps": steps,
        "tensor_mobility": strength, "obstacle_distance_nm": obstacle_distance, "raw": raw,
        "observed_directional_gap": interval_summary([row["observed_directional_gap"] for row in raw.values()]),
        "anisotropic_minus_scalar_rmse": interval_summary([
            row["rmse"]["anisotropic"] - row["rmse"]["scalar"] for row in raw.values()]),
        "anisotropic_minus_scalar_directional_gap": interval_summary([
            row["directional_gap"]["anisotropic"] - row["directional_gap"]["scalar"] for row in raw.values()]),
        "note": "Synthetic tracks generated from the anisotropic model; this is a recovery test, not independent evidence.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic tensor benchmark and held-out 3D tracking validation.")
    sub = parser.add_subparsers(dest="command", required=True)
    synthetic = sub.add_parser("benchmark", help="compare fixed-obstacle diffusion directions with matched noise")
    synthetic.add_argument("--samples", type=int, default=20_000)
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--tensor-mobility", type=float, default=0.5)
    tracks = sub.add_parser("tracks", help="score held-out tracking data against off/scalar/anisotropic models")
    tracks.add_argument("csv")
    tracks.add_argument("--crowders", help="optional fixed obstacle CSV: x_nm,y_nm,z_nm")
    tracks.add_argument("--box", type=float, default=100.0)
    tracks.add_argument("--holdout-fraction", type=float, default=0.3)
    tracks.add_argument("--seed", type=int, default=42)
    tracks.add_argument("--diffusion", type=float, default=0.12)
    tracks.add_argument("--fit-diffusion", action="store_true", help="fit a common scalar D on training tracks only")
    tracks.add_argument("--tensor-mobility", type=float, default=0.5)
    tracks.add_argument("--crowding-radius", type=float, default=4.0)
    tracks.add_argument("--nonperiodic", action="store_true",
                        help="use raw coordinate displacements and allow negative positions; no obstacle file")
    generation = sub.add_parser("synthetic-tracks", help="generate labeled synthetic tracking and obstacle CSVs")
    generation.add_argument("--output", default="tracks.csv")
    generation.add_argument("--crowders-output", default="crowders.csv")
    generation.add_argument("--tracks", type=int, default=40)
    generation.add_argument("--steps", type=int, default=20)
    generation.add_argument("--dt", type=float, default=0.01)
    generation.add_argument("--box", type=float, default=60.0)
    generation.add_argument("--seed", type=int, default=42)
    generation.add_argument("--tensor-mobility", type=float, default=0.5)
    generation.add_argument("--obstacle-distance", type=float, default=3.75)
    generation.add_argument("--overwrite", action="store_true", help="replace existing generated files")
    replication = sub.add_parser("replicate", help="repeat held-out synthetic tracking recovery across seeds")
    replication.add_argument("--seeds", default="42,43,44,45,46")
    replication.add_argument("--tracks", type=int, default=100)
    replication.add_argument("--steps", type=int, default=50)
    replication.add_argument("--tensor-mobility", type=float, default=0.8)
    replication.add_argument("--obstacle-distance", type=float, default=3.5)
    args = parser.parse_args(argv)
    try:
        if args.command == "benchmark":
            result = benchmark(args.samples, args.seed, args.tensor_mobility)
        elif args.command == "synthetic-tracks":
            result = synthetic_tracks(args.output, args.crowders_output, args.tracks, args.steps, args.dt,
                                      args.box, args.seed, args.tensor_mobility, args.overwrite,
                                      args.obstacle_distance)
        elif args.command == "replicate":
            try:
                seeds = [int(seed) for seed in args.seeds.split(",")]
            except ValueError as error:
                raise ValueError("seeds must be comma-separated integers") from error
            result = replicate(seeds, args.tracks, args.steps, args.tensor_mobility, args.obstacle_distance)
        else:
            p = TensorParameters(box=args.box, diffusion=args.diffusion, tensor_mobility=args.tensor_mobility,
                                 crowding_radius=args.crowding_radius, crowding_drag=0)
            result = validate(args.csv, p, args.crowders, args.holdout_fraction, args.seed, args.fit_diffusion,
                              not args.nonperiodic)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
