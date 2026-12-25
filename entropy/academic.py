"""Inspect public experimental archives without inventing missing metadata."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np


DEFAULT = Path(__file__).resolve().parents[1] / "data" / "academic"


def tracking(path):
    result = {"repeats": {}, "rows": 0, "tracks": 0}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".dat"):
                continue
            repeat = member.split("/")[-2]
            with archive.open(member) as handle:
                reader = csv.DictReader(io.TextIOWrapper(handle), delimiter="\t")
                fields = reader.fieldnames
                required = {"trajectory", "frame", "x", "y", "converged"}
                if not fields or not required <= set(fields):
                    raise ValueError(f"{member}: missing required tracking columns")
                rows = list(reader)
            ids = {row["trajectory"] for row in rows}
            frames = np.array([int(row["frame"]) for row in rows])
            coordinates = np.array([[float(row["x"]), float(row["y"])] for row in rows])
            result["repeats"][repeat] = {
                "rows": len(rows), "tracks": len(ids), "frame_min": int(frames.min()),
                "frame_max": int(frames.max()), "coordinate_min": coordinates.min(axis=0).tolist(),
                "coordinate_max": coordinates.max(axis=0).tolist(),
                "converged_fraction": float(np.mean([int(row["converged"]) for row in rows])),
            }
            result["rows"] += len(rows)
            result["tracks"] += len(ids)
    result["columns"] = fields
    result["coordinate_units"] = "not supplied in archive; do not assume nm"
    result["frame_interval"] = "not supplied in archive"
    result["z_coordinate"] = None
    return result


def fret(path):
    result = {}
    hashes = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.startswith("Data/ebFRET outputs/") or not member.endswith("-traces.dat"):
                continue
            condition = member.split("/")[-2]
            with archive.open(member) as handle:
                content = handle.read()
            digest = hashlib.sha256(content).hexdigest()
            hashes.setdefault(digest, []).append(condition)
            data = np.loadtxt(io.BytesIO(content))
            if data.ndim != 2 or data.shape[1] != 6:
                raise ValueError(f"{member}: expected six FRET columns")
            ids, counts = np.unique(data[:, 4], return_counts=True)
            result[condition] = {
                "rows": len(data), "tracks": int(len(np.unique(data[:, 0]))),
                "fret_mean": float(np.mean(data[:, 3])),
                "fret_median": float(np.median(data[:, 3])),
                "state_fractions": {str(int(state)): float(count / len(data))
                                    for state, count in zip(ids, counts)},
            }
    return {"conditions": result, "frame_interval": "not verified for every condition; author code example is 0.25 s",
            "state_labels": "condition-specific ebFRET assignments, not universal biological labels",
            "identical_trace_files": [conditions for conditions in hashes.values() if len(conditions) > 1]}


def bcr(path, output=None, frame_ms=20.0):
    if not math.isfinite(frame_ms) or frame_ms <= 0:
        raise ValueError("frame_ms must be positive and finite")
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith("/tracks3D.csv"))
        with archive.open(member) as handle:
            reader = csv.reader(io.TextIOWrapper(handle))
            rows = [[float(value) for value in row] for row in reader if row]
    if not rows or any(len(row) != 5 or not all(math.isfinite(value) for value in row) for row in rows):
        raise ValueError("invalid BCR tracking rows")
    if any(row[3] < 0 or not row[3].is_integer() or row[4] < 1 or not row[4].is_integer() for row in rows):
        raise ValueError("invalid BCR frame or track identifiers")
    source = "Daly et al. 2023; DOI:10.5281/zenodo.8190164"
    if output:
        with open(output, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("track_id", "time_ns", "x_nm", "y_nm", "z_nm", "frame", "source"))
            for x, y, z, frame, track in rows:
                writer.writerow((f"bcr-{int(track)}", frame * frame_ms * 1_000_000,
                                 round(x * 1_000, 6), round(y * 1_000, 6), round(z * 1_000, 6),
                                 int(frame), source))
    coordinates = np.array([row[:3] for row in rows])
    return {"rows": len(rows), "tracks": len({row[4] for row in rows}),
            "coordinate_units": "micrometers from author tracking script; converted to nm if output requested",
            "coordinate_min_um": coordinates.min(axis=0).tolist(),
            "coordinate_max_um": coordinates.max(axis=0).tolist(),
            "frame_ms": frame_ms, "frame_ms_source": "author tracker3D.m default: 20 ms; supplied option overrides",
            "source": source, "output": str(output) if output else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect downloaded public tracking and FRET data.")
    parser.add_argument("kind", choices=("tracking", "fret", "bcr"))
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, help="write converted BCR 3D tracks as CSV")
    parser.add_argument("--frame-ms", type=float, default=20.0, help="BCR frame duration in ms (default: author script)")
    args = parser.parse_args(argv)
    try:
        if args.kind == "tracking":
            result = {
                "mutant": tracking(args.directory / "CCL5_Net1_mutant_trajectories.zip"),
                "wild_type": tracking(args.directory / "CCL5_Net1_trajectories.zip"),
            }
        elif args.kind == "fret":
            result = fret(args.directory / "MreC_MreD_smFRET.zip")
        else:
            result = bcr(args.directory / "BCR_3D_tracking.zip", args.output, args.frame_ms)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
