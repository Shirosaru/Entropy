"""Paired 3D model controls for charge and receptor accessibility."""

import argparse
from dataclasses import replace
import json
import math
import statistics
import sys

from scipy.stats import t

from .tensor3d import TensorParameters, run


METRICS = ("occupancy", "mean_contact_count", "mean_near_receptor_count",
           "radial_displacement_nm", "mean_min_receptor_distance_nm",
           "receptor_preferred_shell_clear_fraction", "mean_local_mobility_fraction")
BOUNDED_METRICS = {"occupancy", "receptor_preferred_shell_clear_fraction"}


def parse_seeds(value):
    try:
        seeds = [int(seed) for seed in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must be nonnegative and unique")
    return seeds


def parser():
    result = argparse.ArgumentParser(description="Paired 3D controls for charge and receptor access.")
    result.add_argument("--seeds", type=parse_seeds, default="42,43,44,45,46",
                        help="comma-separated seeds (default: 42,43,44,45,46)")
    result.add_argument("--tensor-control", action="store_true",
                        help="compare off/scalar/anisotropic fixed-obstacle mobility at fixed charge and clearance")
    options = {
        "vhhs": 2_000, "crowders": 500, "box": 60.0, "steps": 5_000, "dt": 0.01,
        "sample_every": 10, "receptor_clearance": 6.0, "receptor_charge": 2.0,
        "ionic_strength": 0.15, "hydrophobic": 6.0, "flow_speed": 0.0,
        "crowding_drag": 1.0, "guidance_radius": 0.0, "tensor_mobility": 0.0,
    }
    for name, default in options.items():
        result.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    return result


def metrics(stats):
    result = {name: stats[name] for name in METRICS}
    for charge, value in stats["radial_displacement_nm_by_charge"].items():
        result[f"radial_charge_{charge:g}"] = value
    return result


def summarize(values, bounds=None):
    available = [value for value in values if value is not None and math.isfinite(value)]
    if not available:
        return {"n": 0, "mean": None, "sd": None, "ci95": None}
    mean = statistics.mean(available)
    sd = statistics.stdev(available) if len(available) > 1 else None
    ci = None
    if sd is not None:
        margin = float(t.ppf(0.975, len(available) - 1)) * sd / math.sqrt(len(available))
        ci = [mean - margin, mean + margin]
        if bounds is not None:
            ci = [max(bounds[0], ci[0]), min(bounds[1], ci[1])]
    return {"n": len(available), "mean": mean, "sd": sd, "ci95": ci}


def compare(p, seeds, tensor_control=False):
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonnegative and unique")
    if tensor_control:
        if p.tensor_mobility <= 0:
            raise ValueError("--tensor-control requires positive --tensor-mobility")
        conditions = {mode: replace(p, tensor_coupling=mode) for mode in ("off", "scalar", "anisotropic")}
    else:
        conditions = {"charge_off": replace(p, receptor_charge=0)}
        if p.receptor_charge != 0:
            conditions["charge_on"] = p
    if not tensor_control and p.receptor_clearance > 0:
        conditions = {f"{name}_clearance_off": replace(condition, receptor_clearance=0)
                      for name, condition in conditions.items()} | {
                          f"{name}_clearance_on": condition for name, condition in conditions.items()}
    raw = {}
    for seed in seeds:
        raw[seed] = {}
        for name, condition in conditions.items():
            _, stats, _ = run(replace(condition, seed=seed))
            raw[seed][name] = metrics(stats)
    names = list(next(iter(raw.values())).values())[0].keys()
    summaries = {condition: {name: summarize([raw[seed][condition][name] for seed in seeds],
                                              (0, 1) if name in BOUNDED_METRICS else None)
                             for name in names}
                 for condition in conditions}
    effects = {}

    def effect(name, on, off):
        if on not in conditions or off not in conditions:
            return
        effects[name] = {}
        for metric in names:
            values = []
            for seed in seeds:
                a, b = raw[seed][on][metric], raw[seed][off][metric]
                values.append(a - b if a is not None and b is not None else None)
            effects[name][metric] = summarize(values, (-1, 1) if metric in BOUNDED_METRICS else None)

    if tensor_control:
        effect("scalar_minus_off", "scalar", "off")
        effect("anisotropic_minus_scalar", "anisotropic", "scalar")
    elif p.receptor_clearance > 0:
        effect("charge_on_minus_off_clearance_off", "charge_on_clearance_off", "charge_off_clearance_off")
        effect("charge_on_minus_off_clearance_on", "charge_on_clearance_on", "charge_off_clearance_on")
        effect("clearance_on_minus_off_charge_off", "charge_off_clearance_on", "charge_off_clearance_off")
        effect("clearance_on_minus_off_charge_on", "charge_on_clearance_on", "charge_on_clearance_off")
    else:
        effect("charge_on_minus_off", "charge_on", "charge_off")
    return {
        "seeds": seeds, "conditions": list(conditions), "receptor_charge_on": p.receptor_charge,
        "receptor_clearance_on_nm": p.receptor_clearance, "guidance_inner_radius_nm": p.binding_radius,
        "guidance_outer_radius_nm": p.guidance_outer_radius, "raw": raw, "summaries": summaries,
        "paired_effects": effects,
        "tensor_control": tensor_control, "tensor_mobility": p.tensor_mobility,
        "note": "Paired seed controls test model sensitivity, not agreement with cellular data. "
                "95% intervals use a t distribution across seeds; radial displacement is negative toward the receptor.",
    }


def main(argv=None):
    args = parser().parse_args(argv)
    seeds = args.seeds
    values = vars(args)
    values.pop("seeds")
    tensor_control = values.pop("tensor_control")
    try:
        p = TensorParameters(**values)
        result = compare(p, seeds, tensor_control)
    except ValueError as error:
        parser().error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
