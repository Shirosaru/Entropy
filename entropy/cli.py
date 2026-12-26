"""Command-line entry point."""

import argparse
from dataclasses import fields
import json
import math
import sys

import numpy as np

from .model import Parameters, run
from .sequence import load_sequence, net_charge
from .tensor3d import TensorParameters, run as run_tensor


def argument_parser():
    parser = argparse.ArgumentParser(description="Illustrative VHH–receptor binding, flow, and crowding.")
    parser.add_argument("--dimensions", "--dimension", type=int, choices=(2, 3), default=2,
                        help="simulation dimension (default: 2; use 3 for tensor crowding)")
    options = {
        "vhhs": "number of VHH particles (default: 1000)",
        "box": "periodic box side in nm (default: 100)",
        "steps": "number of integration steps (default: 5000)",
        "dt": "time step in ns (default: 0.01)",
        "temperature": "temperature in K (default: 300)",
        "diffusion": "translational diffusion in nm²/ns (default: 0.12)",
        "rotational_diffusion": "rotational diffusion in 1/ns (default: 0.02)",
        "flow_speed": "steady Taylor–Green vortex amplitude in nm/ns (default: 0)",
        "viscosity": "kinematic viscosity in nm²/ns (default: 1000)",
        "receptor_charge": "effective receptor charge (default: +2)",
        "ionic_strength": "1:1 salt concentration in M (default: 0.15)",
        "hydrophobic": "patch potential depth in kBT (default: 6)",
        "binding_radius": "outer contact radius in nm (default: 2.5)",
        "binding_energy": "maximum interaction energy for binding, in kBT (default: -0.5)",
        "grid_bins": "spatial entropy bins per axis (default: 10)",
        "sample_every": "steps between histogram and optional trajectory samples (default: 10)",
        "seed": "random seed (default: 42)",
    }
    for name, help_text in options.items():
        field = next(field for field in fields(Parameters) if field.name == name)
        default = field.default
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default,
                            help=help_text)
    tensor_options = {
        "crowders": "number of fixed spherical crowding obstacles (3D; default: 0)",
        "vhh_radius": "VHH–VHH exclusion radius in nm (3D; default: 1.5)",
        "crowder_radius": "fixed obstacle radius in nm (3D; default: 2)",
        "crowding_radius": "neighbor/tensor cutoff in nm (3D; default: 4)",
        "crowding_strength": "overlap force stiffness in kBT/nm² (3D; default: 20)",
        "crowding_drag": "global packing-dependent mobility slowdown (3D; default: 1)",
        "receptor_clearance": "minimum fixed-obstacle center distance from receptor in nm (3D; default: 0)",
        "guidance_radius": "outer radius for radial guidance diagnostics in nm (3D; 0 means automatic)",
        "tensor_bits": "dyadic fractional bits for tensor diagnostics (3D; default: 8)",
    }
    for name, help_text in tensor_options.items():
        field = next(field for field in fields(TensorParameters) if field.name == name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(field.default),
                            default=field.default, help=help_text)
    parser.add_argument("--tensor-coupling", choices=("off", "scalar", "anisotropic"), default="off",
                        help="fixed-obstacle tensor mobility: off, scalar or anisotropic (3D)")
    parser.add_argument("--tensor-mobility", type=float, default=0.0,
                        help="local mobility strength in [0,1) (3D; default: 0)")
    parser.add_argument("--charges", default="-1,0,1",
                        help="comma-separated effective VHH charges; sampled uniformly (default: -1,0,1)")
    parser.add_argument("--vhh-sequence", help="VHH sequence or single-record FASTA; derives approximate net charge")
    parser.add_argument("--receptor-sequence", help="receptor sequence or single-record FASTA; derives approximate net charge")
    parser.add_argument("--sequence-ph", type=float, default=7.4,
                        help="pH for sequence-derived charge estimates (default: 7.4)")
    parser.add_argument("--trajectory", metavar="CSV",
                        help="stream positions and patch orientations to a CSV (can be large)")
    parser.add_argument("--snapshot", metavar="SVG", help="write a final-frame SVG")
    parser.add_argument("--tensor-output", metavar="NPZ",
                        help="save final 3D crowding tensors and dyadic approximations to NPZ")
    return parser


def snapshot(path, state, p):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640">\n'
                     '<rect width="640" height="640" fill="white"/>\n'
                     '<title>Illustrative VHH binding: blue negative, gray neutral, red positive</title>\n')
        scale = 600 / p.box
        center = 320
        for radius, color in ((p.binding_radius, "#aaa"), (p.core_radius, "#444")):
            handle.write(f'<circle cx="{center}" cy="{center}" r="{radius * scale:.3f}" '
                         f'fill="none" stroke="{color}" stroke-width="1"/>\n')
        for i, (x, y) in enumerate(state.positions):
            if i == state.occupant:
                color = "#00aa44"
            elif state.charges[i] < 0:
                color = "#2962ff"
            elif state.charges[i] > 0:
                color = "#d62828"
            else:
                color = "#777"
            px, py = 20 + x * scale, 20 + y * scale
            dx, dy = math.cos(state.orientations[i]), math.sin(state.orientations[i])
            if p.vhhs <= 5_000:
                handle.write(f'<line x1="{px:.3f}" y1="{py:.3f}" x2="{px + 3 * dx:.3f}" '
                             f'y2="{py + 3 * dy:.3f}" stroke="{color}" stroke-width="0.7"/>\n')
            handle.write(f'<circle cx="{px:.3f}" cy="{py:.3f}" r="1.5" fill="{color}"/>\n')
        handle.write(f'<circle cx="{center}" cy="{center}" r="3" fill="black"/>\n</svg>\n')


def snapshot3d(path, state, p):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640">\n'
                     '<rect width="640" height="640" fill="white"/>\n'
                     '<title>3D XY projection: blue negative, gray neutral, red positive, green bound</title>\n')
        scale = 600 / p.box
        for obstacle in state.crowders:
            x, y, z = obstacle
            handle.write(f'<circle cx="{20 + x * scale:.3f}" cy="{20 + y * scale:.3f}" '
                         f'r="{p.crowder_radius * scale:.3f}" fill="#ddd" opacity="0.65"/>\n')
        for radius, color in ((p.binding_radius, "#aaa"), (p.core_radius, "#444")):
            handle.write(f'<circle cx="320" cy="320" r="{radius * scale:.3f}" '
                         f'fill="none" stroke="{color}" stroke-width="1"/>\n')
        for index, (x, y, z) in enumerate(state.positions):
            color = "#00aa44" if index == state.occupant else (
                "#2962ff" if state.charges[index] < 0 else "#d62828" if state.charges[index] > 0 else "#777")
            px, py = 20 + x * scale, 20 + y * scale
            dx, dy = state.orientations[index, :2]
            opacity = 0.3 + 0.7 * z / p.box
            if p.vhhs <= 5_000:
                handle.write(f'<line x1="{px:.3f}" y1="{py:.3f}" x2="{px + 3 * dx:.3f}" '
                             f'y2="{py + 3 * dy:.3f}" stroke="{color}" opacity="{opacity:.3f}" '
                             'stroke-width="0.7"/>\n')
            handle.write(f'<circle cx="{px:.3f}" cy="{py:.3f}" r="1.5" fill="{color}" '
                         f'opacity="{opacity:.3f}"/>\n')
        handle.write('<circle cx="320" cy="320" r="3" fill="black"/>\n</svg>\n')


def main(argv=None):
    parser = argument_parser()
    args = vars(parser.parse_args(argv))
    dimensions = args.pop("dimensions")
    trajectory = args.pop("trajectory")
    svg = args.pop("snapshot")
    tensor_output = args.pop("tensor_output")
    if trajectory and svg and trajectory == svg:
        parser.error("trajectory and snapshot must use different paths")
    if tensor_output and dimensions != 3:
        parser.error("--tensor-output requires --dimensions 3")
    if dimensions == 2:
        for name in ("crowders", "vhh_radius", "crowder_radius", "crowding_radius",
                     "crowding_strength", "crowding_drag", "receptor_clearance", "guidance_radius",
                     "tensor_bits", "tensor_coupling", "tensor_mobility"):
            value = args.pop(name)
            default = next(field.default for field in fields(TensorParameters) if field.name == name)
            if value != default:
                parser.error(f"--{name.replace('_', '-')} requires --dimensions 3")
    try:
        charge_text = args.pop("charges")
        charges = tuple(float(value) for value in charge_text.split(","))
        vhh_sequence = args.pop("vhh_sequence")
        receptor_sequence = args.pop("receptor_sequence")
        ph = args.pop("sequence_ph")
        if vhh_sequence:
            if charge_text != "-1,0,1":
                raise ValueError("--vhh-sequence cannot be combined with explicit --charges")
            charges = (net_charge(load_sequence(vhh_sequence), ph),)
        if receptor_sequence:
            if args["receptor_charge"] != 2.0:
                raise ValueError("--receptor-sequence cannot be combined with explicit --receptor-charge")
            args["receptor_charge"] = net_charge(load_sequence(receptor_sequence), ph)
        p = (Parameters if dimensions == 2 else TensorParameters)(charges=charges, **args)
    except ValueError as error:
        parser.error(str(error))
    if trajectory:
        try:
            with open(trajectory, "w", encoding="utf-8") as handle:
                if dimensions == 2:
                    handle.write("step,time_ns,vhh,x_nm,y_nm,orientation_rad,charge,bound\n")

                    def observer(step, state):
                        for index, (x, y) in enumerate(state.positions):
                            handle.write(f"{step},{step * p.dt:.8g},{index},{x:.8g},{y:.8g},"
                                         f"{state.orientations[index]:.8g},{state.charges[index]:.8g},"
                                         f"{int(index == state.occupant)}\n")

                    state, statistics = run(p, observer)
                else:
                    handle.write("step,time_ns,vhh,x_nm,y_nm,z_nm,nx,ny,nz,charge,bound,"
                                 "neighbors,crowding_trace,anisotropy\n")

                    def observer(step, state, neighbors, trace, anisotropy):
                        for index, (x, y, z) in enumerate(state.positions):
                            nx, ny, nz = state.orientations[index]
                            handle.write(f"{step},{step * p.dt:.8g},{index},{x:.8g},{y:.8g},{z:.8g},"
                                         f"{nx:.8g},{ny:.8g},{nz:.8g},{state.charges[index]:.8g},"
                                         f"{int(index == state.occupant)},{neighbors[index]},"
                                         f"{trace[index]:.8g},{anisotropy[index]:.8g}\n")

                    state, statistics, tensors = run_tensor(p, observer)
        except OSError as error:
            parser.exit(1, f"error writing trajectory: {error}\n")
    else:
        if dimensions == 2:
            state, statistics = run(p)
        else:
            state, statistics, tensors = run_tensor(p)
    if svg:
        try:
            (snapshot if dimensions == 2 else snapshot3d)(svg, state, p)
        except OSError as error:
            parser.exit(1, f"error writing snapshot: {error}\n")
    if tensor_output:
        try:
            with open(tensor_output, "wb") as handle:
                np.savez_compressed(handle, tensors=tensors[0], quantized=tensors[1], neighbors=tensors[2],
                                    trace=tensors[3], anisotropy=tensors[4], positions=state.positions,
                                    orientations=state.orientations, charges=state.charges, crowders=state.crowders)
        except OSError as error:
            parser.exit(1, f"error writing tensors: {error}\n")
    if vhh_sequence or receptor_sequence:
        statistics["sequence_ph"] = ph
        statistics["sequence_vhh_applied"] = bool(vhh_sequence)
        statistics["sequence_receptor_applied"] = bool(receptor_sequence)
    print(json.dumps(statistics, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
