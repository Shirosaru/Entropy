"""3D crowding and dyadic tensor diagnostics; not an OpenAI force field."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from .model import binary_entropy, minimum_image


@dataclass(frozen=True)
class TensorParameters:
    vhhs: int = 1_000
    crowders: int = 0
    box: float = 100.0
    steps: int = 5_000
    dt: float = 0.01
    temperature: float = 300.0
    diffusion: float = 0.12
    rotational_diffusion: float = 0.02
    flow_speed: float = 0.0
    viscosity: float = 1_000.0
    receptor_charge: float = 2.0
    charges: tuple[float, ...] = (-1.0, 0.0, 1.0)
    ionic_strength: float = 0.15
    hydrophobic: float = 6.0
    binding_radius: float = 2.5
    binding_energy: float = -0.5
    grid_bins: int = 10
    sample_every: int = 10
    seed: int = 42
    vhh_radius: float = 1.5
    crowder_radius: float = 2.0
    crowding_radius: float = 4.0
    crowding_strength: float = 20.0
    crowding_drag: float = 1.0
    receptor_clearance: float = 0.0
    guidance_radius: float = 0.0
    tensor_bits: int = 8
    tensor_coupling: str = "off"
    tensor_mobility: float = 0.0
    core_radius: float = 1.0
    hydrophobic_radius: float = 1.6
    hydrophobic_width: float = 0.65
    core_strength: float = 20.0
    patch_cosine: float = 0.7
    patch_power: int = 4
    softening: float = 0.5
    bjerrum: float = 0.7

    def __post_init__(self):
        if self.vhhs < 1 or self.crowders < 0 or self.steps < 1 or self.grid_bins < 2 or self.sample_every < 1:
            raise ValueError("vhhs, steps and sample_every must be positive; crowders >= 0; grid_bins >= 2")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if not 0 < self.core_radius < self.hydrophobic_radius < self.binding_radius < self.box / 2:
            raise ValueError("require 0 < core radius < hydrophobic radius < binding radius < box/2")
        for name in ("box", "dt", "temperature", "vhh_radius", "crowder_radius", "crowding_radius"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("diffusion", "rotational_diffusion", "flow_speed", "viscosity",
                     "ionic_strength", "hydrophobic", "crowding_strength", "crowding_drag",
                     "receptor_clearance", "guidance_radius"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("receptor_charge", "binding_energy"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.tensor_coupling not in ("off", "scalar", "anisotropic"):
            raise ValueError("tensor_coupling must be off, scalar or anisotropic")
        if not math.isfinite(self.tensor_mobility) or not 0 <= self.tensor_mobility < 1:
            raise ValueError("tensor_mobility must be finite and in [0, 1)")
        if self.tensor_coupling != "off" and self.tensor_mobility == 0:
            raise ValueError("tensor_coupling requires positive tensor_mobility")
        if not self.charges or not all(math.isfinite(charge) for charge in self.charges):
            raise ValueError("at least one finite VHH charge is required")
        if not 0 <= self.tensor_bits <= 30:
            raise ValueError("tensor_bits must be an integer between 0 and 30")
        if self.hydrophobic > 100:
            raise ValueError("hydrophobic depth must be <= 100 kBT to keep the numerical model finite")
        if self.patch_power < 1 or not 0 < self.patch_cosine < 1:
            raise ValueError("invalid patch parameters")
        if self.hydrophobic_width <= 0 or self.softening <= 0 or self.bjerrum < 0 or self.core_strength < 0:
            raise ValueError("invalid interaction parameters")
        if self.crowders and self.crowder_packing_fraction >= 0.30:
            raise ValueError("fixed crowder packing must be below 0.30 for random nonoverlapping placement")
        if 2 * max(self.crowding_radius, 2 * self.vhh_radius, self.vhh_radius + self.crowder_radius) >= self.box:
            raise ValueError("crowding and exclusion cutoffs must be less than half the box")
        if self.receptor_clearance >= self.box / 2:
            raise ValueError("receptor_clearance must be less than half the box")
        if self.guidance_radius and not self.binding_radius < self.guidance_radius <= self.box / 2:
            raise ValueError("guidance_radius must exceed binding_radius and be at most half the box")
        if (self.dt * self.diffusion * max(self.core_strength, self.crowding_strength) > 0.25
                or self.dt * self.rotational_diffusion * self.hydrophobic * self.patch_power ** 2 > 0.5):
            raise ValueError("dt is too large for the selected diffusion and interaction strengths")

    @property
    def kbt(self):
        return 0.01380649 * self.temperature

    @property
    def kappa(self):
        return 3.04 * math.sqrt(self.ionic_strength)

    @property
    def volume(self):
        return self.box ** 3

    @property
    def orientation_fraction(self):
        return (1 - self.patch_cosine) / 2

    @property
    def binding_volume(self):
        return 4 * math.pi / 3 * (self.binding_radius ** 3 - self.core_radius ** 3)

    @property
    def vhh_packing_fraction(self):
        return self.vhhs * (4 * math.pi / 3) * self.vhh_radius ** 3 / self.volume

    @property
    def crowder_packing_fraction(self):
        return self.crowders * (4 * math.pi / 3) * self.crowder_radius ** 3 / self.volume

    @property
    def mobility_scale(self):
        return 1 / (1 + self.crowding_drag * (self.vhh_packing_fraction + self.crowder_packing_fraction))

    @property
    def guidance_outer_radius(self):
        return self.guidance_radius or min(2 * self.binding_radius, self.box / 2)


@dataclass
class TensorState:
    positions: np.ndarray
    orientations: np.ndarray
    charges: np.ndarray
    crowders: np.ndarray
    occupant: int | None = None


@dataclass
class TensorInteractions:
    force: np.ndarray
    torque: np.ndarray
    electrostatic: np.ndarray
    hydrophobic: np.ndarray
    core: np.ndarray
    distance: np.ndarray
    cosine: np.ndarray


def flow(positions, p):
    if p.flow_speed == 0:
        return np.zeros_like(positions)
    phase = 2 * math.pi / p.box * positions
    return p.flow_speed * np.column_stack((
        np.sin(phase[:, 2]) + np.cos(phase[:, 1]),
        np.sin(phase[:, 0]) + np.cos(phase[:, 2]),
        np.sin(phase[:, 1]) + np.cos(phase[:, 0]),
    ))


def interactions(state, p):
    delta = minimum_image(state.positions - p.box / 2, p.box)
    r = np.linalg.norm(delta, axis=1)
    direction = np.divide(delta, r[:, None], out=np.zeros_like(delta), where=r[:, None] > 0)
    normals = state.orientations
    cosine = -np.sum(direction * normals, axis=1)
    active = np.maximum(cosine, 0.0)

    s = np.hypot(r, p.softening)
    electro = p.bjerrum * p.receptor_charge * state.charges * np.exp(-p.kappa * s) / s
    force = (electro * (p.kappa / s + 1 / s ** 2))[:, None] * delta

    gaussian = np.exp(-0.5 * ((r - p.hydrophobic_radius) / p.hydrophobic_width) ** 2)
    hydrophobic = -p.hydrophobic * gaussian * active ** p.patch_power
    radial_factor = -(r - p.hydrophobic_radius) / p.hydrophobic_width ** 2
    dcosine = (-normals - cosine[:, None] * direction) / np.maximum(r, 1e-15)[:, None]
    angular = p.hydrophobic * gaussian * p.patch_power * active ** (p.patch_power - 1)
    force += (p.hydrophobic * gaussian * radial_factor * active ** p.patch_power)[:, None] * direction
    force += angular[:, None] * dcosine
    torque = angular[:, None] * np.cross(direction, normals)

    core = 0.5 * p.core_strength * np.maximum(p.core_radius - r, 0.0) ** 2
    force += (p.core_strength * np.maximum(p.core_radius - r, 0.0))[:, None] * direction
    return TensorInteractions(force * p.kbt, torque * p.kbt, electro, hydrophobic, core, r, cosine)


def site_contacts(state, p, terms):
    geometric = ((terms.distance >= p.core_radius) & (terms.distance <= p.binding_radius)
                 & (terms.cosine >= p.patch_cosine))
    energy = terms.electrostatic + terms.hydrophobic + terms.core
    return geometric, geometric & (energy <= p.binding_energy)


def _place_crowders(p, rng):
    if p.crowders == 0:
        return np.empty((0, 3))
    cells = {}
    count = max(1, math.floor(p.box / (2 * p.crowder_radius)))
    offsets = np.array(np.meshgrid(*([range(-1, 2) if count > 2 else range(count)] * 3),
                                   indexing="ij")).reshape(3, -1).T
    points = []
    attempts = 0
    while len(points) < p.crowders:
        attempts += 1
        if attempts > max(1_000, p.crowders * 1_000):
            raise ValueError("could not place fixed crowders without overlap; increase box or reduce crowders")
        point = rng.random(3) * p.box
        if np.linalg.norm(minimum_image(point - p.box / 2, p.box)) < max(
                p.core_radius + p.crowder_radius, p.receptor_clearance):
            continue
        cell = tuple((point / p.box * count).astype(int))
        nearby = [index for dx, dy, dz in offsets
                  for index in cells.get(((cell[0] + dx) % count, (cell[1] + dy) % count,
                                          (cell[2] + dz) % count), ())]
        if any(np.linalg.norm(minimum_image(point - points[index], p.box)) < 2 * p.crowder_radius
               for index in nearby):
            continue
        cells.setdefault(cell, []).append(len(points))
        points.append(point)
    return np.array(points)


def initial_state(p):
    rng = np.random.default_rng(np.random.SeedSequence([p.seed, 2]))
    initial_rng = np.random.default_rng(np.random.SeedSequence([p.seed, 0]))
    crowd_rng = np.random.default_rng(np.random.SeedSequence([p.seed, 1]))
    rejection_rng = np.random.default_rng(np.random.SeedSequence([p.seed, 3]))
    crowders = _place_crowders(p, crowd_rng)
    positions = initial_rng.random((p.vhhs, 3)) * p.box
    normals = initial_rng.normal(size=(p.vhhs, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    charges = initial_rng.choice(p.charges, size=p.vhhs)
    bad = np.linalg.norm(minimum_image(positions - p.box / 2, p.box), axis=1) < p.core_radius
    tree = cKDTree(crowders, boxsize=p.box) if len(crowders) else None
    if tree is not None:
        bad |= tree.query(positions)[0] < p.vhh_radius + p.crowder_radius
    while np.any(bad):
        positions[bad] = rejection_rng.random((np.count_nonzero(bad), 3)) * p.box
        bad = np.linalg.norm(minimum_image(positions - p.box / 2, p.box), axis=1) < p.core_radius
        if tree is not None:
            bad |= tree.query(positions)[0] < p.vhh_radius + p.crowder_radius
    return TensorState(positions, normals, charges, crowders), rng


def neighbor_pairs(state, p):
    all_positions = np.vstack((state.positions, state.crowders))
    cutoff = max(p.crowding_radius, 2 * p.vhh_radius, p.vhh_radius + p.crowder_radius)
    if len(all_positions) < 2 or 2 * cutoff >= p.box:
        if len(all_positions) < 2:
            return np.empty((0, 2), dtype=int), np.empty(0), np.empty((0, 3))
        raise ValueError("crowding and exclusion cutoffs must be less than half the box")
    pairs = cKDTree(all_positions, boxsize=p.box).query_pairs(cutoff, output_type="ndarray")
    pairs.sort(axis=1)
    pairs = pairs[pairs[:, 0] < len(state.positions)]
    delta = minimum_image(all_positions[pairs[:, 1]] - all_positions[pairs[:, 0]], p.box)
    distance = np.linalg.norm(delta, axis=1)
    direction = np.divide(delta, distance[:, None], out=np.zeros_like(delta),
                          where=distance[:, None] > 0)
    direction[distance == 0] = (1, 0, 0)
    return pairs, distance, direction


def crowding_force(state, p, pairs, distance, direction):
    force = np.zeros_like(state.positions)
    if not len(pairs):
        return force
    contact = np.where(pairs[:, 1] < len(state.positions), 2 * p.vhh_radius, p.vhh_radius + p.crowder_radius)
    overlap = np.maximum(contact - distance, 0)
    vector = (-p.crowding_strength * overlap)[:, None] * direction * p.kbt
    np.add.at(force, pairs[:, 0], vector)
    vhh_pairs = pairs[:, 1] < len(state.positions)
    np.add.at(force, pairs[vhh_pairs, 1], -vector[vhh_pairs])
    return force


def crowding_tensors(state, p, pairs, distance, direction):
    """Dyadic outer products used for diagnostics and fixed-obstacle mobility."""
    tensors = np.zeros((len(state.positions), 3, 3))
    neighbors = np.zeros(len(state.positions), dtype=int)
    wire_cost = 0.0
    active = distance < p.crowding_radius
    if np.any(active):
        selected = pairs[active]
        r = distance[active]
        unit = direction[active]
        weights = (1 - r / p.crowding_radius) ** 2
        contribution = weights[:, None, None] * unit[:, :, None] * unit[:, None, :]
        np.add.at(tensors, selected[:, 0], contribution)
        vhh_pairs = selected[:, 1] < len(state.positions)
        np.add.at(tensors, selected[vhh_pairs, 1], contribution[vhh_pairs])
        np.add.at(neighbors, selected[:, 0], 1)
        np.add.at(neighbors, selected[vhh_pairs, 1], 1)
        wire_cost = float(np.sum(r))
    quantized = np.rint(tensors * 2 ** p.tensor_bits) / 2 ** p.tensor_bits
    trace = np.trace(tensors, axis1=1, axis2=2)
    eig = np.linalg.eigvalsh(tensors)
    anisotropy = np.zeros(len(state.positions))
    nonzero = trace > 0
    if np.any(nonzero):
        normalized = eig[nonzero] / trace[nonzero, None]
        anisotropy[nonzero] = np.sqrt(1.5 * np.sum((normalized - 1 / 3) ** 2, axis=1))
    return tensors, quantized, neighbors, trace, anisotropy, wire_cost


def local_mobility(positions, crowders, p, tree=None):
    """Fixed-obstacle mobility and its Ito drift; off mode is the scalar baseline."""
    n = len(positions)
    identity = np.eye(3)
    base = p.diffusion * p.mobility_scale
    if p.tensor_coupling == "off" or not len(crowders) or base == 0:
        return np.broadcast_to(identity, (n, 3, 3)), np.zeros((n, 3))
    if tree is None:
        tree = cKDTree(crowders, boxsize=p.box)
    neighbors = tree.query_ball_point(positions, p.crowding_radius)
    tensors = np.zeros((n, 3, 3))
    grad = np.zeros((n, 3))
    div = np.zeros((n, 3))
    for i, indices in enumerate(neighbors):
        if not indices:
            continue
        delta = minimum_image(crowders[indices] - positions[i], p.box)
        distance = np.linalg.norm(delta, axis=1)
        valid = (distance > 0) & (distance < p.crowding_radius)
        delta, distance = delta[valid], distance[valid]
        if not len(distance):
            continue
        unit = delta / distance[:, None]
        weight = (1 - distance / p.crowding_radius) ** 2
        derivative = 2 * (1 - distance / p.crowding_radius) / p.crowding_radius
        outer = unit[:, :, None] * unit[:, None, :]
        tensors[i] = np.sum(weight[:, None, None] * outer, axis=0)
        grad[i] = np.sum(derivative[:, None] * unit, axis=0)
        div[i] = np.sum((derivative - 2 * weight / distance)[:, None] * unit, axis=0)
    trace = np.trace(tensors, axis1=1, axis2=2)
    a = p.tensor_mobility
    if p.tensor_coupling == "scalar":
        denominator = 1 + trace
        mobility = np.broadcast_to(identity, (n, 3, 3)).copy() * (
            1 - a * trace / (3 * denominator))[:, None, None]
        drift = -base * a * grad / (3 * denominator[:, None] ** 2)
    else:
        denominator = 1 + trace
        mobility = identity - a * tensors / denominator[:, None, None]
        drift = -base * a * ((denominator[:, None] * div)
                             - np.einsum("nij,nj->ni", tensors, grad)) / denominator[:, None] ** 2
    eigenvalues, eigenvectors = np.linalg.eigh(mobility)
    root = np.einsum("nij,nj,nkj->nik", eigenvectors, np.sqrt(eigenvalues), eigenvectors)
    return root, drift


def update_occupancy(state, candidates, distance):
    if state.occupant is not None and candidates[state.occupant]:
        return False
    previous = state.occupant
    ids = np.flatnonzero(candidates)
    state.occupant = int(ids[np.argmin(distance[ids])]) if ids.size else None
    return state.occupant is not None and state.occupant != previous


def association_volumes(p, radial_bins=96, cosine_bins=128):
    dr = (p.binding_radius - p.core_radius) / radial_bins
    radii = p.core_radius + (np.arange(radial_bins) + 0.5) * dr
    radial_weights = ((radii + dr / 2) ** 3 - (radii - dr / 2) ** 3) / 3
    dc = (1 - p.patch_cosine) / cosine_bins
    cosine = p.patch_cosine + (np.arange(cosine_bins) + 0.5) * dc
    s = np.hypot(radii, p.softening)
    screening = p.bjerrum * np.exp(-p.kappa * s) / s
    gaussian = np.exp(-0.5 * ((radii - p.hydrophobic_radius) / p.hydrophobic_width) ** 2)
    hydrophobic = -p.hydrophobic * gaussian[:, None] * cosine[None, :] ** p.patch_power
    volumes = {}
    for charge in sorted(set(p.charges)):
        energy = p.receptor_charge * charge * screening[:, None] + hydrophobic
        gate = energy <= p.binding_energy
        integral = np.sum(radial_weights[:, None] * np.exp(-np.where(gate, energy, 0.0)) * gate)
        volumes[charge] = float(2 * math.pi * integral * dc)
    return volumes


def receptor_access(state, p, directions=4096):
    """Fixed-obstacle access to two receptor shells, not a kinetic prediction."""
    if not len(state.crowders):
        return None, 1.0, 1.0
    obstacles = minimum_image(state.crowders - p.box / 2, p.box)
    obstacle_distance = np.linalg.norm(obstacles, axis=1)
    indices = np.arange(directions)
    z = 1 - 2 * (indices + 0.5) / directions
    angle = indices * math.pi * (3 - math.sqrt(5))
    unit = np.column_stack((np.sqrt(1 - z ** 2) * np.cos(angle),
                            np.sqrt(1 - z ** 2) * np.sin(angle), z))
    exclusion = p.vhh_radius + p.crowder_radius

    def clear_fraction(radius):
        nearby = obstacles[obstacle_distance < radius + exclusion]
        if not len(nearby):
            return 1.0
        clear = np.ones(directions, dtype=bool)
        for obstacle in nearby:
            clear &= np.linalg.norm(radius * unit - obstacle, axis=1) >= exclusion
        return float(np.mean(clear))

    return (float(np.min(obstacle_distance)), clear_fraction(p.hydrophobic_radius),
            clear_fraction(p.binding_radius))


def run(p, observer=None):
    state, rng = initial_state(p)
    histogram = np.zeros(p.grid_bins ** 3, dtype=np.int64)
    occupied = contacts = events = samples = near_count = 0
    min_distance = math.inf
    distance_sum = 0.0
    neighbor_mean = trace_mean = anisotropy_mean = wire_mean = rounding_mean = rounding_max = 0.0
    mobility_sum = 0.0
    radial_sum = 0.0
    radial_count = 0
    radial_by_charge = {charge: [0.0, 0] for charge in set(p.charges)}
    final_tensors = None
    access = receptor_access(state, p)
    obstacle_tree = cKDTree(state.crowders, boxsize=p.box) if len(state.crowders) else None
    previous_distance = None
    for step in range(p.steps + 1):
        terms = interactions(state, p)
        contact, candidates = site_contacts(state, p, terms)
        changed = update_occupancy(state, candidates, terms.distance)
        if step:
            events += changed
            mask = ((previous_distance >= p.binding_radius)
                    & (previous_distance <= p.guidance_outer_radius))
            delta = terms.distance - previous_distance
            radial_sum += float(np.sum(delta[mask]))
            radial_count += int(np.count_nonzero(mask))
            for charge, totals in radial_by_charge.items():
                selected = mask & (state.charges == charge)
                totals[0] += float(np.sum(delta[selected]))
                totals[1] += int(np.count_nonzero(selected))
        previous_distance = terms.distance
        pairs, distance, direction = neighbor_pairs(state, p)
        crowd_force = crowding_force(state, p, pairs, distance, direction)
        if step % p.sample_every == 0 or step == p.steps:
            final_tensors = crowding_tensors(state, p, pairs, distance, direction)
            _, quantized, neighbors, trace, anisotropy, wire_cost = final_tensors
            if observer is not None and step % p.sample_every == 0:
                observer(step, state, neighbors, trace, anisotropy)
            if step < p.steps and step % p.sample_every == 0:
                if p.tensor_coupling != "off":
                    root, _ = local_mobility(state.positions, state.crowders, p, obstacle_tree)
                    mobility_sum += float(np.mean(np.sum(root ** 2, axis=(1, 2)) / 3))
                neighbor_mean += float(np.mean(neighbors))
                trace_mean += float(np.mean(trace))
                anisotropy_mean += float(np.mean(anisotropy))
                wire_mean += wire_cost / p.vhhs
                error = float(np.max(np.abs(final_tensors[0] - quantized)))
                rounding_mean += error
                rounding_max = max(rounding_max, error)
                bins = np.minimum((state.positions / p.box * p.grid_bins).astype(int), p.grid_bins - 1)
                histogram += np.bincount((bins[:, 0] * p.grid_bins + bins[:, 1]) * p.grid_bins + bins[:, 2],
                                         minlength=p.grid_bins ** 3)
                samples += 1
        if step == p.steps:
            break
        occupied += int(state.occupant is not None)
        contacts += int(np.count_nonzero(contact))
        current_min = float(np.min(terms.distance))
        min_distance = min(min_distance, current_min)
        distance_sum += current_min
        near_count += int(np.count_nonzero(terms.distance <= 2 * p.binding_radius))
        state.positions += flow(state.positions, p) * p.dt
        diffusion = p.diffusion * p.mobility_scale
        if diffusion:
            root, drift = local_mobility(state.positions, state.crowders, p, obstacle_tree)
            total_force = terms.force + crowd_force
            state.positions += diffusion / p.kbt * np.einsum("nij,nkj,nk->ni", root, root, total_force) * p.dt
            state.positions += drift * p.dt
            state.positions += np.einsum("nij,nj->ni", root,
                                         rng.normal(0.0, math.sqrt(2 * diffusion * p.dt), state.positions.shape))
        state.positions %= p.box
        rotational = p.rotational_diffusion * p.mobility_scale
        if rotational:
            delta = rotational / p.kbt * np.cross(terms.torque, state.orientations) * p.dt
            noise = rng.normal(size=state.orientations.shape)
            noise -= np.sum(noise * state.orientations, axis=1)[:, None] * state.orientations
            state.orientations += delta + math.sqrt(2 * rotational * p.dt) * noise
            state.orientations /= np.linalg.norm(state.orientations, axis=1)[:, None]

    counts = np.unique(state.charges, return_counts=True)
    charge_counts = dict(zip(counts[0].tolist(), counts[1].tolist()))
    volumes = association_volumes(p)
    relative = sum(volumes[charge] * count for charge, count in charge_counts.items()) / p.volume
    occupancy = occupied / p.steps
    spatial = histogram / (samples * p.vhhs)
    nonzero = spatial[spatial > 0]
    stats = {
        "dimension": 3, "vhhs": p.vhhs, "crowders": p.crowders, "box_nm": p.box,
        "duration_ns": p.steps * p.dt, "time_steps": p.steps, "volume_nm3": p.volume,
        "density_per_nm3": p.vhhs / p.volume, "vhh_packing_fraction": p.vhh_packing_fraction,
        "crowder_packing_fraction": p.crowder_packing_fraction, "mobility_scale": p.mobility_scale,
        "receptor_charge": p.receptor_charge, "ionic_strength_M": p.ionic_strength,
        "debye_length_nm": 1 / p.kappa if p.kappa else None, "kbt_pN_nm": p.kbt,
        "flow_speed_nm_per_ns": p.flow_speed,
        "flow_forcing_max_nm_per_ns2": math.sqrt(6) * p.viscosity * (2 * math.pi / p.box) ** 2 * p.flow_speed,
        "reynolds_number": p.flow_speed * p.box / p.viscosity if p.viscosity else None,
        "charge_counts": charge_counts, "occupancy": occupancy, "mean_contact_count": contacts / p.steps,
        "min_receptor_distance_nm": min_distance, "mean_min_receptor_distance_nm": distance_sum / p.steps,
        "mean_near_receptor_count": near_count / p.steps, "near_receptor_radius_nm": 2 * p.binding_radius,
        "receptor_clearance_nm": p.receptor_clearance, "nearest_crowder_to_receptor_nm": access[0],
        "receptor_preferred_shell_clear_fraction": access[1], "receptor_outer_shell_clear_fraction": access[2],
        "guidance_inner_radius_nm": p.binding_radius, "guidance_outer_radius_nm": p.guidance_outer_radius,
        "radial_displacement_nm": radial_sum / radial_count if radial_count else None,
        "radial_displacement_nm_by_charge": {
            charge: total / count if count else None for charge, (total, count) in radial_by_charge.items()
        },
        "radial_samples": radial_count,
        "radial_samples_by_charge": {charge: count for charge, (_, count) in radial_by_charge.items()},
        "binding_events": events, "spatial_entropy_kb": float(-np.sum(nonzero * np.log(nonzero))),
        "spatial_entropy_max_kb": math.log(p.grid_bins ** 3), "binding_state_entropy_kb": binary_entropy(occupancy),
        "geometric_translational_entropy_loss_kb": -math.log(p.binding_volume / p.volume),
        "geometric_orientation_entropy_loss_kb": -math.log(p.orientation_fraction),
        "association_volume_nm3_by_charge": volumes, "ideal_equilibrium_occupancy_estimate": relative / (1 + relative),
        "spatial_histogram_samples": samples, "mean_neighbor_count": neighbor_mean / samples,
        "mean_crowding_tensor_trace": trace_mean / samples, "mean_crowding_anisotropy": anisotropy_mean / samples,
        "mean_wire_cost_per_vhh_nm": wire_mean / samples, "mean_dyadic_tensor_error": rounding_mean / samples,
        "max_dyadic_tensor_error": rounding_max, "dyadic_error_bound": 2 ** (-p.tensor_bits - 1),
        "tensor_bits": p.tensor_bits,
        "tensor_coupling": p.tensor_coupling, "tensor_mobility": p.tensor_mobility,
        "mean_local_mobility_fraction": mobility_sum / samples if p.tensor_coupling != "off" else 1.0,
    }
    return state, stats, final_tensors
