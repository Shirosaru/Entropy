"""Overdamped 2D particles in a prescribed incompressible flow."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Parameters:
    vhhs: int = 1_000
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

    # Geometric parameters are deliberately fixed for this illustrative model.
    core_radius: float = 1.0
    hydrophobic_radius: float = 1.6
    hydrophobic_width: float = 0.65
    core_strength: float = 20.0
    patch_cosine: float = 0.7
    patch_power: int = 4
    softening: float = 0.5
    bjerrum: float = 0.7

    def __post_init__(self):
        if self.vhhs < 1 or self.steps < 1 or self.grid_bins < 2 or self.sample_every < 1:
            raise ValueError("vhhs, steps and sample_every must be positive; grid_bins must be >= 2")
        if not 0 < self.core_radius < self.hydrophobic_radius < self.binding_radius < self.box / 2:
            raise ValueError("require 0 < core radius < hydrophobic radius < binding radius < box/2")
        for name in ("box", "dt", "temperature"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("diffusion", "rotational_diffusion", "flow_speed", "viscosity",
                     "ionic_strength", "hydrophobic"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("receptor_charge", "binding_energy"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not self.charges or not all(math.isfinite(charge) for charge in self.charges):
            raise ValueError("at least one finite VHH charge is required")
        if self.hydrophobic > 100:
            raise ValueError("hydrophobic depth must be <= 100 kBT to keep the numerical model finite")
        if self.patch_power < 1 or not 0 < self.patch_cosine < 1:
            raise ValueError("invalid patch parameters")
        if self.hydrophobic_width <= 0 or self.softening <= 0 or self.bjerrum < 0:
            raise ValueError("invalid interaction range parameters")
        if self.core_strength < 0:
            raise ValueError("core strength must be nonnegative")
        if (self.dt * self.diffusion * self.core_strength > 0.25
                or self.dt * self.rotational_diffusion * self.hydrophobic * self.patch_power ** 2 > 0.5):
            raise ValueError("dt is too large for the selected diffusion and interaction strengths")

    @property
    def kbt(self):
        return 0.01380649 * self.temperature  # pN nm

    @property
    def kappa(self):
        return 3.04 * math.sqrt(self.ionic_strength)  # inverse nm, 1:1 aqueous salt

    @property
    def area(self):
        return self.box ** 2

    @property
    def orientation_fraction(self):
        return math.acos(self.patch_cosine) / math.pi

    @property
    def binding_area(self):
        return math.pi * (self.binding_radius ** 2 - self.core_radius ** 2)


@dataclass
class State:
    positions: np.ndarray
    orientations: np.ndarray
    charges: np.ndarray
    occupant: int | None = None


@dataclass
class Interactions:
    force: np.ndarray
    torque: np.ndarray
    electrostatic: np.ndarray
    hydrophobic: np.ndarray
    core: np.ndarray
    distance: np.ndarray
    cosine: np.ndarray


def minimum_image(delta, box):
    return delta - box * np.floor(delta / box + 0.5)


def flow(positions, p):
    if p.flow_speed == 0:
        return np.zeros_like(positions)
    k = 2 * math.pi / p.box
    phase = k * positions
    return p.flow_speed * np.column_stack((
        np.sin(phase[:, 0]) * np.cos(phase[:, 1]),
        -np.cos(phase[:, 0]) * np.sin(phase[:, 1]),
    ))


def interactions(state, p):
    delta = minimum_image(state.positions - p.box / 2, p.box)
    r = np.linalg.norm(delta, axis=1)
    direction = np.divide(delta, r[:, None], out=np.zeros_like(delta), where=r[:, None] > 0)
    normals = np.column_stack((np.cos(state.orientations), np.sin(state.orientations)))
    cosine = -np.sum(direction * normals, axis=1)
    active = np.maximum(cosine, 0.0)
    dcosine = np.sum(direction * np.column_stack((np.sin(state.orientations),
                                                   -np.cos(state.orientations))), axis=1)

    s = np.hypot(r, p.softening)
    electro_coefficient = p.bjerrum * p.receptor_charge * state.charges
    electro = electro_coefficient * np.exp(-p.kappa * s) / s
    electro_factor = electro * (p.kappa / s + 1 / s ** 2)
    force = electro_factor[:, None] * delta

    gaussian = np.exp(-0.5 * ((r - p.hydrophobic_radius) / p.hydrophobic_width) ** 2)
    hydrophobic = -p.hydrophobic * gaussian * active ** p.patch_power
    radial_factor = -(r - p.hydrophobic_radius) / p.hydrophobic_width ** 2
    dcosine_position = (-normals - cosine[:, None] * direction) / np.maximum(r, 1e-15)[:, None]
    angular_factor = p.hydrophobic * gaussian * p.patch_power * active ** (p.patch_power - 1)
    force += (p.hydrophobic * gaussian * radial_factor * active ** p.patch_power)[:, None] * direction
    force += angular_factor[:, None] * dcosine_position
    torque = angular_factor * dcosine

    core = 0.5 * p.core_strength * np.maximum(p.core_radius - r, 0.0) ** 2
    force += (p.core_strength * np.maximum(p.core_radius - r, 0.0))[:, None] * direction
    return Interactions(force * p.kbt, torque * p.kbt, electro, hydrophobic, core, r, cosine)


def site_contacts(state, p, terms):
    geometric = ((terms.distance >= p.core_radius) & (terms.distance <= p.binding_radius)
                 & (terms.cosine >= p.patch_cosine))
    energy = terms.electrostatic + terms.hydrophobic + terms.core
    return geometric, geometric & (energy <= p.binding_energy)


def initial_state(p):
    rng = np.random.default_rng(p.seed)
    positions = rng.random((p.vhhs, 2)) * p.box
    for i in range(p.vhhs):
        while np.linalg.norm(minimum_image(positions[i] - p.box / 2, p.box)) < p.core_radius:
            positions[i] = rng.random(2) * p.box
    orientations = rng.random(p.vhhs) * 2 * math.pi
    charges = rng.choice(p.charges, size=p.vhhs)
    return State(positions, orientations, charges), rng


def update_occupancy(state, candidates, distance):
    if state.occupant is not None and candidates[state.occupant]:
        return False
    previous = state.occupant
    ids = np.flatnonzero(candidates)
    if ids.size:
        state.occupant = int(ids[np.argmin(distance[ids])])
    else:
        state.occupant = None
    return state.occupant is not None and state.occupant != previous


def association_areas(p, radial_bins=96, angular_bins=256):
    """Numerical restricted-state partition functions, in nm²."""
    dr = (p.binding_radius - p.core_radius) / radial_bins
    radii = p.core_radius + (np.arange(radial_bins) + 0.5) * dr
    limit = math.acos(p.patch_cosine)
    dtheta = 2 * limit / angular_bins
    theta = -limit + (np.arange(angular_bins) + 0.5) * dtheta
    cosine = np.cos(theta)
    active = np.maximum(cosine, 0.0)
    s = np.hypot(radii, p.softening)
    screening = p.bjerrum * np.exp(-p.kappa * s) / s
    gaussian = np.exp(-0.5 * ((radii - p.hydrophobic_radius) / p.hydrophobic_width) ** 2)
    hydrophobic = -p.hydrophobic * gaussian[:, None] * active[None, :] ** p.patch_power
    areas = {}
    for charge in sorted(set(p.charges)):
        electro = p.receptor_charge * charge * screening
        energy = electro[:, None] + hydrophobic
        gate = (cosine[None, :] >= p.patch_cosine) & (energy <= p.binding_energy)
        areas[charge] = float(np.sum(radii[:, None] * np.exp(-np.where(gate, energy, 0.0))
                                      * gate) * dr * dtheta)
    return areas


def binary_entropy(probability):
    if probability <= 0 or probability >= 1:
        return 0.0
    return -probability * math.log(probability) - (1 - probability) * math.log1p(-probability)


def run(p, observer=None):
    state, rng = initial_state(p)
    histogram = np.zeros(p.grid_bins ** 2, dtype=np.int64)
    steps_occupied = 0
    steps_contacts = 0
    events = 0
    histogram_samples = 0
    initial_terms = interactions(state, p)
    for step in range(p.steps + 1):
        terms = interactions(state, p) if step else initial_terms
        contact, candidates = site_contacts(state, p, terms)
        changed = update_occupancy(state, candidates, terms.distance)
        if step:
            events += changed
        if observer is not None and step % p.sample_every == 0:
            observer(step, state)
        if step == p.steps:
            break
        steps_contacts += int(np.count_nonzero(contact))
        steps_occupied += int(state.occupant is not None)
        if step % p.sample_every == 0:
            bins = np.minimum((state.positions / p.box * p.grid_bins).astype(int), p.grid_bins - 1)
            histogram += np.bincount(bins[:, 0] * p.grid_bins + bins[:, 1],
                                     minlength=p.grid_bins ** 2)
            histogram_samples += 1

        state.positions += flow(state.positions, p) * p.dt
        if p.diffusion:
            mobility = p.diffusion / p.kbt
            state.positions += mobility * terms.force * p.dt
            state.positions += rng.normal(0.0, math.sqrt(2 * p.diffusion * p.dt), state.positions.shape)
        state.positions %= p.box
        if p.rotational_diffusion:
            state.orientations += (p.rotational_diffusion / p.kbt * terms.torque * p.dt
                                   + rng.normal(0.0, math.sqrt(2 * p.rotational_diffusion * p.dt),
                                                p.vhhs))
            state.orientations %= 2 * math.pi

    counts = np.unique(state.charges, return_counts=True)
    charge_counts = dict(zip(counts[0].tolist(), counts[1].tolist()))
    areas = association_areas(p)
    relative = sum(areas[charge] * count for charge, count in charge_counts.items()) / p.area
    occupancy = steps_occupied / p.steps
    spatial = histogram / (histogram_samples * p.vhhs)
    spatial_nonzero = spatial[spatial > 0]
    spatial_entropy = float(-np.sum(spatial_nonzero * np.log(spatial_nonzero)))
    statistics = {
        "vhhs": p.vhhs,
        "box_nm": p.box,
        "duration_ns": p.steps * p.dt,
        "time_steps": p.steps,
        "area_nm2": p.area,
        "surface_density_per_nm2": p.vhhs / p.area,
        "receptor_charge": p.receptor_charge,
        "ionic_strength_M": p.ionic_strength,
        "debye_length_nm": 1 / p.kappa if p.kappa else None,
        "kbt_pN_nm": p.kbt,
        "flow_speed_nm_per_ns": p.flow_speed,
        "flow_forcing_max_nm_per_ns2": p.viscosity * 2 * (2 * math.pi / p.box) ** 2 * p.flow_speed,
        "reynolds_number": p.flow_speed * p.box / p.viscosity if p.viscosity else None,
        "charge_counts": charge_counts,
        "occupancy": occupancy,
        "mean_contact_count": steps_contacts / p.steps,
        "binding_events": events,
        "spatial_entropy_kb": spatial_entropy,
        "spatial_entropy_max_kb": math.log(p.grid_bins ** 2),
        "binding_state_entropy_kb": binary_entropy(occupancy),
        "geometric_translational_entropy_loss_kb": -math.log(p.binding_area / p.area),
        "geometric_orientation_entropy_loss_kb": -math.log(p.orientation_fraction),
        "association_area_nm2_by_charge": areas,
        "ideal_equilibrium_occupancy_estimate": relative / (1 + relative),
        "spatial_histogram_samples": histogram_samples,
    }
    return state, statistics
