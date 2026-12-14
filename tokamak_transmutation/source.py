"""D-T fusion plasma neutron source builders (isotropic and spin-polarized anisotropic).

Supports:
- `source_kind="ring"` (`openmc_plasma_source.fusion_ring_source`, matching arXiv:2507.13461)
- `source_kind="tokamak"` (`openmc_plasma_source.tokamak_source` with Shafranov shift, arXiv:2605.20260)
- Spin-polarized D-T angular emission distributions (`arXiv:2512.09242`, `arXiv:2610.11080`):
  - `"isotropic"`: uniform in cos(theta) = mu
  - `"parallel"` (P_D * P_T = +1): p(mu) = 3/4 * (1 - mu^2) proportional to sin^2(theta)
    relative to local toroidal B-hat = (-sin phi, cos phi, 0) (shoots poloidally)
  - `"longitudinal"` (m = 0 state): p(mu) = 3/2 * mu^2 proportional to cos^2(theta)
    relative to local toroidal B-hat (focuses toroidally away from top/bottom divertors)
"""

from __future__ import annotations

import math
from typing import List

import numpy as np
import openmc
import openmc_plasma_source as ops

from .presets import TokamakTransmutationConfig


def spin_polarized_mu_distribution(spin_polarization: str, n_grid: int = 101) -> openmc.stats.Univariate:
    """Return the exact polar cosine distribution p(mu) relative to local magnetic field B."""
    if spin_polarization == "isotropic":
        return openmc.stats.Uniform(-1.0, 1.0)

    mu = np.linspace(-1.0, 1.0, n_grid)
    if spin_polarization == "parallel":
        # Parallel D-T spin alignment (S=3/2, m=+-3/2): d sigma / d Omega ~ sin^2(theta) = 1 - mu^2
        pdf = 0.75 * (1.0 - mu**2)
    elif spin_polarization == "longitudinal":
        # Longitudinal (m = 0) polarized state: d sigma / d Omega ~ cos^2(theta) = mu^2
        pdf = 1.5 * (mu**2)
    else:
        raise ValueError(
            f"Unknown spin_polarization: {spin_polarization!r}. "
            "Expected 'isotropic', 'parallel', or 'longitudinal'."
        )
    return openmc.stats.Tabular(mu, pdf, interpolation="linear-linear")


def _build_anisotropic_ring_sources(
    cfg: TokamakTransmutationConfig,
    n_segments: int = 36,
) -> List[openmc.IndependentSource]:
    """Discretize the toroidal ring into local-B-aligned anisotropic D-T point/arc sources."""
    rot_rad = math.radians(cfg.sector_angle_deg)
    dphi = rot_rad / n_segments
    mu_dist = spin_polarized_mu_distribution(cfg.spin_polarization)
    phi_dist = openmc.stats.Uniform(0.0, 2.0 * math.pi)
    energy_dist = openmc.stats.Muir(e0=14.08e6, m_rat=5.0, kt=cfg.ion_temperature_ev)

    r_axis = cfg.major_radius_cm + cfg.shafranov_shift_cm
    sources: List[openmc.IndependentSource] = []
    for k in range(n_segments):
        phi0 = k * dphi
        phi1 = (k + 1) * dphi
        phi_mid = 0.5 * (phi0 + phi1)

        # Local toroidal magnetic field unit vector b_hat = (-sin phi, cos phi, 0)
        b_hat = (-math.sin(phi_mid), math.cos(phi_mid), 0.0)
        # Local radial reference perpendicular to b_hat
        r_hat = (math.cos(phi_mid), math.sin(phi_mid), 0.0)

        src = openmc.IndependentSource()
        src.space = openmc.stats.CylindricalIndependent(
            r=openmc.stats.Discrete([r_axis], [1.0]),
            phi=openmc.stats.Uniform(phi0, phi1),
            z=openmc.stats.Discrete([0.0], [1.0]),
        )
        src.angle = openmc.stats.PolarAzimuthal(
            mu=mu_dist,
            phi=phi_dist,
            reference_uvw=b_hat,
            reference_vwu=r_hat,
        )
        src.energy = energy_dist
        src.particle = "neutron"
        src.strength = 1.0 / n_segments
        sources.append(src)
    return sources


def build_plasma_source(cfg: TokamakTransmutationConfig) -> List[openmc.IndependentSource]:
    """Construct the D-T fusion neutron source restricted to the simulated toroidal sector."""
    rotation_rad = math.radians(cfg.sector_angle_deg)

    if cfg.spin_polarization != "isotropic":
        return _build_anisotropic_ring_sources(cfg)

    if cfg.source_kind == "ring":
        return ops.fusion_ring_source(
            radius=cfg.major_radius_cm,
            start_angle=0.0,
            rotation_angle=rotation_rad,
            z_placement=0.0,
            temperature=cfg.ion_temperature_ev,
            fuel={"D": 0.5, "T": 0.5},
        )

    if cfg.source_kind == "tokamak":
        ts = ops.tokamak_source(
            major_radius=cfg.major_radius_cm,
            minor_radius=cfg.minor_radius_cm,
            elongation=cfg.elongation,
            triangularity=cfg.triangularity,
            mode="H",
            ion_density_centre=1.09e20,
            ion_density_peaking_factor=1.0,
            ion_density_pedestal=1.09e20,
            ion_density_separatrix=3.0e19,
            ion_temperature_centre=cfg.ion_temperature_ev,
            ion_temperature_peaking_factor=8.06,
            ion_temperature_beta=6.0,
            ion_temperature_pedestal=6090.0,
            ion_temperature_separatrix=100.0,
            pedestal_radius=0.8 * cfg.minor_radius_cm,
            shafranov_factor=cfg.shafranov_shift_cm / cfg.minor_radius_cm,
            start_angle=0.0,
            rotation_angle=rotation_rad,
            mesh_resolution=(40, 40),
            grid_density=250,
            fuel={"D": 0.5, "T": 0.5},
        )
        return ts.make_openmc_sources()

    raise ValueError(f"Unknown source_kind: {cfg.source_kind}")
