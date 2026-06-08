"""
blade_geometry.py — Blade planform geometry: chord, twist, and radial distributions.

This module handles the *spanwise* geometry of a propeller blade —
everything that does NOT depend on the airfoil cross‐section shape.
It produces smooth, continuously differentiable distributions of chord
length and twist angle from hub to tip, given the discrete station
definitions in a ``PropellerConfig``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from config import PropellerConfig


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_interpolators(cfg: PropellerConfig):
    """Build monotone cubic interpolators for chord and twist vs r_frac."""
    r_fracs = np.array([s.r_frac for s in cfg.stations])
    chords = np.array([s.chord for s in cfg.stations])
    twists = np.array([s.twist for s in cfg.stations])

    # PCHIP preserves monotonicity where present and never overshoots
    chord_interp = PchipInterpolator(r_fracs, chords)
    twist_interp = PchipInterpolator(r_fracs, twists)

    return chord_interp, twist_interp


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def spanwise_distribution(
    cfg: PropellerConfig,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute smooth chord and twist distributions along the blade span.

    Parameters
    ----------
    cfg : PropellerConfig
        Must contain ≥ 2 stations.

    Returns
    -------
    r_fracs : (N,) array
        Fractional radial positions from root to tip, cosine‐spaced.
    chords : (N,) array
        Interpolated chord length [m] at each position.
    twists : (N,) array
        Interpolated twist angle [deg] at each position.
    """
    if len(cfg.stations) < 2:
        raise ValueError("Need at least 2 blade stations")

    chord_interp, twist_interp = _build_interpolators(cfg)

    r_min = max(cfg.stations[0].r_frac, cfg.hub_radius_fraction())
    r_max = cfg.stations[-1].r_frac
    if r_min >= r_max:
        raise ValueError(
            "Hub radius leaves no usable blade span. Reduce hub size or add "
            "stations at larger r_frac."
        )

    # Cosine spacing — finer near root and tip
    beta = np.linspace(0, np.pi, cfg.n_span_points)
    r_fracs = r_min + 0.5 * (r_max - r_min) * (1.0 - np.cos(beta))

    chords = chord_interp(r_fracs)
    twists = twist_interp(r_fracs)

    return r_fracs, chords, twists


def radial_positions(cfg: PropellerConfig, r_fracs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert fractional radial positions to absolute radii [m].

    Parameters
    ----------
    cfg : PropellerConfig
    r_fracs : (N,) array of fractional positions ∈ [0, 1]

    Returns
    -------
    radii : (N,) array of absolute radial distances from the hub centre [m].
    """
    return r_fracs * cfg.radius


def station_airfoil_names(cfg: PropellerConfig) -> list[Tuple[float, str]]:
    """Return list of ``(r_frac, airfoil_name)`` pairs from the config."""
    return [(s.r_frac, s.airfoil_name) for s in cfg.stations]


# ──────────────────────────────────────────────────────────────────────────────
# Quick self‐test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import default_propeller

    cfg = default_propeller()
    r_fracs, chords, twists = spanwise_distribution(cfg)
    radii = radial_positions(cfg, r_fracs)

    print(f"Span points: {len(r_fracs)}")
    print(f"r_frac range: [{r_fracs[0]:.4f}, {r_fracs[-1]:.4f}]")
    print(f"Radius range: [{radii[0]*1000:.1f} mm, {radii[-1]*1000:.1f} mm]")
    print(f"Chord  range: [{chords.min()*1000:.1f} mm, {chords.max()*1000:.1f} mm]")
    print(f"Twist  range: [{twists.min():.1f}°, {twists.max():.1f}°]")
