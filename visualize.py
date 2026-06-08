"""
visualize.py — 3‑D interactive visualisation of propeller geometry.

Uses Matplotlib for cross‑platform, dependency‑light rendering.
Provides multiple views:
  1. Airfoil profiles (2‑D overlay)
  2. Spanwise distributions (chord / twist plots)
  3. Single blade 3‑D wireframe
  4. Full propeller 3‑D surface

For heavier‑duty interactive visualisation you can swap in PyVista/VTK
later — the API is kept thin to make that easy.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
from numpy.typing import NDArray

# Prefer an interactive backend when the environment accidentally defaults
# to a non-interactive one (for example after a headless validation run).
try:
    import matplotlib
    backend_name = matplotlib.get_backend().lower()
    if backend_name == "agg" and sys.platform.startswith("win"):
        matplotlib.use("TkAgg", force=True)
except Exception:
    pass

# Lazy matplotlib import to avoid hard crash if missing
_MPL_AVAILABLE = True
try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
except ImportError:
    _MPL_AVAILABLE = False


def _require_mpl():
    if not _MPL_AVAILABLE:
        raise ImportError(
            "matplotlib is required for visualisation. "
            "Install with:  pip install matplotlib"
        )


# ──────────────────────────────────────────────────────────────────────────────
# 2‑D airfoil profile overlay
# ──────────────────────────────────────────────────────────────────────────────

def plot_airfoils(
    airfoils: list,
    labels: list[str] | None = None,
    title: str = "Airfoil Profiles",
):
    """Plot one or more Airfoil objects on the same axes.

    Parameters
    ----------
    airfoils : list[Airfoil]
    labels   : optional list of legend labels
    """
    _require_mpl()
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, af in enumerate(airfoils):
        label = labels[i] if labels else af.name
        ax.plot(af.coords[:, 0], af.coords[:, 1], "-", lw=1.2, label=label)
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Spanwise distributions
# ──────────────────────────────────────────────────────────────────────────────

def plot_span_distributions(
    r_fracs: NDArray[np.float64],
    chords: NDArray[np.float64],
    twists: NDArray[np.float64],
    station_r: NDArray[np.float64] | None = None,
    station_chord: NDArray[np.float64] | None = None,
    station_twist: NDArray[np.float64] | None = None,
):
    """Plot chord and twist vs. span fraction."""
    _require_mpl()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(r_fracs, chords * 1000, "b-", lw=1.5, label="Interpolated")
    if station_r is not None and station_chord is not None:
        ax1.plot(station_r, station_chord * 1000, "ro", ms=7, label="Stations")
    ax1.set_ylabel("Chord [mm]")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Blade Planform Distributions")

    ax2.plot(r_fracs, twists, "r-", lw=1.5, label="Interpolated")
    if station_r is not None and station_twist is not None:
        ax2.plot(station_r, station_twist, "bo", ms=7, label="Stations")
    ax2.set_ylabel("Twist [deg]")
    ax2.set_xlabel("r / R")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# 3‑D surface rendering
# ──────────────────────────────────────────────────────────────────────────────

def plot_mesh_3d(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    title: str = "Propeller Mesh",
    color: str = "steelblue",
    alpha: float = 0.85,
    show_edges: bool = True,
    elev: float = 25.0,
    azim: float = -60.0,
):
    """Render a triangulated surface mesh in a 3‑D Matplotlib window.

    Good for quick sanity‑checks.  For production rendering use PyVista.
    """
    _require_mpl()
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Build polygon list for Poly3DCollection
    polys = vertices[triangles]  # (T, 3, 3)
    mesh = Poly3DCollection(
        polys,
        alpha=alpha,
        facecolor=color,
        edgecolor="k" if show_edges else "none",
        linewidth=0.1 if show_edges else 0,
    )
    ax.add_collection3d(mesh)

    # Auto‑scale axes
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    centres = (mins + maxs) / 2
    span = (maxs - mins).max() / 2 * 1.1
    ax.set_xlim(centres[0] - span, centres[0] + span)
    ax.set_ylim(centres[1] - span, centres[1] + span)
    ax.set_zlim(centres[2] - span, centres[2] + span)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    plt.show()


def plot_blade_sections_3d(
    vertices: NDArray[np.float64],
    n_span: int,
    n_profile: int,
    title: str = "Blade Cross‑Sections",
):
    """Plot the blade's cross‑section curves in 3‑D (wireframe‑style)."""
    _require_mpl()
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    grid = vertices.reshape(n_span, n_profile, 3)

    # Plot every Nth section
    step = max(1, n_span // 15)
    for i in range(0, n_span, step):
        sec = grid[i]
        ax.plot(sec[:, 0], sec[:, 1], sec[:, 2], "b-", lw=0.8, alpha=0.7)

    # Plot a few spanwise lines
    step_p = max(1, n_profile // 8)
    for j in range(0, n_profile, step_p):
        span_line = grid[:, j, :]
        ax.plot(span_line[:, 0], span_line[:, 1], span_line[:, 2],
                "r-", lw=0.4, alpha=0.4)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title(title)
    ax.view_init(elev=20, azim=-45)

    plt.tight_layout()
    plt.show()


def plot_interpolated_profiles(
    interp,
    r_fracs: NDArray[np.float64],
    n_show: int = 8,
    title: str = "Interpolated Airfoil Profiles Along Span",
):
    """Overlay interpolated airfoil shapes at selected span positions."""
    _require_mpl()
    fig, ax = plt.subplots(figsize=(10, 5))

    indices = np.linspace(0, len(r_fracs) - 1, n_show, dtype=int)
    cmap = plt.cm.viridis

    for idx in indices:
        r = r_fracs[idx]
        profile = interp(r)
        colour = cmap(idx / max(1, len(r_fracs) - 1))
        ax.plot(profile[:, 0], profile[:, 1], "-", color=colour, lw=1.2,
                label=f"r/R = {r:.3f}")

    ax.set_aspect("equal")
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
