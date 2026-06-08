"""
blade_mesh.py — 3‑D surface mesh generation for a single propeller blade.

Takes the outputs of ``blade_geometry`` (chord, twist, radii) and
``airfoil_interp`` (blended 2‑D profiles) and assembles them into a 3‑D
triangulated surface mesh suitable for visualisation and, later, for
CFD / BEM analysis.

Coordinate system (right‑hand, propeller‑centric)
--------------------------------------------------
* **Z‑axis** — propeller rotation axis (direction of advance).
* **X / Y**  — radial / tangential in the rotor plane.
* Blade span extends along the +X direction at azimuth = 0.

Pipeline
--------
1. For each span station, obtain the 2‑D airfoil profile (already
   resampled to a uniform point count).
2. Scale by the local chord, rotate by the local twist (about the
   span/radial axis), and translate to the correct radial position.
3. Stack the resulting 3‑D cross‑sections into a structured quad grid,
   then split each quad into two triangles.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from airfoil_interp import AirfoilInterpolator, build_interpolator_from_config
from blade_geometry import radial_positions, spanwise_distribution
from config import PropellerConfig


# ──────────────────────────────────────────────────────────────────────────────
# Core mesh builder
# ──────────────────────────────────────────────────────────────────────────────

def _transform_profile(
    profile_2d: NDArray[np.float64],
    chord: float,
    twist_deg: float,
    radius: float,
) -> NDArray[np.float64]:
    """Place a 2‑D airfoil profile into 3‑D blade space.

    Steps
    -----
    1. Scale (x, y) by ``chord``.
    2. Shift so the quarter‑chord point sits at the spanwise axis.
    3. Rotate about the radial (X) axis by ``twist_deg``.
    4. Translate radially outward along +X by ``radius``.

    Returns shape ``(N, 3)`` — columns are (X, Y, Z).
    """
    n = profile_2d.shape[0]
    pts = np.zeros((n, 3), dtype=np.float64)

    # Chord‑scaled profile in the Y‑Z plane, centred at quarter chord
    x2d = profile_2d[:, 0] * chord
    y2d = profile_2d[:, 1] * chord

    # Shift so quarter‑chord is at origin (chordwise)
    x2d -= 0.25 * chord

    # Apply twist rotation about X‑axis (radial axis)
    twist_rad = np.deg2rad(twist_deg)
    cos_t = np.cos(twist_rad)
    sin_t = np.sin(twist_rad)

    # Map: profile x → blade Y (tangential), profile y → blade Z (axial)
    pts[:, 1] = x2d * cos_t - y2d * sin_t   # Y
    pts[:, 2] = x2d * sin_t + y2d * cos_t   # Z

    # Radial position
    pts[:, 0] = radius

    return pts


def _blend_section_to_hub_cylinder(
    section_xyz: NDArray[np.float64],
    hub_radius: float,
    blend_weight: float,
) -> NDArray[np.float64]:
    """Blend a blade section onto the hub cylinder in the X-Y plane.

    ``blend_weight`` in [0, 1]:
      * 0 -> unchanged section
      * 1 -> section projected to radius = hub_radius
    """
    if blend_weight <= 1e-12:
        return section_xyz

    out = section_xyz.copy()
    theta = np.arctan2(section_xyz[:, 1], section_xyz[:, 0])
    rho = np.linalg.norm(section_xyz[:, :2], axis=1)
    rho_blend = (1.0 - blend_weight) * rho + blend_weight * hub_radius

    out[:, 0] = rho_blend * np.cos(theta)
    out[:, 1] = rho_blend * np.sin(theta)
    return out


def generate_blade_mesh(
    cfg: PropellerConfig,
    interp: AirfoilInterpolator | None = None,
) -> Tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Generate a triangulated surface mesh for one blade.

    Parameters
    ----------
    cfg : PropellerConfig
    interp : AirfoilInterpolator, optional
        If not provided, one is built from ``cfg``.

    Returns
    -------
    vertices : (V, 3) float64
        Vertex positions.
    triangles : (T, 3) int64
        Triangle connectivity (vertex indices, 0‑based).
    """
    if interp is None:
        interp = build_interpolator_from_config(cfg)

    r_fracs, chords, twists = spanwise_distribution(cfg)
    radii = radial_positions(cfg, r_fracs)
    n_span = len(r_fracs)

    hub_radius = cfg.resolved_hub_radius()
    blend_length = cfg.resolved_hub_blend_length(root_chord=float(chords[0]))

    # Smoothly fade from hub-projected root to free blade shape.
    blend_weights = np.zeros_like(radii)
    if blend_length > 1e-12:
        s = np.clip((radii - radii[0]) / blend_length, 0.0, 1.0)
        smoothstep = s * s * (3.0 - 2.0 * s)
        blend_weights = 1.0 - smoothstep

    # Collect transformed cross‑sections
    sections: list[NDArray[np.float64]] = []
    for i in range(n_span):
        profile_2d = interp(r_fracs[i])  # (N, 2)
        sec_3d = _transform_profile(profile_2d, chords[i], twists[i], radii[i])
        sec_3d = _blend_section_to_hub_cylinder(
            sec_3d,
            hub_radius=hub_radius,
            blend_weight=float(blend_weights[i]),
        )
        sections.append(sec_3d)

    n_profile = sections[0].shape[0]

    # Stack into structured grid  (n_span × n_profile × 3)
    grid = np.stack(sections)  # (S, P, 3)

    # Flatten vertices
    vertices = grid.reshape(-1, 3)

    # Build triangle connectivity
    # Each quad (i,j)→(i+1,j)→(i+1,j+1)→(i,j+1) → 2 triangles
    tris: list[list[int]] = []
    for i in range(n_span - 1):
        for j in range(n_profile - 1):
            v00 = i * n_profile + j
            v10 = (i + 1) * n_profile + j
            v11 = (i + 1) * n_profile + (j + 1)
            v01 = i * n_profile + (j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])

    triangles = np.array(tris, dtype=np.int64)
    return vertices, triangles


def compute_normals(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Compute per‑vertex normals by averaging face normals."""
    normals = np.zeros_like(vertices)
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    # Accumulate onto each vertex
    for k in range(3):
        np.add.at(normals, triangles[:, k], face_normals)
    # Normalise
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-15] = 1.0
    normals /= norms
    return normals


# ──────────────────────────────────────────────────────────────────────────────
# Quick self‑test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import default_propeller

    cfg = default_propeller()
    verts, tris = generate_blade_mesh(cfg)
    normals = compute_normals(verts, tris)

    print(f"Single blade mesh:")
    print(f"  Vertices  : {verts.shape[0]:,}")
    print(f"  Triangles : {tris.shape[0]:,}")
    print(f"  Normals   : {normals.shape}")
    print(f"  Bbox X    : [{verts[:,0].min()*1000:.1f}, {verts[:,0].max()*1000:.1f}] mm")
    print(f"  Bbox Y    : [{verts[:,1].min()*1000:.1f}, {verts[:,1].max()*1000:.1f}] mm")
    print(f"  Bbox Z    : [{verts[:,2].min()*1000:.1f}, {verts[:,2].max()*1000:.1f}] mm")
