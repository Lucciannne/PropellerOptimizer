"""
propeller.py — Full propeller assembly: circular blade pattern + hub.

Combines the single‑blade mesh with rotational copies and a hub mesh
to produce the complete propeller geometry.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from airfoil_interp import AirfoilInterpolator, build_interpolator_from_config
from blade_mesh import compute_normals, generate_blade_mesh
from config import PropellerConfig
from hub import generate_hub_mesh


# ──────────────────────────────────────────────────────────────────────────────
# Rotation helper
# ──────────────────────────────────────────────────────────────────────────────

def _rotation_matrix_z(angle_rad: float) -> NDArray[np.float64]:
    """3×3 rotation matrix about the Z‑axis (propeller axis)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [ c, -s, 0.0],
        [ s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Assembly
# ──────────────────────────────────────────────────────────────────────────────

def assemble_propeller(
    cfg: PropellerConfig,
) -> Tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """Build the complete propeller mesh (blades + hub).

    Parameters
    ----------
    cfg : PropellerConfig

    Returns
    -------
    vertices   : (V, 3) float64
    triangles  : (T, 3) int64
    normals    : (V, 3) float64   per‑vertex normals
    """
    interp = build_interpolator_from_config(cfg)

    # === Single blade ======================================================
    blade_verts, blade_tris = generate_blade_mesh(cfg, interp)

    # === Replicate around Z‑axis ===========================================
    all_verts: list[NDArray[np.float64]] = []
    all_tris: list[NDArray[np.int64]] = []
    offset = 0

    for k in range(cfg.n_blades):
        angle = 2.0 * np.pi * k / cfg.n_blades
        rot = _rotation_matrix_z(angle)

        rotated = (rot @ blade_verts.T).T
        all_verts.append(rotated)
        all_tris.append(blade_tris + offset)
        offset += rotated.shape[0]

    # === Hub ===============================================================
    hub_radius = cfg.resolved_hub_radius()
    hub_verts, hub_tris = generate_hub_mesh(
        hub_radius=hub_radius,
        hub_length=cfg.hub_length,
        n_circumferential=max(48, cfg.n_profile_points // 2),
    )
    all_verts.append(hub_verts)
    all_tris.append(hub_tris + offset)

    # === Concat =============================================================
    vertices = np.vstack(all_verts)
    triangles = np.vstack(all_tris)
    normals = compute_normals(vertices, triangles)

    return vertices, triangles, normals


# ──────────────────────────────────────────────────────────────────────────────
# STL export (binary)
# ──────────────────────────────────────────────────────────────────────────────

def export_stl(
    filepath: str,
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    normals: NDArray[np.float64] | None = None,
) -> None:
    """Write the mesh to a binary STL file.

    Parameters
    ----------
    filepath : str
        Output path (e.g. ``"propeller.stl"``).
    vertices, triangles : arrays from ``assemble_propeller``.
    normals : optional per‑vertex normals (face normals are recomputed).
    """
    import struct

    n_tris = triangles.shape[0]
    header = b"\x00" * 80
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_tris))
        for tri in triangles:
            v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            n = np.cross(v1 - v0, v2 - v0)
            nl = np.linalg.norm(n)
            if nl > 1e-15:
                n /= nl
            f.write(struct.pack("<3f", *n))
            f.write(struct.pack("<3f", *v0))
            f.write(struct.pack("<3f", *v1))
            f.write(struct.pack("<3f", *v2))
            f.write(struct.pack("<H", 0))  # attribute byte count

    print(f"Wrote {n_tris:,} triangles to {filepath}")


# ──────────────────────────────────────────────────────────────────────────────
# Quick self‑test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import default_propeller

    cfg = default_propeller()
    verts, tris, normals = assemble_propeller(cfg)

    print(f"Full propeller ({cfg.n_blades} blades + hub):")
    print(f"  Vertices  : {verts.shape[0]:,}")
    print(f"  Triangles : {tris.shape[0]:,}")
    print(f"  Bbox X    : [{verts[:,0].min()*1000:.1f}, {verts[:,0].max()*1000:.1f}] mm")
    print(f"  Bbox Y    : [{verts[:,1].min()*1000:.1f}, {verts[:,1].max()*1000:.1f}] mm")
    print(f"  Bbox Z    : [{verts[:,2].min()*1000:.1f}, {verts[:,2].max()*1000:.1f}] mm")

    export_stl("propeller.stl", verts, tris, normals)
