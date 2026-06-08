"""
hub.py — Hub geometry generator.

Creates a cylindrical hub with optional nose‑cone and tail‑cone
fairings.  The hub mesh is a closed, watertight triangulated surface
that mates cleanly with the blade root sections.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray


# ──────────────────────────────────────────────────────────────────────────────
# Hub mesh generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_hub_mesh(
    hub_radius: float,
    hub_length: float,
    n_circumferential: int = 64,
    n_axial: int = 20,
    nose_cone_length: float | None = None,
    tail_cone_length: float | None = None,
) -> Tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Generate a closed hub mesh centred at the origin.

    The hub axis is the Z‑axis.  The cylindrical section extends from
    ``z = -hub_length/2`` to ``z = +hub_length/2``.  Optional ellipsoidal
    nose/tail cones extend beyond those limits.

    Parameters
    ----------
    hub_radius : float
        Outer radius of the cylindrical section [m].
    hub_length : float
        Axial length of the cylindrical section [m].
    n_circumferential : int
        Points around the circumference.
    n_axial : int
        Points along the cylindrical section.
    nose_cone_length : float, optional
        Length of the front fairing.  Defaults to ``hub_radius``.
    tail_cone_length : float, optional
        Length of the rear fairing.  Defaults to ``0.8 * hub_radius``.

    Returns
    -------
    vertices : (V, 3)  float64
    triangles : (T, 3)  int64
    """
    if nose_cone_length is None:
        nose_cone_length = hub_radius * 1.0
    if tail_cone_length is None:
        tail_cone_length = hub_radius * 0.8

    nc = n_circumferential
    theta = np.linspace(0, 2 * np.pi, nc, endpoint=False)

    all_rings: list[NDArray[np.float64]] = []

    # --- Nose‑cone (ellipsoidal from tip to cylinder start) ----------------
    n_nose = max(6, n_axial // 2)
    z_nose_tip = -hub_length / 2 - nose_cone_length
    for i in range(n_nose):
        t = i / n_nose  # 0 at tip, approaches 1 at cylinder start
        # Ellipse: r = R * sqrt(1 - (1-t)^2)
        r = hub_radius * np.sqrt(1.0 - (1.0 - t) ** 2)
        z = z_nose_tip + t * nose_cone_length
        ring = np.column_stack([r * np.cos(theta), r * np.sin(theta),
                                np.full(nc, z)])
        all_rings.append(ring)

    # --- Cylindrical section -----------------------------------------------
    z_cyl = np.linspace(-hub_length / 2, hub_length / 2, n_axial)
    for z in z_cyl:
        ring = np.column_stack([hub_radius * np.cos(theta),
                                hub_radius * np.sin(theta),
                                np.full(nc, z)])
        all_rings.append(ring)

    # --- Tail‑cone ----------------------------------------------------------
    n_tail = max(6, n_axial // 2)
    z_tail_tip = hub_length / 2 + tail_cone_length
    for i in range(1, n_tail + 1):
        t = i / n_tail  # 0 at cylinder end, 1 at tail tip
        r = hub_radius * np.sqrt(1.0 - t ** 2)
        r = max(r, 0.0)
        z = hub_length / 2 + t * tail_cone_length
        ring = np.column_stack([r * np.cos(theta), r * np.sin(theta),
                                np.full(nc, z)])
        all_rings.append(ring)

    n_rings = len(all_rings)

    # Stack vertices
    vertices_list = []
    for ring in all_rings:
        vertices_list.append(ring)

    # Add nose‑tip apex and tail‑tip apex
    nose_apex = np.array([[0.0, 0.0, z_nose_tip]])
    tail_apex = np.array([[0.0, 0.0, z_tail_tip]])

    ring_verts = np.vstack(vertices_list)  # (n_rings * nc, 3)
    vertices = np.vstack([ring_verts, nose_apex, tail_apex])
    nose_apex_idx = len(ring_verts)
    tail_apex_idx = nose_apex_idx + 1

    # --- Triangulate between adjacent rings --------------------------------
    tris: list[list[int]] = []
    for i in range(n_rings - 1):
        for j in range(nc):
            j_next = (j + 1) % nc
            v00 = i * nc + j
            v01 = i * nc + j_next
            v10 = (i + 1) * nc + j
            v11 = (i + 1) * nc + j_next
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])

    # --- Nose fan (apex → first ring) --------------------------------------
    first_ring_start = 0
    for j in range(nc):
        j_next = (j + 1) % nc
        tris.append([nose_apex_idx, first_ring_start + j_next,
                     first_ring_start + j])

    # --- Tail fan (last ring → apex) ---------------------------------------
    last_ring_start = (n_rings - 1) * nc
    for j in range(nc):
        j_next = (j + 1) % nc
        tris.append([tail_apex_idx, last_ring_start + j,
                     last_ring_start + j_next])

    triangles = np.array(tris, dtype=np.int64)

    return vertices, triangles


# ──────────────────────────────────────────────────────────────────────────────
# Quick self‑test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    verts, tris = generate_hub_mesh(0.06, 0.14)
    print(f"Hub mesh:")
    print(f"  Vertices  : {verts.shape[0]:,}")
    print(f"  Triangles : {tris.shape[0]:,}")
    print(f"  Z range   : [{verts[:,2].min()*1000:.1f}, {verts[:,2].max()*1000:.1f}] mm")
