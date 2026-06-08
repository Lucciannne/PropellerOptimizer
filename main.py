"""
main.py — Entry point for the propeller design tool.

Demonstrates the full pipeline:
  1. Load airfoil database
  2. Define propeller configuration (stations, chord, twist, airfoils)
  3. Build smooth spanwise distributions
  4. Interpolate airfoil profiles along the blade
  5. Generate 3‑D blade mesh
  6. Replicate blades + generate hub
  7. Visualise and export STL

Run with:
    python main.py
"""

from __future__ import annotations

import sys
import time

import numpy as np

# Project modules
from config import load_app_config
from airfoil_loader import (
    list_available_airfoils,
    get_airfoil,
)
from blade_geometry import spanwise_distribution, radial_positions
from airfoil_interp import build_interpolator_from_config
from blade_mesh import generate_blade_mesh, compute_normals
from ga_optimizer import optimize_airfoils
from propeller import assemble_propeller, export_stl
from visualize import (
    plot_airfoils,
    plot_span_distributions,
    plot_mesh_3d,
    plot_blade_sections_3d,
    plot_interpolated_profiles,
)


def banner():
    print("=" * 64)
    print("  PROPELLER GEOMETRY GENERATOR")
    print("  Modular pipeline — airfoil → blade → propeller")
    print("=" * 64)


def main():
    banner()

    # ── 1. Airfoil database ────────────────────────────────────────────────
    available = list_available_airfoils()
    print(f"\n[1] Airfoil database: {len(available)} profiles found.")

    # ── 2. Load configuration ──────────────────────────────────────────────
    app_cfg = load_app_config()
    cfg = app_cfg.propeller
    hub_radius = cfg.resolved_hub_radius()
    ratio = cfg.resolved_d_to_D()
    print(f"\n[2] Loaded configuration:")
    print(f"    Blades       : {cfg.n_blades}")
    print(f"    Radius       : {cfg.radius*1000:.0f} mm")
    print(f"    Hub radius   : {hub_radius*1000:.0f} mm")
    print(f"    d:D (R:r)    : {ratio:.3f}")
    print(f"    Hub length   : {cfg.hub_length*1000:.0f} mm")
    print(f"    Span points  : {cfg.n_span_points}")
    print(f"    Profile pts  : {cfg.n_profile_points}")
    print(f"    Stations     : {len(cfg.stations)}")
    print(f"    Objective    : {app_cfg.performance.objective}")
    print(f"    RPM          : {app_cfg.performance.rpm:.0f}")
    print(f"    V_inf        : {app_cfg.performance.advance_speed:.2f} m/s")
    print(f"    GA verbose   : {app_cfg.optimization.verbose}")
    for s in cfg.stations:
        print(f"      r/R={s.r_frac:.2f}  chord={s.chord*1000:.1f}mm  "
              f"twist={s.twist:.1f}°  airfoil={s.airfoil_name}")

    # ── 3. Optimize station airfoils ───────────────────────────────────────
    if app_cfg.optimization.enabled:
        print(f"\n[3] Optimizing station airfoils with a genetic algorithm...")
        print("    Decision variables: station airfoil_name only; r_frac/chord/twist stay fixed from config.")
        result = optimize_airfoils(cfg, available, app_cfg.optimization, app_cfg.performance)
        cfg = result.config
        print(f"    Initial score : {result.initial_score:.4f}")
        print(f"    Best score    : {result.best_score:.4f}")
        print(f"    Generations   : {result.generations}")
        print(f"    Improvement   : {result.best_score - result.initial_score:.4f}")
        print(f"    Baseline T/Q  : {result.baseline_performance.thrust:.1f} N / {result.baseline_performance.torque:.2f} N·m")
        print(f"    Best T/Q      : {result.best_performance.thrust:.1f} N / {result.best_performance.torque:.2f} N·m")
        print(f"    Best eta      : {result.best_performance.efficiency:.3f}")
        print(f"    Best P       : {result.best_performance.power:.1f} W")
        print("    Best airfoils:")
        for s, name in zip(cfg.stations, result.best_airfoils):
            print(f"      r/R={s.r_frac:.2f}  {name}")
    else:
        print(f"\n[3] Optimization disabled in config.")

    # ── 4. Load & verify station airfoils ──────────────────────────────────
    print(f"\n[4] Loading station airfoils...")
    station_airfoils = []
    for s in cfg.stations:
        af = get_airfoil(s.airfoil_name, n_resample=cfg.n_profile_points)
        station_airfoils.append(af)
        print(f"    ✓ {s.airfoil_name:20s}  →  {af.coords.shape[0]} points")

    # ── 5. Spanwise distributions ──────────────────────────────────────────
    print(f"\n[5] Computing spanwise distributions...")
    r_fracs, chords, twists = spanwise_distribution(cfg)
    radii = radial_positions(cfg, r_fracs)
    print(f"    r/R   : [{r_fracs[0]:.4f} … {r_fracs[-1]:.4f}]")
    print(f"    Chord : [{chords.min()*1000:.1f} … {chords.max()*1000:.1f}] mm")
    print(f"    Twist : [{twists.min():.1f}° … {twists.max():.1f}°]")

    # ── 6. Build airfoil interpolator ──────────────────────────────────────
    print(f"\n[6] Building airfoil interpolator...")
    interp = build_interpolator_from_config(cfg)
    mid_r = 0.5 * (r_fracs[0] + r_fracs[-1])
    mid_profile = interp(mid_r)
    print(f"    Test profile at r/R={mid_r:.3f}: shape={mid_profile.shape}")

    # ── 7. Generate blade mesh ─────────────────────────────────────────────
    print(f"\n[7] Generating single-blade mesh...")
    t0 = time.perf_counter()
    blade_verts, blade_tris = generate_blade_mesh(cfg, interp)
    dt = time.perf_counter() - t0
    print(f"    Vertices  : {blade_verts.shape[0]:,}")
    print(f"    Triangles : {blade_tris.shape[0]:,}")
    print(f"    Time      : {dt*1000:.0f} ms")

    # ── 8. Assemble full propeller ─────────────────────────────────────────
    print(f"\n[8] Assembling full propeller ({cfg.n_blades} blades + hub)...")
    t0 = time.perf_counter()
    verts, tris, normals = assemble_propeller(cfg)
    dt = time.perf_counter() - t0
    print(f"    Total vertices  : {verts.shape[0]:,}")
    print(f"    Total triangles : {tris.shape[0]:,}")
    print(f"    Time            : {dt*1000:.0f} ms")

    # ── 9. Export STL ──────────────────────────────────────────────────────
    stl_path = "propeller.stl"
    print(f"\n[9] Exporting to {stl_path}...")
    export_stl(stl_path, verts, tris, normals)

    # ── 10. Visualise ──────────────────────────────────────────────────────
    print(f"\n[10] Launching visualisation windows...")
    print("    Close each plot window to proceed to the next.\n")

    try:
        # 9a — Station airfoil profiles
        plot_airfoils(station_airfoils, title="Station Airfoil Profiles")

        # 9b — Interpolated profiles along the span
        plot_interpolated_profiles(interp, r_fracs, n_show=8)

        # 9c — Chord & twist distributions
        st_r = np.array([s.r_frac for s in cfg.stations])
        st_c = np.array([s.chord for s in cfg.stations])
        st_t = np.array([s.twist for s in cfg.stations])
        plot_span_distributions(r_fracs, chords, twists, st_r, st_c, st_t)

        # 9d — Blade cross‑sections 3‑D
        plot_blade_sections_3d(
            blade_verts,
            n_span=cfg.n_span_points,
            n_profile=blade_verts.shape[0] // cfg.n_span_points,
        )

        # 9e — Full propeller 3‑D mesh
        plot_mesh_3d(verts, tris, title="Complete Propeller", show_edges=False)

    except ImportError:
        print("    [!] matplotlib not available — skipping plots.")
    except Exception as e:
        print(f"    [!] Visualisation error: {e}")

    print("\n✓ Done.")


if __name__ == "__main__":
    main()
