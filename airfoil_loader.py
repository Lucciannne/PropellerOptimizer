"""
airfoil_loader.py — Parse, normalise, and resample standard airfoil .dat files.

Supports the two dominant formats found in the UIUC airfoil database:

1. **Selig format** (most common)
   - Line 1: airfoil name
   - Lines 2+: ``x  y`` pairs tracing **upper surface TE → LE**, then
     **lower surface LE → TE** in one continuous loop.

2. **Lednicer format**
   - Line 1: airfoil name
   - Line 2: ``n_upper  n_lower`` (point counts)
   - Blank separator line between upper and lower sections.

The loader auto‐detects the format and always returns coordinates in the
Selig convention (closed loop, upper TE → LE → lower TE).

All profiles are optionally resampled to a uniform number of points using
cosine‐spaced arc‐length parametrisation so that downstream interpolation
between different airfoils is well‐conditioned.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from config import AIRFOIL_DIR


# ──────────────────────────────────────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Airfoil:
    """Parsed airfoil profile.

    Attributes
    ----------
    name : str
        Human‐readable name from the .dat header.
    raw_coords : NDArray[np.float64]
        Original (N, 2) coordinate array exactly as parsed.
    coords : NDArray[np.float64]
        Normalised (M, 2) array — chord‐normalised, centred at LE,
        with the trailing edge at x = 1.  If resampled, M = n_resample.
    upper : NDArray[np.float64]
        Upper‐surface points (K, 2) ordered LE → TE, x ascending.
    lower : NDArray[np.float64]
        Lower‐surface points (K, 2) ordered LE → TE, x ascending.
    """
    name: str
    raw_coords: NDArray[np.float64]
    coords: NDArray[np.float64]
    upper: NDArray[np.float64]
    lower: NDArray[np.float64]


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _is_number(token: str) -> bool:
    """Check if a whitespace‐stripped token looks like a float."""
    try:
        float(token)
        return True
    except ValueError:
        return False


def _parse_dat_lines(lines: List[str]) -> Tuple[str, NDArray[np.float64]]:
    """Parse a .dat file's text lines and return (name, coords).

    Handles both Selig and Lednicer layouts automatically.
    """
    # --- strip BOM, trailing whitespace, blank lines at end ---
    cleaned: List[str] = []
    for ln in lines:
        ln = ln.strip("\ufeff\r\n")
        cleaned.append(ln)
    while cleaned and cleaned[-1].strip() == "":
        cleaned.pop()

    if not cleaned:
        raise ValueError("Empty airfoil file")

    # Line 0 is always the name
    name = cleaned[0].strip()

    # Gather all numeric (x, y) pairs
    data_lines: List[str] = cleaned[1:]

    # Detect Lednicer: line after name has two numbers that look like
    # point‐counts (both >1 and integer‐valued) — e.g. "  33.    33."
    is_lednicer = False
    if data_lines:
        tokens = data_lines[0].split()
        if len(tokens) == 2 and all(_is_number(t) for t in tokens):
            a, b = float(tokens[0]), float(tokens[1])
            if a == int(a) and b == int(b) and a > 1 and b > 1:
                is_lednicer = True

    coords: List[List[float]] = []
    for ln in data_lines:
        parts = ln.split()
        if len(parts) < 2:
            continue  # blank / separator line
        if not (_is_number(parts[0]) and _is_number(parts[1])):
            continue
        x, y = float(parts[0]), float(parts[1])
        # Skip the Lednicer point‐count line itself
        if is_lednicer and x > 1.5:
            continue
        coords.append([x, y])

    arr = np.array(coords, dtype=np.float64)
    if arr.shape[0] < 4:
        raise ValueError(f"Airfoil '{name}' has only {arr.shape[0]} usable points")

    # If Lednicer, the data comes as upper (LE→TE) then lower (LE→TE).
    # Convert to Selig order: upper TE→LE  then  lower LE→TE.
    if is_lednicer:
        # Find the split — look for the point closest to LE that repeats
        le_idx = np.argmin(arr[:, 0])
        # Upper: start → le_idx, reversed to TE→LE
        upper = arr[: le_idx + 1][::-1]
        lower = arr[le_idx + 1:]
        arr = np.vstack([upper, lower])

    return name, arr


def _normalise(coords: NDArray[np.float64]) -> NDArray[np.float64]:
    """Translate so LE is at origin, scale so chord = 1, derotate."""
    le_idx = int(np.argmin(coords[:, 0]))
    le = coords[le_idx].copy()

    # Shift LE to origin
    pts = coords - le

    # Chord vector = average of first and last point (TE top / TE bottom)
    te = 0.5 * (pts[0] + pts[-1])
    chord = float(np.linalg.norm(te))
    if chord < 1e-12:
        chord = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    if chord < 1e-12:
        raise ValueError("Degenerate airfoil — zero chord")

    # Scale
    pts /= chord

    # De‐rotate so chord line is along x‐axis
    angle = np.arctan2(te[1], te[0])
    c, s = np.cos(-angle), np.sin(-angle)
    rot = np.array([[c, -s], [s, c]])
    pts = (rot @ pts.T).T

    return pts


def _split_surfaces(coords: NDArray[np.float64]):
    """Split a Selig‐ordered profile into upper and lower, both LE→TE."""
    le_idx = int(np.argmin(coords[:, 0]))

    upper = coords[: le_idx + 1][::-1]  # reverse so LE → TE
    lower = coords[le_idx:]

    return upper, lower


# ──────────────────────────────────────────────────────────────────────────────
# Resampling
# ──────────────────────────────────────────────────────────────────────────────

def _arc_length_param(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return cumulative arc‐length parameter ∈ [0, 1] for a point sequence."""
    diffs = np.diff(pts, axis=0)
    seg = np.sqrt((diffs ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-15:
        return np.linspace(0, 1, len(pts))
    return s / total


def _resample_curve(pts: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    """Resample a 2‐D curve to *n* points using cubic‐spline on arc‐length.

    End‐point clamping keeps LE and TE exactly.
    """
    if len(pts) < 3:
        return pts.copy()
    s = _arc_length_param(pts)

    # Remove duplicate s‐values (can happen at LE cusp)
    mask = np.concatenate([[True], np.diff(s) > 1e-14])
    s = s[mask]
    pts = pts[mask]

    cs_x = CubicSpline(s, pts[:, 0], bc_type="clamped")
    cs_y = CubicSpline(s, pts[:, 1], bc_type="clamped")

    # cosine spacing — denser near LE and TE
    beta = np.linspace(0, np.pi, n)
    s_new = 0.5 * (1.0 - np.cos(beta))

    x_new = cs_x(s_new)
    y_new = cs_y(s_new)
    return np.column_stack([x_new, y_new])


def resample_airfoil(af: Airfoil, n_points: int) -> Airfoil:
    """Return a new Airfoil with both surfaces resampled to *n_points* each.

    The concatenated `coords` array will have ``2*n_points - 1`` rows
    (the LE point is shared).
    """
    n_half = n_points // 2
    upper_r = _resample_curve(af.upper, n_half)
    lower_r = _resample_curve(af.lower, n_half)

    # Rebuild Selig order: upper TE→LE  then  lower LE→TE
    coords = np.vstack([upper_r[::-1], lower_r[1:]])

    return Airfoil(
        name=af.name,
        raw_coords=af.raw_coords,
        coords=coords,
        upper=upper_r,
        lower=lower_r,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def load_airfoil(filepath: str | Path) -> Airfoil:
    """Load a single .dat file and return a normalised `Airfoil`.

    Parameters
    ----------
    filepath : str or Path
        Full path or path relative to ``AIRFOIL_DIR``.
    """
    filepath = Path(filepath)
    if not filepath.is_absolute():
        filepath = Path(AIRFOIL_DIR) / filepath
    if not filepath.suffix:
        filepath = filepath.with_suffix(".dat")

    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    name, raw = _parse_dat_lines(lines)
    normed = _normalise(raw)
    upper, lower = _split_surfaces(normed)

    return Airfoil(
        name=name,
        raw_coords=raw,
        coords=normed,
        upper=upper,
        lower=lower,
    )


def load_airfoil_by_name(name: str) -> Airfoil:
    """Convenience: load by stem name (e.g. ``"naca2412"``)."""
    return load_airfoil(Path(AIRFOIL_DIR) / f"{name}.dat")


def list_available_airfoils() -> List[str]:
    """Return sorted list of airfoil stem names available in the database."""
    return sorted(
        p.stem
        for p in Path(AIRFOIL_DIR).glob("*.dat")
    )


# ──────────────────────────────────────────────────────────────────────────────
# Airfoil catalogue (lazy-loaded cache)
# ──────────────────────────────────────────────────────────────────────────────

_CACHE: Dict[str, Airfoil] = {}


def get_airfoil(name: str, n_resample: Optional[int] = None) -> Airfoil:
    """Retrieve an airfoil by name, with optional resampling.

    Results are cached so repeated calls are free.
    """
    key = f"{name}__n{n_resample}"
    if key not in _CACHE:
        af = load_airfoil_by_name(name)
        if n_resample is not None:
            af = resample_airfoil(af, n_resample)
        _CACHE[key] = af
    return _CACHE[key]


# ──────────────────────────────────────────────────────────────────────────────
# Quick self‐test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    available = list_available_airfoils()
    print(f"Found {len(available)} airfoils in database.")
    print(f"First 10: {available[:10]}")

    # Load one and print stats
    af = load_airfoil_by_name("clarky")
    print(f"\nLoaded: {af.name}")
    print(f"  Raw points : {af.raw_coords.shape[0]}")
    print(f"  Normalised : {af.coords.shape[0]}")
    print(f"  Upper pts  : {af.upper.shape[0]}")
    print(f"  Lower pts  : {af.lower.shape[0]}")
    print(f"  x range    : [{af.coords[:,0].min():.6f}, {af.coords[:,0].max():.6f}]")
    print(f"  y range    : [{af.coords[:,1].min():.6f}, {af.coords[:,1].max():.6f}]")

    # Resample and verify
    af2 = resample_airfoil(af, 160)
    print(f"\nResampled to 160 → coords shape: {af2.coords.shape}")
    print(f"  Upper pts  : {af2.upper.shape[0]}")
    print(f"  Lower pts  : {af2.lower.shape[0]}")

    # Attempt to load every airfoil to validate the parser
    print("\nBatch-loading all airfoils...")
    ok, fail = 0, 0
    for stem in available:
        try:
            load_airfoil_by_name(stem)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  FAIL: {stem} — {e}")
    print(f"Loaded {ok}/{ok + fail} successfully.")
