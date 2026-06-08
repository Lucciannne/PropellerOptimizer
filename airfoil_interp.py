"""
airfoil_interp.py — Smooth interpolation between airfoil profiles along the blade span.

Given a set of *key* airfoil profiles assigned to specific radial stations,
this module produces a blended profile at any intermediate spanwise position.

**Algorithm**

1. Every key airfoil is resampled to the same number of points (via
   ``airfoil_loader.resample_airfoil``), so all profiles share a common
   parametric index.
2. At each query span‐position we identify the two bracketing key stations
   and compute a local blend parameter ``t ∈ [0, 1]``.
3. The blended profile is produced by linearly (or optionally cubically)
   interpolating the (x, y) coordinates point‐by‐point.

Because the profiles are already arc‐length / cosine resampled and share the
same parametric grid, the interpolation preserves smoothness and avoids the
kinks that naive approaches produce.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from airfoil_loader import Airfoil, get_airfoil, resample_airfoil
from config import PropellerConfig


# ──────────────────────────────────────────────────────────────────────────────
# Core interpolation engine
# ──────────────────────────────────────────────────────────────────────────────

class AirfoilInterpolator:
    """Interpolate between key airfoil profiles along a 1‑D parameter (span).

    Parameters
    ----------
    key_positions : sequence of float
        Ordered scalar positions (e.g. ``r_frac``) where key airfoils live.
    key_airfoils : sequence of Airfoil
        Corresponding airfoil objects — **must all have the same number of
        coordinate points** (call ``resample_airfoil`` first).
    method : str
        ``"linear"`` or ``"pchip"`` (monotone cubic).
    """

    def __init__(
        self,
        key_positions: List[float],
        key_airfoils: List[Airfoil],
        method: str = "pchip",
    ):
        if len(key_positions) != len(key_airfoils):
            raise ValueError("Mismatch between positions and airfoils")
        if len(key_positions) < 2:
            raise ValueError("Need at least 2 key airfoils for interpolation")

        n_pts = key_airfoils[0].coords.shape[0]
        for af in key_airfoils:
            if af.coords.shape[0] != n_pts:
                raise ValueError(
                    f"All key airfoils must have the same point count. "
                    f"Got {af.coords.shape[0]} vs expected {n_pts}."
                )

        self._positions = np.array(key_positions, dtype=np.float64)
        self._method = method

        # Stack all profiles into a (K, N, 2) array
        #   K = number of key profiles
        #   N = points per profile
        self._profiles = np.stack([af.coords for af in key_airfoils])  # (K, N, 2)
        self._names = [af.name for af in key_airfoils]
        self._n_pts = n_pts

        # Pre‑build per‑coordinate PCHIP interpolators if requested
        self._interp_x: Optional[List[PchipInterpolator]] = None
        self._interp_y: Optional[List[PchipInterpolator]] = None

        if method == "pchip" and len(key_positions) >= 2:
            self._build_pchip()

    # ------------------------------------------------------------------ build
    def _build_pchip(self):
        """Pre‑compute PCHIP interpolators for every point index."""
        K = len(self._positions)
        N = self._n_pts
        self._interp_x = []
        self._interp_y = []
        for i in range(N):
            xs = self._profiles[:, i, 0]  # x‑coord of point i across all keys
            ys = self._profiles[:, i, 1]
            self._interp_x.append(PchipInterpolator(self._positions, xs))
            self._interp_y.append(PchipInterpolator(self._positions, ys))

    # --------------------------------------------------------------- evaluate
    def __call__(self, t: float) -> NDArray[np.float64]:
        """Return the interpolated (N, 2) profile at position *t*."""
        t = float(np.clip(t, self._positions[0], self._positions[-1]))

        if self._method == "pchip" and self._interp_x is not None:
            xs = np.array([ix(t) for ix in self._interp_x])
            ys = np.array([iy(t) for iy in self._interp_y])
            return np.column_stack([xs, ys])

        # Fallback: linear interpolation
        idx = int(np.searchsorted(self._positions, t, side="right")) - 1
        idx = max(0, min(idx, len(self._positions) - 2))
        t0, t1 = self._positions[idx], self._positions[idx + 1]
        dt = t1 - t0
        alpha = 0.0 if dt < 1e-15 else (t - t0) / dt
        return (1.0 - alpha) * self._profiles[idx] + alpha * self._profiles[idx + 1]

    def batch(self, ts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate at many positions.  Returns (len(ts), N, 2)."""
        return np.array([self(t) for t in ts])


# ──────────────────────────────────────────────────────────────────────────────
# Convenience builder from PropellerConfig
# ──────────────────────────────────────────────────────────────────────────────

def build_interpolator_from_config(
    cfg: PropellerConfig,
    method: str = "pchip",
) -> AirfoilInterpolator:
    """Create an `AirfoilInterpolator` directly from a `PropellerConfig`.

    Each station's airfoil is loaded, normalised, and resampled to
    ``cfg.n_profile_points`` before constructing the interpolator.
    """
    positions: List[float] = []
    airfoils: List[Airfoil] = []

    for station in cfg.stations:
        af = get_airfoil(station.airfoil_name, n_resample=cfg.n_profile_points)
        positions.append(station.r_frac)
        airfoils.append(af)

    return AirfoilInterpolator(positions, airfoils, method=method)


# ──────────────────────────────────────────────────────────────────────────────
# Quick self‑test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import default_propeller

    cfg = default_propeller()
    interp = build_interpolator_from_config(cfg)

    # Sample at 5 span positions
    test_r = np.linspace(cfg.stations[0].r_frac, cfg.stations[-1].r_frac, 5)
    for r in test_r:
        profile = interp(r)
        print(f"r_frac={r:.3f}  →  profile shape={profile.shape}  "
              f"x∈[{profile[:,0].min():.4f}, {profile[:,0].max():.4f}]  "
              f"y∈[{profile[:,1].min():.4f}, {profile[:,1].max():.4f}]")
