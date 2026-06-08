"""
config.py — Central configuration and data structures for the propeller design tool.

All units are SI unless noted otherwise:
  - Lengths in metres
  - Angles in degrees (converted internally to radians where needed)
  - Rotational speed in RPM (converted to rad/s internally)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
AIRFOIL_DIR = os.path.join(PROJECT_ROOT, "airfoils")

# ---------------------------------------------------------------------------
# Blade‐station descriptor
# ---------------------------------------------------------------------------

@dataclass
class BladeStation:
    """Defines one radial cross‐section ('station') along the propeller blade.

    Attributes
    ----------
    r_frac : float
        Fractional radial position along the blade  (0 = hub junction, 1 = tip).
    chord : float
        Chord length at this station [m].
    twist : float
        Geometric twist (pitch angle) at this station [deg].
        Positive = leading edge rotated toward the direction of advance.
    airfoil_name : str
        Name (filename stem) of the airfoil .dat file to use at this station.
        E.g. ``"naca2412"`` will look for ``airfoils/naca2412.dat``.
    """
    r_frac: float
    chord: float
    twist: float
    airfoil_name: str


# ---------------------------------------------------------------------------
# Propeller descriptor
# ---------------------------------------------------------------------------

@dataclass
class PropellerConfig:
    """Full propeller definition used by the meshing pipeline.

    Attributes
    ----------
    n_blades : int
        Number of blades.
    radius : float
        Propeller radius (hub centre to blade tip) [m].
    hub_radius : float, optional
        Hub outer radius [m].  Used when ``d_to_D`` is not provided.
    d_to_D : float, optional
        Radius ratio ``R_prop / R_hub``. When set, it overrides
        ``hub_radius`` and the hub size automatically tracks prop radius.
    hub_length : float
        Axial length of the hub cylinder [m].
    hub_blend_length : float, optional
        Radial blend length [m] used to smoothly blend blade roots into
        the hub cylinder. If ``None``, a value is estimated from root chord.
    stations : list[BladeStation]
        Ordered list of blade stations from root to tip.
        Must contain ≥ 2 entries with ``r_frac`` spanning the range
        [resolved_hub_radius/radius ... 1.0].
    n_span_points : int
        Number of span‐wise interpolation steps between stations
        (controls mesh density along the blade span).
    n_profile_points : int
        Number of points each airfoil profile is resampled to
        (all profiles must have the same count for interpolation).
    """
    n_blades: int = 3
    radius: float = 0.5
    hub_radius: float = 0.06
    d_to_D: Optional[float] = None
    hub_length: float = 0.12
    hub_blend_length: Optional[float] = None
    stations: List[BladeStation] = field(default_factory=list)
    n_span_points: int = 60
    n_profile_points: int = 120

    def resolved_hub_radius(self) -> float:
        """Return hub radius [m] derived from either hub_radius or d_to_D."""
        radius = float(self.radius)
        if radius <= 0.0:
            raise ValueError("radius must be > 0")

        if self.d_to_D is not None:
            ratio = float(self.d_to_D)
            if ratio <= 1.0:
                raise ValueError("d_to_D must be > 1.0 (R_prop / R_hub)")
            hub_radius = radius / ratio
        else:
            hub_radius = float(self.hub_radius)

        if hub_radius <= 0.0:
            raise ValueError("Hub radius must be > 0")
        if hub_radius >= radius:
            raise ValueError("Hub radius must be smaller than propeller radius")

        return hub_radius

    def hub_radius_fraction(self) -> float:
        """Return hub radius fraction R_hub / R_prop."""
        return self.resolved_hub_radius() / float(self.radius)

    def resolved_d_to_D(self) -> float:
        """Return the active radius ratio R_prop / R_hub."""
        return float(self.radius) / self.resolved_hub_radius()

    def resolved_hub_blend_length(self, root_chord: Optional[float] = None) -> float:
        """Return radial blend length [m] for hub-root transition."""
        if self.hub_blend_length is not None:
            return max(0.0, float(self.hub_blend_length))

        if root_chord is None:
            return 0.0

        # Default blend scales with root section size.
        return max(0.0, 0.6 * float(root_chord))


@dataclass
class OptimizationConfig:
    """Genetic search settings for airfoil optimization."""

    enabled: bool = True
    verbose: int = 3
    population_size: int = 24
    max_generations: int = 40
    patience: int = 8
    elite_count: int = 4
    tournament_size: int = 3
    mutation_rate: float = 0.25
    crossover_rate: float = 0.85
    required_improvement: float = 0.05
    target_score: float = 1.05
    random_seed: int = 7
    root_thickness_target: float = 0.18
    tip_thickness_target: float = 0.08
    root_camber_target: float = 0.03
    tip_camber_target: float = 0.01
    thickness_weight: float = 0.65
    camber_weight: float = 0.20
    te_gap_weight: float = 0.10
    smoothness_weight: float = 0.05
    candidate_airfoils: Optional[List[str]] = None


@dataclass
class PerformanceConfig:
    """Operating-point and BEM settings used to score candidate blades."""

    objective: str = "efficiency"
    rpm: float = 2200.0
    advance_speed: float = 8.0
    air_density: float = 1.225
    dynamic_viscosity: float = 1.81e-5
    min_advance_speed: float = 0.5
    annuli: int = 36
    max_iterations: int = 60
    tolerance: float = 1e-6
    relaxation: float = 0.35
    root_cutout_fraction: float = 0.0
    include_tip_loss: bool = True
    include_root_loss: bool = True
    power_penalty_weight: float = 0.0
    cl_alpha_scale: float = 1.0
    cl_slope_scale: float = 0.95
    alpha0_camber_scale_deg: float = 20.0
    cl_stall_deg: float = 14.0
    cd0_base: float = 0.008
    cd0_thickness_weight: float = 0.06
    cd0_camber_weight: float = 0.08
    cd0_te_gap_weight: float = 0.20
    cd2_factor: float = 0.010
    stall_softening: float = 0.65
    minimum_thrust_ratio: float = 0.90
    minimum_efficiency_ratio: float = 0.0
    thrust_target_n: Optional[float] = None


@dataclass
class AppConfig:
    """Top-level application configuration."""

    propeller: PropellerConfig
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)


def default_propeller() -> PropellerConfig:
    """Return a sensible default 3‐blade propeller for quick testing."""
    return PropellerConfig(
        n_blades=3,
        radius=0.50,
        hub_radius=0.06,
        d_to_D=0.50 / 0.06,
        hub_length=0.14,
        hub_blend_length=0.03,
        n_span_points=80,
        n_profile_points=160,
        stations=[
            BladeStation(r_frac=0.12, chord=0.070, twist=35.0, airfoil_name="naca4412"),
            BladeStation(r_frac=0.30, chord=0.065, twist=25.0, airfoil_name="naca4412"),
            BladeStation(r_frac=0.50, chord=0.055, twist=18.0, airfoil_name="naca2412"),
            BladeStation(r_frac=0.70, chord=0.042, twist=12.0, airfoil_name="clarky"),
            BladeStation(r_frac=0.85, chord=0.030, twist=8.0,  airfoil_name="clarky"),
            BladeStation(r_frac=1.00, chord=0.012, twist=5.0,  airfoil_name="n0012"),
        ],
    )


def default_optimization() -> OptimizationConfig:
    """Return the default GA search settings."""
    return OptimizationConfig()


def default_performance() -> PerformanceConfig:
    """Return the default BEM operating-point settings."""
    return PerformanceConfig()


def default_app_config() -> AppConfig:
    """Return the default application configuration bundle."""
    return AppConfig(
        propeller=default_propeller(),
        performance=default_performance(),
        optimization=default_optimization(),
    )


def _blade_station_from_dict(data: dict) -> BladeStation:
    return BladeStation(
        r_frac=float(data["r_frac"]),
        chord=float(data["chord"]),
        twist=float(data["twist"]),
        airfoil_name=str(data["airfoil_name"]),
    )


def _propeller_from_dict(data: dict) -> PropellerConfig:
    stations = [_blade_station_from_dict(item) for item in data.get("stations", [])]
    return PropellerConfig(
        n_blades=int(data.get("n_blades", 3)),
        radius=float(data.get("radius", 0.5)),
        hub_radius=float(data.get("hub_radius", 0.06)),
        d_to_D=None if data.get("d_to_D") is None else float(data.get("d_to_D")),
        hub_length=float(data.get("hub_length", 0.12)),
        hub_blend_length=None
        if data.get("hub_blend_length") is None
        else float(data.get("hub_blend_length")),
        stations=stations if stations else default_propeller().stations,
        n_span_points=int(data.get("n_span_points", 60)),
        n_profile_points=int(data.get("n_profile_points", 120)),
    )


def _optimization_from_dict(data: dict) -> OptimizationConfig:
    candidate_airfoils = data.get("candidate_airfoils")
    if candidate_airfoils is not None:
        candidate_airfoils = [str(item) for item in candidate_airfoils]

    return OptimizationConfig(
        enabled=bool(data.get("enabled", True)),
        verbose=int(data.get("verbose", 3)),
        population_size=int(data.get("population_size", 24)),
        max_generations=int(data.get("max_generations", 40)),
        patience=int(data.get("patience", 8)),
        elite_count=int(data.get("elite_count", 4)),
        tournament_size=int(data.get("tournament_size", 3)),
        mutation_rate=float(data.get("mutation_rate", 0.25)),
        crossover_rate=float(data.get("crossover_rate", 0.85)),
        required_improvement=float(data.get("required_improvement", 0.05)),
        target_score=float(data.get("target_score", 1.05)),
        random_seed=int(data.get("random_seed", 7)),
        root_thickness_target=float(data.get("root_thickness_target", 0.18)),
        tip_thickness_target=float(data.get("tip_thickness_target", 0.08)),
        root_camber_target=float(data.get("root_camber_target", 0.03)),
        tip_camber_target=float(data.get("tip_camber_target", 0.01)),
        thickness_weight=float(data.get("thickness_weight", 0.65)),
        camber_weight=float(data.get("camber_weight", 0.20)),
        te_gap_weight=float(data.get("te_gap_weight", 0.10)),
        smoothness_weight=float(data.get("smoothness_weight", 0.05)),
        candidate_airfoils=candidate_airfoils,
    )


def _performance_from_dict(data: dict) -> PerformanceConfig:
    return PerformanceConfig(
        objective=str(data.get("objective", "efficiency")),
        rpm=float(data.get("rpm", 2200.0)),
        advance_speed=float(data.get("advance_speed", 8.0)),
        air_density=float(data.get("air_density", 1.225)),
        dynamic_viscosity=float(data.get("dynamic_viscosity", 1.81e-5)),
        min_advance_speed=float(data.get("min_advance_speed", 0.5)),
        annuli=int(data.get("annuli", 36)),
        max_iterations=int(data.get("max_iterations", 60)),
        tolerance=float(data.get("tolerance", 1e-6)),
        relaxation=float(data.get("relaxation", 0.35)),
        root_cutout_fraction=float(data.get("root_cutout_fraction", 0.0)),
        include_tip_loss=bool(data.get("include_tip_loss", True)),
        include_root_loss=bool(data.get("include_root_loss", True)),
        power_penalty_weight=float(data.get("power_penalty_weight", 0.0)),
        cl_alpha_scale=float(data.get("cl_alpha_scale", 1.0)),
        cl_slope_scale=float(data.get("cl_slope_scale", 0.95)),
        alpha0_camber_scale_deg=float(data.get("alpha0_camber_scale_deg", 20.0)),
        cl_stall_deg=float(data.get("cl_stall_deg", 14.0)),
        cd0_base=float(data.get("cd0_base", 0.008)),
        cd0_thickness_weight=float(data.get("cd0_thickness_weight", 0.06)),
        cd0_camber_weight=float(data.get("cd0_camber_weight", 0.08)),
        cd0_te_gap_weight=float(data.get("cd0_te_gap_weight", 0.20)),
        cd2_factor=float(data.get("cd2_factor", 0.010)),
        stall_softening=float(data.get("stall_softening", 0.65)),
        minimum_thrust_ratio=float(data.get("minimum_thrust_ratio", 0.90)),
        minimum_efficiency_ratio=float(data.get("minimum_efficiency_ratio", 0.0)),
        thrust_target_n=None if data.get("thrust_target_n") is None else float(data.get("thrust_target_n")),
    )


def load_app_config(filepath: str | Path = "propeller_config.json") -> AppConfig:
    """Load the app config from JSON, falling back to defaults if absent.

    The file may either contain top-level propeller fields or nested
    ``{"propeller": {...}, "optimization": {...}}`` sections.
    """
    path = Path(filepath)
    if not path.exists():
        return default_app_config()

    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if isinstance(payload, dict) and "propeller" in payload:
        propeller_data = payload.get("propeller", {})
        performance_data = payload.get("performance", payload.get("bem", {}))
        optimization_data = payload.get("optimization", {})
    else:
        propeller_data = payload
        performance_data = payload.get("performance", payload.get("bem", {})) if isinstance(payload, dict) else {}
        optimization_data = payload.get("optimization", {}) if isinstance(payload, dict) else {}

    return AppConfig(
        propeller=_propeller_from_dict(propeller_data),
        performance=_performance_from_dict(performance_data),
        optimization=_optimization_from_dict(optimization_data),
    )
