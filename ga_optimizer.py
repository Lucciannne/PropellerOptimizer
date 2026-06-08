"""
ga_optimizer.py — Genetic search for propeller station airfoil selection.

The current codebase does not have a CFD or BEM solver, so the optimizer
uses a geometry-based proxy score. It prefers airfoils whose thickness and
camber follow the desired root-to-tip trend, while discouraging abrupt
station-to-station changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from airfoil_loader import get_airfoil
from config import BladeStation, OptimizationConfig, PerformanceConfig, PropellerConfig


@dataclass(frozen=True)
class AirfoilMetrics:
    """Cached geometric metrics for one airfoil profile."""

    thickness: float
    camber: float
    area: float
    te_gap: float


@dataclass(frozen=True)
class BEMResult:
    """Propeller performance predicted by the BEM objective."""

    thrust: float
    torque: float
    power: float
    efficiency: float
    objective_value: float
    annulus_trace: List[BEMTrace]


@dataclass(frozen=True)
class BEMTrace:
    """Per-annulus trace data for verbose terminal output."""

    r_frac: float
    radius: float
    chord: float
    twist_deg: float
    alpha_deg: float
    cl: float
    cd: float
    thrust_n: float
    torque_nm: float
    axial_induction: float
    tangential_induction: float
    phi_deg: float
    loss_factor: float
    iterations: int


@dataclass(frozen=True)
class OptimizationResult:
    """Summary of a completed GA run."""

    config: PropellerConfig
    initial_score: float
    best_score: float
    baseline_performance: BEMResult
    best_performance: BEMResult
    generations: int
    best_airfoils: List[str]
    history: List[Tuple[int, float]]


def _surface_on_grid(surface: NDArray[np.float64], x_grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sample a monotone airfoil surface onto a common x-grid."""
    xs = np.asarray(surface[:, 0], dtype=np.float64)
    ys = np.asarray(surface[:, 1], dtype=np.float64)
    mask = np.concatenate([[True], np.diff(xs) > 1e-12])
    xs = xs[mask]
    ys = ys[mask]
    return np.interp(x_grid, xs, ys)


def _airfoil_metrics(name: str, n_resample: int, cache: Dict[str, AirfoilMetrics]) -> AirfoilMetrics:
    """Compute and cache shape metrics for one airfoil name."""
    if name in cache:
        return cache[name]

    airfoil = get_airfoil(name, n_resample=n_resample)
    x_grid = np.linspace(0.0, 1.0, max(128, n_resample))
    upper = _surface_on_grid(airfoil.upper, x_grid)
    lower = _surface_on_grid(airfoil.lower, x_grid)
    thickness_curve = upper - lower

    thickness = float(np.max(thickness_curve))
    camber = float(np.mean(0.5 * (upper + lower)))
    area = float(np.trapezoid(thickness_curve, x_grid))
    te_gap = float(abs(airfoil.coords[0, 1] - airfoil.coords[-1, 1]))

    metrics = AirfoilMetrics(
        thickness=thickness,
        camber=camber,
        area=area,
        te_gap=te_gap,
    )
    cache[name] = metrics
    return metrics


def _metric_interpolators(
    cfg: PropellerConfig,
    airfoil_names: Sequence[str],
    cache: Dict[str, AirfoilMetrics],
) -> Tuple[PchipInterpolator, PchipInterpolator, PchipInterpolator, PchipInterpolator]:
    """Interpolate station airfoil metrics along the blade span."""
    station_r = np.array([station.r_frac for station in cfg.stations], dtype=np.float64)
    thickness = np.array([
        _airfoil_metrics(name, cfg.n_profile_points, cache).thickness
        for name in airfoil_names
    ], dtype=np.float64)
    camber = np.array([
        _airfoil_metrics(name, cfg.n_profile_points, cache).camber
        for name in airfoil_names
    ], dtype=np.float64)
    te_gap = np.array([
        _airfoil_metrics(name, cfg.n_profile_points, cache).te_gap
        for name in airfoil_names
    ], dtype=np.float64)
    chords = np.array([station.chord for station in cfg.stations], dtype=np.float64)

    return (
        PchipInterpolator(station_r, thickness),
        PchipInterpolator(station_r, camber),
        PchipInterpolator(station_r, te_gap),
        PchipInterpolator(station_r, chords),
    )


def _local_polar(
    alpha_rad: float,
    thickness: float,
    camber: float,
    te_gap: float,
    chord: float,
    relative_speed: float,
    settings: PerformanceConfig,
) -> Tuple[float, float]:
    """Estimate section lift and drag coefficients from local airfoil shape."""
    alpha0 = np.deg2rad(-settings.alpha0_camber_scale_deg * camber)
    alpha_eff = alpha_rad - alpha0
    stall = np.deg2rad(max(4.0, settings.cl_stall_deg - 8.0 * abs(camber) - 20.0 * max(0.0, thickness - 0.12)))
    softened = stall * np.tanh(alpha_eff / max(stall * settings.stall_softening, 1e-6))

    cl_alpha = 2.0 * np.pi * settings.cl_alpha_scale * settings.cl_slope_scale
    cl = cl_alpha * softened

    cd0 = (
        settings.cd0_base
        + settings.cd0_thickness_weight * (thickness - 0.12) ** 2
        + settings.cd0_camber_weight * abs(camber)
        + settings.cd0_te_gap_weight * te_gap
    )
    reynolds = relative_speed * max(chord, 1e-9) * settings.air_density / max(settings.dynamic_viscosity, 1e-12)
    reynolds_factor = 1.0 + 0.06 * (2.0e5 / max(reynolds, 2.0e4)) ** 0.20
    cd = cd0 + settings.cd2_factor * cl * cl
    cd *= reynolds_factor
    return float(cl), float(cd)


def _format_airfoil_list(names: Sequence[str]) -> str:
    return ", ".join(names)


def _print_bem_trace(result: BEMResult, objective: str, generation_label: str) -> None:
    """Print a detailed BEM trace for one evaluated candidate."""
    print(f"      {generation_label}")
    print(
        f"        T={result.thrust:.3f} N  Q={result.torque:.4f} N·m  "
        f"P={result.power:.2f} W  eta={result.efficiency:.5f}  "
        f"obj={result.objective_value:.5f} ({objective})"
    )
    print("        annulus   r/R    r[m]   chord[mm]  twist[deg]  alpha[deg]   Cl      Cd      dT[N]    dQ[Nm]   a      a'     phi[deg]   F   it")
    for trace in result.annulus_trace:
        print(
            f"        {trace.r_frac:6.3f}  {trace.r_frac:5.3f}  {trace.radius:5.3f}  "
            f"{trace.chord*1000:8.3f}  {trace.twist_deg:9.3f}  {trace.alpha_deg:9.3f}  "
            f"{trace.cl:7.4f}  {trace.cd:7.4f}  {trace.thrust_n:8.3f}  {trace.torque_nm:8.4f}  "
            f"{trace.axial_induction:5.3f}  {trace.tangential_induction:5.3f}  {trace.phi_deg:8.3f}  "
            f"{trace.loss_factor:4.2f}  {trace.iterations:2d}"
        )


def _prandtl_loss_factor(
    radius: float,
    hub_radius: float,
    tip_radius: float,
    blades: int,
    phi: float,
    settings: PerformanceConfig,
) -> float:
    """Return Prandtl tip/root loss factor."""
    if not settings.include_tip_loss and not settings.include_root_loss:
        return 1.0

    sin_phi = max(np.sin(abs(phi)), 1e-6)
    f_tip = 1.0
    f_root = 1.0

    if settings.include_tip_loss:
        tip_arg = blades / 2.0 * (tip_radius - radius) / max(radius * sin_phi, 1e-6)
        tip_arg = max(0.0, tip_arg)
        f_tip = (2.0 / np.pi) * np.arccos(np.clip(np.exp(-tip_arg), 0.0, 1.0))

    if settings.include_root_loss and hub_radius > 0.0:
        root_arg = blades / 2.0 * (radius - hub_radius) / max(radius * sin_phi, 1e-6)
        root_arg = max(0.0, root_arg)
        f_root = (2.0 / np.pi) * np.arccos(np.clip(np.exp(-root_arg), 0.0, 1.0))

    return float(np.clip(f_tip * f_root, 1e-3, 1.0))


def _evaluate_bem(
    cfg: PropellerConfig,
    airfoil_names: Sequence[str],
    settings: PerformanceConfig,
    cache: Dict[str, AirfoilMetrics],
) -> BEMResult:
    """Evaluate propeller performance with a blade-element momentum model."""
    if len(airfoil_names) != len(cfg.stations):
        raise ValueError("Airfoil assignment must match station count")

    station_r = np.array([station.r_frac for station in cfg.stations], dtype=np.float64)
    twist_deg = np.array([station.twist for station in cfg.stations], dtype=np.float64)
    thickness_i, camber_i, te_gap_i, chord_i = _metric_interpolators(cfg, airfoil_names, cache)

    hub_radius = cfg.resolved_hub_radius()
    r_min = max(hub_radius / cfg.radius, settings.root_cutout_fraction, station_r[0])
    r_max = station_r[-1]
    if r_min >= r_max:
        raise ValueError("No usable span left for BEM evaluation")

    annuli = np.linspace(r_min, r_max, max(2, settings.annuli))
    radii = annuli * cfg.radius
    dr = np.gradient(radii)

    omega = 2.0 * np.pi * settings.rpm / 60.0
    vinf = max(float(settings.advance_speed), float(settings.min_advance_speed))
    rho = float(settings.air_density)

    thrust = 0.0
    torque = 0.0
    annulus_results: list[BEMTrace] = []

    for r_frac, radius, dr_i in zip(annuli, radii, dr):
        chord = float(chord_i(r_frac))
        twist = float(np.deg2rad(np.interp(r_frac, station_r, twist_deg)))
        thickness = float(thickness_i(r_frac))
        camber = float(camber_i(r_frac))
        te_gap = float(te_gap_i(r_frac))

        sigma = cfg.n_blades * chord / max(2.0 * np.pi * radius, 1e-9)
        a = 0.2
        a_prime = 0.0
        cl = 0.0
        cd = 0.0
        phi = 0.0
        alpha = 0.0

        for _ in range(max(1, settings.max_iterations)):
            axial = vinf * (1.0 + a)
            tangential = omega * radius * (1.0 - a_prime)
            phi = np.arctan2(axial, max(tangential, 1e-9))
            alpha = twist - phi
            cl, cd = _local_polar(alpha, thickness, camber, te_gap, chord, float(np.hypot(axial, tangential)), settings)

            cn = cl * np.cos(phi) - cd * np.sin(phi)
            ct = cl * np.sin(phi) + cd * np.cos(phi)
            loss = _prandtl_loss_factor(radius, hub_radius, cfg.radius, cfg.n_blades, phi, settings)

            if cn <= 1e-9:
                a_new = 0.0
            else:
                denom = (4.0 * loss * np.sin(phi) ** 2) / max(sigma * cn, 1e-9) - 1.0
                a_new = 1.0 / max(denom, 1e-6)
            if ct <= 1e-9:
                a_prime_new = 0.0
            else:
                denom_t = (4.0 * loss * np.sin(phi) * np.cos(phi)) / max(sigma * ct, 1e-9) - 1.0
                a_prime_new = 1.0 / max(denom_t, 1e-6)

            a_new = float(np.clip(a_new, 0.0, 0.95))
            a_prime_new = float(np.clip(a_prime_new, 0.0, 0.95))
            delta = max(abs(a_new - a), abs(a_prime_new - a_prime))
            a = (1.0 - settings.relaxation) * a + settings.relaxation * a_new
            a_prime = (1.0 - settings.relaxation) * a_prime + settings.relaxation * a_prime_new
            if delta < settings.tolerance:
                break

        axial = vinf * (1.0 + a)
        tangential = omega * radius * (1.0 - a_prime)
        relative_speed = float(np.hypot(axial, tangential))
        phi = np.arctan2(axial, max(tangential, 1e-9))
        alpha = twist - phi
        cl, cd = _local_polar(alpha, thickness, camber, te_gap, chord, relative_speed, settings)
        cn = cl * np.cos(phi) - cd * np.sin(phi)
        ct = cl * np.sin(phi) + cd * np.cos(phi)

        d_t = 0.5 * rho * relative_speed * relative_speed * cfg.n_blades * chord * cn * dr_i
        d_q = 0.5 * rho * relative_speed * relative_speed * cfg.n_blades * chord * ct * radius * dr_i
        thrust += d_t
        torque += d_q
        annulus_results.append(
            BEMTrace(
                r_frac=float(r_frac),
                radius=float(radius),
                chord=float(chord),
                twist_deg=float(np.rad2deg(twist)),
                alpha_deg=float(np.rad2deg(alpha)),
                cl=float(cl),
                cd=float(cd),
                thrust_n=float(d_t),
                torque_nm=float(d_q),
                axial_induction=float(a),
                tangential_induction=float(a_prime),
                phi_deg=float(np.rad2deg(phi)),
                loss_factor=float(loss),
                iterations=max(1, _ + 1),
            )
        )

    power = torque * omega
    efficiency = 0.0 if power <= 1e-12 else thrust * vinf / power
    if settings.objective.lower() == "thrust":
        objective_value = thrust
    else:
        objective_value = efficiency

    return BEMResult(
        thrust=float(thrust),
        torque=float(torque),
        power=float(power),
        efficiency=float(efficiency),
        objective_value=float(objective_value),
        annulus_trace=annulus_results,
    )


def _target_values(settings: OptimizationConfig, r_frac: float) -> Tuple[float, float]:
    """Return target thickness and camber at one span station."""
    thickness = settings.root_thickness_target + (
        settings.tip_thickness_target - settings.root_thickness_target
    ) * float(r_frac)
    camber = settings.root_camber_target + (
        settings.tip_camber_target - settings.root_camber_target
    ) * float(r_frac)
    return thickness, camber


def _closeness_score(value: float, target: float, scale: float) -> float:
    """Map absolute error to a [0, 1] score."""
    scale = max(scale, 1e-6)
    error = abs(value - target) / scale
    return float(np.exp(-error))


def _score_assignment(
    cfg: PropellerConfig,
    settings: OptimizationConfig,
    airfoil_names: Sequence[str],
    cache: Dict[str, AirfoilMetrics],
) -> float:
    """Score one candidate airfoil assignment."""
    station_scores: List[float] = []
    metrics: List[AirfoilMetrics] = []

    for station, name in zip(cfg.stations, airfoil_names):
        metric = _airfoil_metrics(name, cfg.n_profile_points, cache)
        metrics.append(metric)

        target_thickness, target_camber = _target_values(settings, station.r_frac)
        thickness_score = _closeness_score(metric.thickness, target_thickness, max(target_thickness, 0.03))
        camber_score = _closeness_score(metric.camber, target_camber, max(abs(target_camber), 0.02))
        te_score = float(np.exp(-metric.te_gap * 120.0))

        station_score = (
            settings.thickness_weight * thickness_score
            + settings.camber_weight * camber_score
            + settings.te_gap_weight * te_score
        )
        station_scores.append(station_score)

    if not station_scores:
        return 0.0

    smooth_penalty = 0.0
    for left, right in zip(metrics[:-1], metrics[1:]):
        smooth_penalty += abs(right.thickness - left.thickness) / 0.12
        smooth_penalty += 0.5 * abs(right.camber - left.camber) / 0.05

    smooth_penalty /= max(1, len(metrics) - 1)

    return float(np.mean(station_scores) - settings.smoothness_weight * smooth_penalty)


def _tournament_select(
    rng: np.random.Generator,
    population: Sequence[Tuple[float, List[str], BEMResult]],
    tournament_size: int,
) -> List[str]:
    """Pick one parent using tournament selection."""
    if len(population) == 1:
        return list(population[0][1])

    count = max(2, min(tournament_size, len(population)))
    indices = rng.choice(len(population), size=count, replace=False)
    best_idx = max(indices, key=lambda idx: population[idx][0])
    return list(population[best_idx][1])


def _crossover(
    rng: np.random.Generator,
    parent_a: Sequence[str],
    parent_b: Sequence[str],
    crossover_rate: float,
) -> List[str]:
    """Create a child by mixing two parents."""
    if rng.random() > crossover_rate:
        return list(parent_a)

    child: List[str] = []
    for gene_a, gene_b in zip(parent_a, parent_b):
        child.append(gene_a if rng.random() < 0.5 else gene_b)
    return child


def _mutate(
    rng: np.random.Generator,
    genes: Sequence[str],
    pool: Sequence[str],
    mutation_rate: float,
) -> List[str]:
    """Randomly replace genes with other candidate airfoils."""
    mutated = list(genes)
    for index, current in enumerate(mutated):
        if rng.random() >= mutation_rate or len(pool) < 2:
            continue

        options = [name for name in pool if name != current]
        if options:
            mutated[index] = str(rng.choice(options))

    return mutated


def optimize_airfoils(
    cfg: PropellerConfig,
    available_airfoils: Iterable[str],
    settings: OptimizationConfig,
    performance: PerformanceConfig,
) -> OptimizationResult:
    """Run a genetic search over the station airfoil names.

    Returns the best configuration found together with the fitness history.
    """
    available_pool = sorted({str(name) for name in available_airfoils})
    if settings.candidate_airfoils:
        candidate_pool = [name for name in settings.candidate_airfoils if name in available_pool]
    else:
        candidate_pool = list(available_pool)

    current_names = [station.airfoil_name for station in cfg.stations]
    for name in current_names:
        if name not in candidate_pool:
            candidate_pool.append(name)

    candidate_pool = sorted(set(candidate_pool))
    if not candidate_pool:
        raise ValueError("No candidate airfoils available for optimization")

    rng = np.random.default_rng(settings.random_seed)
    cache: Dict[str, AirfoilMetrics] = {}

    verbose = int(getattr(settings, "verbose", 0))

    print("\n[GA] Airfoil optimization")
    print(f"     objective   : {performance.objective}")
    print(f"     population  : {settings.population_size}")
    print(f"     generations : {settings.max_generations}")
    print(f"     patience    : {settings.patience}")
    print(f"     elitism     : {settings.elite_count}")
    print(f"     mutation    : {settings.mutation_rate:.3f}")
    print(f"     crossover   : {settings.crossover_rate:.3f}")
    print(f"     pool        : {_format_airfoil_list(candidate_pool)}")

    baseline_performance = _evaluate_bem(cfg, current_names, performance, cache)
    baseline_score = 1.0

    def score_candidate(airfoil_names: Sequence[str]) -> Tuple[float, BEMResult]:
        result = _evaluate_bem(cfg, airfoil_names, performance, cache)
        score = result.objective_value / max(baseline_performance.objective_value, 1e-9)

        if performance.minimum_thrust_ratio > 0.0:
            thrust_floor = baseline_performance.thrust * performance.minimum_thrust_ratio
            score *= min(1.0, result.thrust / max(thrust_floor, 1e-9))

        if performance.minimum_efficiency_ratio > 0.0:
            efficiency_floor = baseline_performance.efficiency * performance.minimum_efficiency_ratio
            score *= min(1.0, result.efficiency / max(efficiency_floor, 1e-9))

        if performance.thrust_target_n is not None:
            score *= min(1.0, result.thrust / max(performance.thrust_target_n, 1e-9))

        if performance.power_penalty_weight > 0.0 and baseline_performance.power > 1e-9:
            score -= performance.power_penalty_weight * max(
                0.0,
                result.power / baseline_performance.power - 1.0,
            )

        return float(score), result

    print("\n[GA] Baseline candidate")
    print(f"     score       : {baseline_score:.5f}")
    print(f"     airfoils    : {_format_airfoil_list(current_names)}")
    _print_bem_trace(baseline_performance, performance.objective, "baseline BEM trace")

    population: List[List[str]] = [list(current_names)]
    while len(population) < max(2, settings.population_size):
        population.append([str(rng.choice(candidate_pool)) for _ in cfg.stations])

    best_names = list(current_names)
    best_score = baseline_score
    best_performance = baseline_performance
    history: List[Tuple[int, float]] = [(0, baseline_score)]
    stagnant_generations = 0

    for generation in range(1, max(1, settings.max_generations) + 1):
        print(f"\n[GA] Generation {generation:03d}")
        scored_population = []
        for index, individual in enumerate(population, start=1):
            score, result = score_candidate(individual)
            scored_population.append((score, list(individual), result))
            if verbose >= 2:
                print(
                    f"    cand {index:02d}: score={score:.5f}  "
                    f"T={result.thrust:.2f} N  Q={result.torque:.3f} N·m  eta={result.efficiency:.5f}  "
                    f"airfoils=[{_format_airfoil_list(individual)}]"
                )
        scored_population.sort(key=lambda item: item[0], reverse=True)

        generation_best_score, generation_best_names, generation_best_perf = scored_population[0]
        history.append((generation, generation_best_score))

        print(
            f"    best       : score={generation_best_score:.5f}  "
            f"T={generation_best_perf.thrust:.2f} N  Q={generation_best_perf.torque:.3f} N·m  "
            f"eta={generation_best_perf.efficiency:.5f}"
        )
        print(f"    airfoils   : {_format_airfoil_list(generation_best_names)}")

        if verbose >= 3:
            _print_bem_trace(generation_best_perf, performance.objective, "best candidate annulus trace")

        if generation_best_score > best_score + 1e-12:
            best_score = generation_best_score
            best_names = list(generation_best_names)
            best_performance = generation_best_perf
            stagnant_generations = 0
        else:
            stagnant_generations += 1

        if (
            best_score - baseline_score >= settings.required_improvement
            or best_score >= settings.target_score
            or stagnant_generations >= settings.patience
        ):
            break

        elites = [names for _, names, _ in scored_population[: max(1, min(settings.elite_count, len(scored_population)))]]
        next_population: List[List[str]] = [list(individual) for individual in elites]

        while len(next_population) < max(2, settings.population_size):
            parent_a = _tournament_select(rng, scored_population, settings.tournament_size)
            parent_b = _tournament_select(rng, scored_population, settings.tournament_size)
            child = _crossover(rng, parent_a, parent_b, settings.crossover_rate)
            child = _mutate(rng, child, candidate_pool, settings.mutation_rate)
            next_population.append(child)

        population = next_population[: max(2, settings.population_size)]

        if verbose >= 3:
            print("    next gen   :")
            for idx, individual in enumerate(population, start=1):
                print(f"      {idx:02d} [{_format_airfoil_list(individual)}]")

    optimized_stations = [
        BladeStation(
            r_frac=station.r_frac,
            chord=station.chord,
            twist=station.twist,
            airfoil_name=airfoil_name,
        )
        for station, airfoil_name in zip(cfg.stations, best_names)
    ]

    optimized_cfg = replace(cfg, stations=optimized_stations)
    return OptimizationResult(
        config=optimized_cfg,
        initial_score=baseline_score,
        best_score=best_score,
        baseline_performance=baseline_performance,
        best_performance=best_performance,
        generations=max(0, len(history) - 1),
        best_airfoils=best_names,
        history=history,
    )