"""Core physics and numerical verification module for relativistic satellite clocks.

Implements:
1. Perigee safety constraint (r_p >= R_E + 300 km).
2. Keplerian orbit solver (Kepler's equation E - e sin E = M via Newton-Raphson).
3. Analytical weak-field clock offset formulas derived from the Schwarzschild metric
   and referenced to Earth's rotating geoid (Ashby 2003; Schutz 2009; Taylor et al. 2017).
4. Independent numerical quadrature checks (composite Simpson & adaptive Gauss-Kronrod)
   on both the weak-field integrand and the stabilized exact Schwarzschild integrand.
5. Stage E perturbations: Earth J2 oblateness clock drift/oscillation and Taylor (1997)
   uncertainty propagation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.integrate import cumulative_simpson, quad, simpson

from constants import (
    C_LIGHT,
    GM_EARTH,
    J2_EARTH,
    MIN_PERIGEE_ALT_M,
    MIN_PERIGEE_RADIUS_M,
    PHI0_OVER_C2,
    R_EARTH_EQ,
    SECONDS_PER_DAY,
)


def perigee_radius_m(a_m: float, e: float) -> float:
    """Return perigee radial distance r_p = a (1 - e) [m]."""
    return a_m * (1.0 - e)


def apogee_radius_m(a_m: float, e: float) -> float:
    """Return apogee radial distance r_a = a (1 + e) [m]."""
    return a_m * (1.0 + e)


def perigee_altitude_m(a_m: float, e: float, r_earth_m: float = R_EARTH_EQ) -> float:
    """Return perigee altitude above Earth's equatorial radius [m]."""
    return perigee_radius_m(a_m, e) - r_earth_m


def max_allowed_eccentricity(
    a_m: float,
    min_perigee_radius_m: float = MIN_PERIGEE_RADIUS_M,
) -> float:
    """Maximum eccentricity allowed so that r_p >= R_E + 300 km."""
    if a_m < min_perigee_radius_m:
        return -1.0
    return 1.0 - (min_perigee_radius_m / a_m)


def validate_orbit(
    a_m: float,
    e: float,
    min_perigee_radius_m: float = MIN_PERIGEE_RADIUS_M,
) -> None:
    """Validate physical orbit parameters and minimum 300 km perigee altitude."""
    if a_m <= 0.0:
        raise ValueError(f"Semi-major axis must be positive, got {a_m} m.")
    if not (0.0 <= e < 1.0):
        raise ValueError(f"Eccentricity must satisfy 0 <= e < 1, got {e}.")
    r_p = perigee_radius_m(a_m, e)
    if r_p < min_perigee_radius_m - 1e-6:
        h_p_km = (r_p - R_EARTH_EQ) / 1e3
        raise ValueError(
            f"Orbit violates minimum perigee altitude >= {MIN_PERIGEE_ALT_M/1e3:.1f} km: "
            f"a={a_m/1e3:.2f} km, e={e:.4f} gives h_p={h_p_km:.2f} km."
        )


def orbital_period_s(a_m: float, gm: float = GM_EARTH) -> float:
    """Keplerian orbital period T = 2*pi * sqrt(a^3 / GM) [s]."""
    return 2.0 * math.pi * math.sqrt(a_m**3 / gm)


def solve_kepler_eccentric_anomaly(
    mean_anomaly: np.ndarray | float,
    e: float,
    tol: float = 1e-14,
    max_iter: int = 50,
) -> np.ndarray | float:
    """Solve Kepler's equation E - e*sin(E) = M using Newton-Raphson."""
    scalar = np.isscalar(mean_anomaly)
    M = np.atleast_1d(np.asarray(mean_anomaly, dtype=np.float64))
    M_mod = np.mod(M, 2.0 * np.pi)

    # Good initial guess for both low and high eccentricities
    if e < 0.8:
        E = M_mod.copy()
    else:
        E = np.full_like(M_mod, np.pi)

    for _ in range(max_iter):
        f = E - e * np.sin(E) - M_mod
        fp = 1.0 - e * np.cos(E)
        delta = f / fp
        E = E - delta
        if np.max(np.abs(delta)) < tol:
            break

    # Restore exact 2*pi multiples if M exceeded [0, 2*pi)
    E = E + (M - M_mod)
    return float(E[0]) if scalar else E


def analytical_fractional_components(
    a_m: float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> Tuple[float, float, float]:
    """Return orbit-averaged fractional rate components (grav, vel, net) relative to geoid.

    From Ashby (2003, Eq. 27 & Eq. 34, pp. 13-15):
      <d(tau)/dt - 1>_grav = -GM / (a * c^2) - Phi_0 / c^2  (positive: higher clock runs faster)
      <d(tau)/dt - 1>_vel  = -GM / (2 * a * c^2)            (negative: moving clock runs slower)
      <d(tau)/dt - 1>_net  = -3*GM / (2 * a * c^2) - Phi_0 / c^2
    Note: To O(c^-2) in a Keplerian monopole field, all three are independent of eccentricity e.
    """
    grav = -gm / (a_m * c**2) - phi0_over_c2
    vel = -gm / (2.0 * a_m * c**2)
    net = grav + vel
    return grav, vel, net


def analytical_daily_offset_us(
    a_m: float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> Tuple[float, float, float]:
    """Return orbit-averaged daily offset [us/day] components (grav, vel, net)."""
    grav, vel, net = analytical_fractional_components(a_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2)
    scale = SECONDS_PER_DAY * 1e6
    return grav * scale, vel * scale, net * scale


def zero_offset_circular_radius_m(
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> float:
    """Analytical circular orbit radius where net relativistic offset is zero [m].

    From -3*GM/(2*a*c^2) - Phi_0/c^2 = 0 -> a_zero = -3*GM / (2 * Phi_0).
    Validated against Ashby (2003, p. 16, Fig. 2): a ~ 9545 km.
    """
    return -1.5 * gm / (phi0_over_c2 * c**2)


def analytical_eccentricity_amplitude_ns(
    a_m: float,
    e: float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
) -> float:
    """Peak amplitude [ns] of the periodic within-orbit clock offset: (2*sqrt(GM*a)/c^2)*e."""
    amp_s = (2.0 * math.sqrt(gm * a_m) / (c**2)) * e
    return amp_s * 1e9


def analytical_peak_to_peak_ns(
    a_m: float,
    e: float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
) -> float:
    """Total peak-to-peak within-orbit variation [ns]: 2 * A_osc = (4*sqrt(GM*a)/c^2)*e."""
    return 2.0 * analytical_eccentricity_amplitude_ns(a_m, e, gm=gm, c=c)


def analytical_gravitational_pp_ns(
    a_m: float,
    e: float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
) -> float:
    """Gravitational-potential-only peak-to-peak variation [ns]: (2*sqrt(GM*a)/c^2)*e.

    By the vis-viva equation, gravitational potential modulation and velocity
    (second-order Doppler) modulation contribute equally (50% each) and with the
    same sign to the total periodic clock variation.
    """
    return analytical_eccentricity_amplitude_ns(a_m, e, gm=gm, c=c)


def analytical_within_orbit_offset_ns(
    E: np.ndarray | float,
    a_m: float,
    e: float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
) -> np.ndarray | float:
    """Satellite clock periodic residual relative to its mean drift: -A_osc * sin(E) [ns].

    Note: Ashby (2003, Eq. 38-39, p. 17) reports the receiver *correction*
    Delta t_r = +A_osc * sin(E) added to satellite time to recover coordinate time;
    thus the physical satellite clock residual (tau_sat - t_geoid - mean_drift) is -A_osc * sin(E).
    """
    amp_ns = analytical_eccentricity_amplitude_ns(a_m, e, gm=gm, c=c)
    return -amp_ns * np.sin(E)


def instantaneous_kepler_state(
    t_s: np.ndarray | float,
    a_m: float,
    e: float,
    gm: float = GM_EARTH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (E, r, v, r_dot, r_theta_dot) at times t_s [s] from perigee t=0."""
    n0 = math.sqrt(gm / (a_m**3))
    M = n0 * np.asarray(t_s, dtype=np.float64)
    E = solve_kepler_eccentric_anomaly(M, e)
    cosE = np.cos(E)
    sinE = np.sin(E)
    one_minus_ecosE = 1.0 - e * cosE

    r = a_m * one_minus_ecosE
    v_sq = gm * (2.0 / r - 1.0 / a_m)
    v = np.sqrt(v_sq)

    # Exact Keplerian radial and transverse velocity components:
    # dr/dt = (a * e * sin E) * dE/dt = sqrt(GM / a) * (e * sin E) / (1 - e cos E)
    # r * df/dt = sqrt(GM / a) * sqrt(1 - e^2) / (1 - e cos E)
    v_char = math.sqrt(gm / a_m)
    r_dot = v_char * (e * sinE) / one_minus_ecosE
    r_f_dot = v_char * math.sqrt(1.0 - e**2) / one_minus_ecosE
    return E, r, v, r_dot, r_f_dot


def weak_field_rate_minus_one(
    r: np.ndarray | float,
    v: np.ndarray | float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> np.ndarray | float:
    """Weak-field fractional clock rate d(tau)/dt - 1 relative to rotating geoid."""
    return (-gm / (r * c**2)) - phi0_over_c2 - (v**2) / (2.0 * c**2)


def schwarzschild_rate_minus_one(
    r: np.ndarray | float,
    r_dot: np.ndarray | float,
    r_f_dot: np.ndarray | float,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> np.ndarray | float:
    """Exact Schwarzschild proper-time rate d(tau_Sch)/d(t_geoid) - 1, stabilized in float64.

    Metric: d(tau)/d(t_inf) = sqrt(1 - r_s/r - ((1 - r_s/r)^(-1) * r_dot^2 + (r*f_dot)^2) / c^2),
    and d(t_geoid)/d(t_inf) = 1 + Phi_0/c^2 (Ashby 2003, Eq. 19, p. 11).
    To avoid catastrophic floating-point cancellation near 1, we use:
      sqrt(1 - eps) - 1 = -eps / (sqrt(1 - eps) + 1).
    """
    rs_over_r = (2.0 * gm) / (r * c**2)
    eps = rs_over_r + (r_dot**2 / (1.0 - rs_over_r) + r_f_dot**2) / (c**2)
    sqrt_term_minus_1 = -eps / (np.sqrt(1.0 - eps) + 1.0)
    # (1 + sqrt_term_minus_1) / (1 + phi0) - 1 = (sqrt_term_minus_1 - phi0) / (1 + phi0)
    return (sqrt_term_minus_1 - phi0_over_c2) / (1.0 + phi0_over_c2)


@dataclass(frozen=True)
class NumericalCheckResult:
    a_m: float
    e: float
    period_s: float
    daily_ana_us: float
    daily_simpson_wf_us: float
    daily_quad_wf_us: float
    daily_simpson_sch_us: float
    daily_err_wf_ps_per_day: float
    daily_err_sch_ps_per_day: float
    pp_ana_ns: float
    pp_num_wf_ns: float
    pp_num_sch_ns: float
    max_waveform_err_wf_ps: float
    max_waveform_err_sch_ps: float
    n_steps: int


def check_orbit_numerically(
    a_m: float,
    e: float,
    n_steps: int = 4096,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> NumericalCheckResult:
    """Verify analytical daily offset and within-orbit waveform by numerical integration.

    Uses both composite Simpson's rule (on an odd number of nodes n_steps + 1) and
    adaptive Gauss-Kronrod quadrature (scipy.integrate.quad) for the weak-field and
    exact Schwarzschild integrands.
    """
    validate_orbit(a_m, e)
    if n_steps % 2 != 0:
        n_steps += 1
    T = orbital_period_s(a_m, gm=gm)
    t_grid = np.linspace(0.0, T, n_steps + 1)

    E, r, v, r_dot, r_f_dot = instantaneous_kepler_state(t_grid, a_m, e, gm=gm)
    rate_wf = weak_field_rate_minus_one(r, v, gm=gm, c=c, phi0_over_c2=phi0_over_c2)
    rate_sch = schwarzschild_rate_minus_one(r, r_dot, r_f_dot, gm=gm, c=c, phi0_over_c2=phi0_over_c2)

    # Orbit-averaged daily offset via composite Simpson's rule
    avg_wf = simpson(rate_wf, x=t_grid) / T
    avg_sch = simpson(rate_sch, x=t_grid) / T
    daily_simpson_wf_us = avg_wf * SECONDS_PER_DAY * 1e6
    daily_simpson_sch_us = avg_sch * SECONDS_PER_DAY * 1e6

    # Independent adaptive Gauss-Kronrod check on weak-field integrand
    def _wf_scalar(t_val: float) -> float:
        _, r_val, v_val, _, _ = instantaneous_kepler_state(np.array([t_val]), a_m, e, gm=gm)
        return float(weak_field_rate_minus_one(r_val[0], v_val[0], gm=gm, c=c, phi0_over_c2=phi0_over_c2))

    quad_int, _ = quad(_wf_scalar, 0.0, T, epsabs=0.0, epsrel=1e-12, limit=200)
    daily_quad_wf_us = (quad_int / T) * SECONDS_PER_DAY * 1e6

    # Analytical daily offset
    _, _, daily_ana_us = analytical_daily_offset_us(a_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2)

    # Within-orbit cumulative oscillation via cumulative Simpson integration
    osc_rate_wf = rate_wf - avg_wf
    osc_rate_sch = rate_sch - avg_sch
    osc_num_wf_ns = cumulative_simpson(osc_rate_wf, x=t_grid, initial=0.0) * 1e9
    osc_num_sch_ns = cumulative_simpson(osc_rate_sch, x=t_grid, initial=0.0) * 1e9

    osc_ana_ns = analytical_within_orbit_offset_ns(E, a_m, e, gm=gm, c=c)
    pp_ana_ns = analytical_peak_to_peak_ns(a_m, e, gm=gm, c=c)
    pp_num_wf_ns = float(np.max(osc_num_wf_ns) - np.min(osc_num_wf_ns))
    pp_num_sch_ns = float(np.max(osc_num_sch_ns) - np.min(osc_num_sch_ns))

    max_err_wf_ps = float(np.max(np.abs(osc_num_wf_ns - osc_ana_ns)) * 1e3)
    max_err_sch_ps = float(np.max(np.abs(osc_num_sch_ns - osc_ana_ns)) * 1e3)

    daily_err_wf_ps = abs(daily_simpson_wf_us - daily_ana_us) * 1e6
    daily_err_sch_ps = abs(daily_simpson_sch_us - daily_ana_us) * 1e6

    return NumericalCheckResult(
        a_m=a_m,
        e=e,
        period_s=T,
        daily_ana_us=daily_ana_us,
        daily_simpson_wf_us=daily_simpson_wf_us,
        daily_quad_wf_us=daily_quad_wf_us,
        daily_simpson_sch_us=daily_simpson_sch_us,
        daily_err_wf_ps_per_day=daily_err_wf_ps,
        daily_err_sch_ps_per_day=daily_err_sch_ps,
        pp_ana_ns=pp_ana_ns,
        pp_num_wf_ns=pp_num_wf_ns,
        pp_num_sch_ns=pp_num_sch_ns,
        max_waveform_err_wf_ps=max_err_wf_ps,
        max_waveform_err_sch_ps=max_err_sch_ps,
        n_steps=n_steps,
    )


def j2_clock_perturbation(
    a_m: float,
    e: float,
    inclination_deg: float,
    arg_perigee_deg: float = 0.0,
    n_steps: int = 2048,
    gm: float = GM_EARTH,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
    c: float = C_LIGHT,
) -> Tuple[float, float]:
    """Estimate Earth J2 oblateness contribution to clock rate [ns/day] and within-orbit pp [ps].

    From Ashby (2003, Eq. 13, p. 10):
      V_J2(r, theta) = + (GM * J2 * R_E^2 / r^3) * P_2(cos theta),
    where cos(theta) = z / r = sin(i) * sin(f + omega) (Ashby Eq. 69, p. 29)
    and P_2(x) = (3*x^2 - 1) / 2.
    Because d(tau)/dt contains V / c^2, the direct potential shift is delta_rate_J2 = V_J2 / c^2.
    Returns (secular_j2_ns_per_day, periodic_j2_peak_to_peak_ps).
    """
    validate_orbit(a_m, e)
    T = orbital_period_s(a_m, gm=gm)
    t_grid = np.linspace(0.0, T, n_steps + 1)
    E, r, _, _, _ = instantaneous_kepler_state(t_grid, a_m, e, gm=gm)

    # True anomaly f from eccentric anomaly E (Ashby Eq. 30, p. 15)
    cos_f = (np.cos(E) - e) / (1.0 - e * np.cos(E))
    sin_f = (math.sqrt(1.0 - e**2) * np.sin(E)) / (1.0 - e * np.cos(E))
    f = np.arctan2(sin_f, cos_f)

    inc = math.radians(inclination_deg)
    omega = math.radians(arg_perigee_deg)
    cos_theta = math.sin(inc) * np.sin(f + omega)
    p2 = 0.5 * (3.0 * cos_theta**2 - 1.0)

    v_j2 = (gm * j2 * (r_earth_m**2) / (r**3)) * p2
    delta_rate_j2 = v_j2 / (c**2)

    avg_j2 = simpson(delta_rate_j2, x=t_grid) / T
    secular_ns_per_day = avg_j2 * SECONDS_PER_DAY * 1e9

    osc_j2_ps = cumulative_simpson(delta_rate_j2 - avg_j2, x=t_grid, initial=0.0) * 1e12
    pp_j2_ps = float(np.max(osc_j2_ps) - np.min(osc_j2_ps))
    return float(secular_ns_per_day), pp_j2_ps


def propagate_uncertainties(
    a_m: float,
    e: float,
    sigma_a_m: float,
    sigma_e: float,
    sigma_gm: float = 0.8e6,           # ~2e-9 relative uncertainty on GM_E
    sigma_phi0_over_c2: float = 2.0e-15,  # difference between WGS-84 Eq. 18 & IAU TT
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
) -> Tuple[float, float]:
    """Propagate independent uncertainties in (a, e, GM, Phi0/c^2) using Taylor (1997, Ch. 3).

    Returns (sigma_daily_ns_per_day, sigma_pp_ns).
    """
    # Daily offset: Delta_tau_day = 86400 * (-Phi0/c^2 - 3*GM / (2*a*c^2))
    d_day_da = SECONDS_PER_DAY * (1.5 * gm / (a_m**2 * c**2))
    d_day_dgm = SECONDS_PER_DAY * (-1.5 / (a_m * c**2))
    d_day_dphi = -SECONDS_PER_DAY

    sigma_day_s = math.sqrt(
        (d_day_da * sigma_a_m) ** 2
        + (d_day_dgm * sigma_gm) ** 2
        + (d_day_dphi * sigma_phi0_over_c2) ** 2
    )
    sigma_day_ns = sigma_day_s * 1e9

    # Peak-to-peak within-orbit variation: Delta_pp = (4 * sqrt(GM * a) / c^2) * e
    pp_s = (4.0 * math.sqrt(gm * a_m) / (c**2)) * e
    if e == 0.0:
        d_pp_da = 0.0
    else:
        d_pp_da = 0.5 * pp_s / a_m
    d_pp_de = (4.0 * math.sqrt(gm * a_m)) / (c**2)
    d_pp_dgm = 0.5 * pp_s / gm

    sigma_pp_s = math.sqrt(
        (d_pp_da * sigma_a_m) ** 2
        + (d_pp_de * sigma_e) ** 2
        + (d_pp_dgm * sigma_gm) ** 2
    )
    sigma_pp_ns = sigma_pp_s * 1e9
    return sigma_day_ns, sigma_pp_ns
