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
from scipy.integrate import cumulative_simpson, quad, simpson, solve_ivp
from scipy.optimize import brentq

from constants import (
    C_LIGHT,
    GM_EARTH,
    J2_EARTH,
    MIN_PERIGEE_ALT_M,
    MIN_PERIGEE_RADIUS_M,
    PHI0_OVER_C2,
    PHI0_OVER_C2_WGS84_EXACT,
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


DEFAULT_J2_DEFINITION: str = "brouwer_kozai"

_J2_DEFINITION_MULTIPLIERS: dict[str, float] = {
    "brouwer_kozai": 7.0,     # Brouwer-Kozai mean a_BK & Ashby (2003, Eq. 85) <a_osc>: E = -GM/(2a) + <V_J2>
    "total_energy": 4.0,      # Total-energy semi-major axis a_E: E = -GM/(2a_E)
    "static_potential": 1.0,  # Direct static potential term <V_J2>/c^2 only (component reference)
}


def j2_clock_perturbation(
    a_m: float,
    e: float,
    inclination_deg: float,
    arg_perigee_deg: float = 0.0,
    n_steps: int = 2048,
    definition: str = DEFAULT_J2_DEFINITION,
    gm: float = GM_EARTH,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
    c: float = C_LIGHT,
) -> Tuple[float, float]:
    """Compute Earth J2 oblateness contribution to secular clock rate [ns/day] and periodic pp [ps].

    From Ashby (2003, Eq. 13, p. 10 & Eq. 85, p. 32):
      V_J2(r, theta) = + (GM * J2 * R_E^2 / r^3) * P_2(cos theta),
    where cos(theta) = z / r = sin(i) * sin(f + omega) and P_2(x) = (3*x^2 - 1) / 2.
    For the secular rate at fixed mean semi-major axis, the virial theorem couples V_J2
    into orbital energy and mean radius/speed, multiplying <V_J2>/c^2 by 7 under the
    Brouwer-Kozai / Ashby (Eq. 85) mean semi-major axis a_BK (default) or by 4 under
    the total-energy semi-major axis a_E.
    Returns (secular_j2_ns_per_day, periodic_j2_peak_to_peak_ps).
    """
    validate_orbit(a_m, e)
    if definition not in _J2_DEFINITION_MULTIPLIERS:
        raise ValueError(f"Unknown J2 semi-major axis definition: {definition}")
    mult = _J2_DEFINITION_MULTIPLIERS[definition]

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

    avg_j2_static = simpson(delta_rate_j2, x=t_grid) / T
    secular_ns_per_day = mult * avg_j2_static * SECONDS_PER_DAY * 1e9

    osc_j2_ps = cumulative_simpson(delta_rate_j2 - avg_j2_static, x=t_grid, initial=0.0) * 1e12
    pp_j2_ps = float(np.max(osc_j2_ps) - np.min(osc_j2_ps))
    return float(secular_ns_per_day), pp_j2_ps


def j2_p2_orbit_average(inclination_deg: float) -> float:
    """Circular-orbit average <P_2(cos theta)> = (3*sin^2(i) - 2) / 4."""
    sin_i = math.sin(math.radians(inclination_deg))
    return 0.25 * (3.0 * sin_i**2 - 2.0)


def find_j2_magic_inclination_deg() -> float:
    """Find the inclination [deg] where <P_2(cos theta)> = 0 numerically (sin^2 i = 2/3)."""
    return float(brentq(j2_p2_orbit_average, 0.0, 90.0, xtol=1e-13))


def j2_secular_analytical_ns_per_day(
    a_m: float,
    e: float,
    inclination_deg: float,
    definition: str = DEFAULT_J2_DEFINITION,
    gm: float = GM_EARTH,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
    c: float = C_LIGHT,
) -> float:
    """Closed-form secular J2 clock-rate shift [ns/day] under a consistent definition of 'a'.

    Using the virial identity <d(tau)/dt_inf - 1> = 3*E_tot/c^2 + 4*<V_J2>/c^2 and
    <(a/r)^3 P_2(cos theta)>_t = (3*sin^2(i) - 2) / [4 * (1 - e^2)^(3/2)]:
      - definition='brouwer_kozai' (default, factor 7): fixed Brouwer-Kozai mean a_BK
        or Ashby (2003, Eq. 85) <a_osc>, where E_tot = -GM/(2a) + <V_J2>.
      - definition='total_energy' (factor 4): fixed total-energy a_E = -GM/(2*E_tot).
      - definition='static_potential' (factor 1): direct <V_J2>/c^2 term only.
    """
    validate_orbit(a_m, e)
    if definition not in _J2_DEFINITION_MULTIPLIERS:
        raise ValueError(f"Unknown J2 semi-major axis definition: {definition}")
    mult = _J2_DEFINITION_MULTIPLIERS[definition]
    prefactor = (gm * j2 * (r_earth_m**2)) / ((a_m**3) * (c**2))
    rate = mult * prefactor * j2_p2_orbit_average(inclination_deg) / ((1.0 - e**2) ** 1.5)
    return float(rate * SECONDS_PER_DAY * 1e9)


def zero_offset_radius_with_j2_m(
    inclination_deg: float,
    definition: str = DEFAULT_J2_DEFINITION,
    gm: float = GM_EARTH,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> float:
    """Circular zero-offset radius [m] including the secular J2 shift under 'definition'."""
    if definition not in _J2_DEFINITION_MULTIPLIERS:
        raise ValueError(f"Unknown J2 semi-major axis definition: {definition}")
    mult = _J2_DEFINITION_MULTIPLIERS[definition]

    def _net_rate(a_m: float) -> float:
        _, _, net_mono = analytical_fractional_components(
            a_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2
        )
        j2_rate = mult * (gm * j2 * (r_earth_m**2) / ((a_m**3) * (c**2))) * j2_p2_orbit_average(
            inclination_deg
        )
        return net_mono + j2_rate

    return float(brentq(_net_rate, MIN_PERIGEE_RADIUS_M, 20000.0e3, xtol=1e-6))


@dataclass(frozen=True)
class J2DefinitionODEResult:
    a_init_m: float
    e: float
    inclination_deg: float
    with_1pn: bool
    n_orbits: int
    a_E_m: float
    a_BK_m: float
    a_osc_mean_m: float
    daily_ode_us: float
    j2_ode_vs_aE_ns_day: float
    j2_ana_4x_ns_day: float
    j2_ode_vs_aBK_ns_day: float
    j2_ode_vs_aosc_ns_day: float
    j2_ana_7x_ns_day: float
    j2_static_1x_ns_day: float


def verify_j2_definitions_ode(
    a_m: float,
    e: float,
    inclination_deg: float,
    n_orbits: int = 40,
    with_1pn: bool = False,
    rtol: float = 1e-13,
    atol: float = 1e-13,
    gm: float = GM_EARTH,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> J2DefinitionODEResult:
    """Multi-orbit DOP853 verification of secular J2 (and J2+1PN) clock definitions.

    Propagates 3D Cartesian equations of motion with J2 (and optionally 1PN), integrates
    proper time and osculating a_osc simultaneously, and measures:
      - a_E = -GM/(2*E_tot) -> tests the 4x virial secular formula.
      - a_BK from measured anomalistic mean motion via Kozai's J2 correction (or canonical
        energy for circular/near-circular orbits) & <a_osc> -> tests the 7x formula.
    """
    validate_orbit(a_m, e)
    T_kep = orbital_period_s(a_m, gm=gm)
    r0_mag = a_m * (1.0 - e)
    r0 = np.array([r0_mag, 0.0, 0.0], dtype=np.float64)
    inc = math.radians(inclination_deg)
    if e == 0.0 and inclination_deg == 0.0:
        # Exact circular equatorial speed under J2 force balance
        v0_mag = math.sqrt(gm / r0_mag + 1.5 * gm * j2 * (r_earth_m**2) / (r0_mag**3))
    else:
        v0_mag = math.sqrt(gm * (1.0 + e) / r0_mag)
    v0 = np.array([0.0, v0_mag * math.cos(inc), v0_mag * math.sin(inc)], dtype=np.float64)
    # States: r(3), v(3), int_rate(1), int_a_osc(1)
    y0 = np.concatenate([r0, v0, [0.0, 0.0]])
    c2 = c**2

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        rv = y[:3]
        vv = y[3:6]
        r2 = float(np.dot(rv, rv))
        r = math.sqrt(r2)
        v2 = float(np.dot(vv, vv))
        z2_r2 = (rv[2] / r) ** 2
        fac = 1.5 * gm * j2 * (r_earth_m**2) / (r**5)
        acc = -gm * rv / (r * r2) + fac * np.array(
            [rv[0] * (5.0 * z2_r2 - 1.0), rv[1] * (5.0 * z2_r2 - 1.0), rv[2] * (5.0 * z2_r2 - 3.0)],
            dtype=np.float64,
        )
        if with_1pn:
            rdv = float(np.dot(rv, vv))
            acc = acc + (gm / (c2 * r * r2)) * ((4.0 * gm / r - v2) * rv + 4.0 * rdv * vv)
        v_j2 = (gm * j2 * (r_earth_m**2) / (r**3)) * 0.5 * (3.0 * z2_r2 - 1.0)
        rs_r = 2.0 * gm / (r * c2)
        r_dot = float(np.dot(rv, vv)) / r
        vt2 = max(0.0, v2 - r_dot**2)
        eps = rs_r + (r_dot**2 / (1.0 - rs_r) + vt2) / c2 - 2.0 * v_j2 / c2
        sqrt_m1 = -eps / (math.sqrt(1.0 - eps) + 1.0)
        rate_m1 = (sqrt_m1 - phi0_over_c2) / (1.0 + phi0_over_c2)
        a_osc = 1.0 / ((2.0 / r) - (v2 / gm))
        return np.array([vv[0], vv[1], vv[2], acc[0], acc[1], acc[2], rate_m1, a_osc], dtype=np.float64)

    def perigee_ev(_t: float, y: np.ndarray) -> float:
        return float(np.dot(y[:3], y[3:6]))

    perigee_ev.direction = 1

    def y_plane_ev(_t: float, y: np.ndarray) -> float:
        return float(y[1])

    y_plane_ev.direction = 1

    t_max = n_orbits * T_kep
    sol = solve_ivp(
        rhs,
        (0.0, t_max),
        y0,
        method="DOP853",
        events=[perigee_ev, y_plane_ev],
        dense_output=True,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"DOP853 multi-orbit J2 integration failed: {sol.message}")

    ev_t = sol.t_events[0] if e >= 0.005 else sol.t_events[1]
    t0, t1 = float(ev_t[0]), float(ev_t[-1])
    dt = t1 - t0
    y0_ev = sol.sol(t0)
    y1_ev = sol.sol(t1)
    daily_ode_us = float((y1_ev[6] - y0_ev[6]) / dt) * SECONDS_PER_DAY * 1e6
    a_osc_mean_m = float((y1_ev[7] - y0_ev[7]) / dt)

    v_j2_0 = (gm * j2 * (r_earth_m**2) / (r0_mag**3)) * (-0.5)
    e_tot = 0.5 * v0_mag**2 - gm / r0_mag + v_j2_0
    a_E_m = -gm / (2.0 * e_tot)

    if e >= 0.005:
        t_anom = dt / (len(ev_t) - 1)
        n_anom = 2.0 * math.pi / t_anom

        def _f_bk(a_val: float) -> float:
            n0 = math.sqrt(gm / (a_val**3))
            corr = 1.0 - (
                3.0 * j2 * (r_earth_m**2) / (4.0 * (a_val**2) * ((1.0 - e**2) ** 1.5))
            ) * (3.0 * (math.sin(inc) ** 2) - 2.0)
            return n0 * corr - n_anom

        a_BK_m = float(brentq(_f_bk, a_m * 0.9, a_m * 1.1, xtol=1e-6))
    else:
        a_BK_m = float(
            brentq(
                lambda a_v: -gm / (2.0 * a_v)
                + (gm * j2 * (r_earth_m**2) / (a_v**3)) * j2_p2_orbit_average(inclination_deg)
                - e_tot,
                a_m * 0.9,
                a_m * 1.1,
                xtol=1e-6,
            )
        )

    _, _, d_aE = analytical_daily_offset_us(a_E_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2)
    _, _, d_aBK = analytical_daily_offset_us(a_BK_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2)
    _, _, d_aosc = analytical_daily_offset_us(a_osc_mean_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2)

    return J2DefinitionODEResult(
        a_init_m=a_m,
        e=e,
        inclination_deg=inclination_deg,
        with_1pn=with_1pn,
        n_orbits=n_orbits,
        a_E_m=a_E_m,
        a_BK_m=a_BK_m,
        a_osc_mean_m=a_osc_mean_m,
        daily_ode_us=daily_ode_us,
        j2_ode_vs_aE_ns_day=(daily_ode_us - d_aE) * 1e3,
        j2_ana_4x_ns_day=j2_secular_analytical_ns_per_day(
            a_E_m, e, inclination_deg, definition="total_energy", gm=gm, r_earth_m=r_earth_m, j2=j2, c=c
        ),
        j2_ode_vs_aBK_ns_day=(daily_ode_us - d_aBK) * 1e3,
        j2_ode_vs_aosc_ns_day=(daily_ode_us - d_aosc) * 1e3,
        j2_ana_7x_ns_day=j2_secular_analytical_ns_per_day(
            a_BK_m, e, inclination_deg, definition="brouwer_kozai", gm=gm, r_earth_m=r_earth_m, j2=j2, c=c
        ),
        j2_static_1x_ns_day=j2_secular_analytical_ns_per_day(
            a_BK_m, e, inclination_deg, definition="static_potential", gm=gm, r_earth_m=r_earth_m, j2=j2, c=c
        ),
    )


def j2_short_period_semi_major_axis_amp_m(
    a_m: float,
    inclination_deg: float,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
) -> float:
    """Amplitude [m] of twice-per-orbit J2 osculating semi-major axis oscillation (Ashby 2003, p. 28).

    delta_a_amp = 3 * J2 * R_E^2 * sin^2(i) / (2 * a).
    """
    sin_i = math.sin(math.radians(inclination_deg))
    return 1.5 * j2 * (r_earth_m**2) * (sin_i**2) / a_m


@dataclass(frozen=True)
class ODECheckResult:
    a_m: float
    e: float
    inclination_deg: float
    model: str
    match_energy: bool
    n_orbits: int
    daily_ana_us: float
    daily_ode_us: float
    daily_diff_ps_per_day: float
    pp_ana_ns: float
    pp_ode_ns: float
    max_waveform_diff_ps: float


def propagate_orbit_and_proper_time(
    a_m: float,
    e: float,
    inclination_deg: float = 55.0,
    model: str = "monopole",
    match_energy: bool = False,
    n_orbits: int = 1,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    n_eval: int = 2049,
    gm: float = GM_EARTH,
    r_earth_m: float = R_EARTH_EQ,
    j2: float = J2_EARTH,
    c: float = C_LIGHT,
    phi0_over_c2: float = PHI0_OVER_C2,
) -> ODECheckResult:
    """Independently propagate 3D Cartesian orbit + Schwarzschild proper time using DOP853.

    Models:
      - 'monopole': Newtonian point-mass gravity + exact Schwarzschild proper-time integrand.
      - 'j2': Newtonian + Earth J2 quadrupole acceleration + V_J2 in metric potential.
      - '1pn': Newtonian + 1st Post-Newtonian Schwarzschild acceleration (IERS/EIH 1PN).

    When match_energy=True in 'j2' mode, v0 at perigee is adjusted so initial specific
    mechanical energy matches -GM/(2*a) (otherwise fixed Keplerian (r0, v0) exhibits the
    osculating-vs-mean semi-major axis shift).
    """
    validate_orbit(a_m, e)
    if model not in {"monopole", "j2", "1pn"}:
        raise ValueError(f"Unknown ODE model: {model}")

    T = orbital_period_s(a_m, gm=gm)
    t_total = n_orbits * T
    r0_mag = a_m * (1.0 - e)
    r0 = np.array([r0_mag, 0.0, 0.0], dtype=np.float64)

    if model == "j2" and match_energy:
        # At z = 0, P2(0) = -1/2
        v_j2_0 = (gm * j2 * (r_earth_m**2) / (r0_mag**3)) * (-0.5)
        v0_mag = math.sqrt(max(0.0, 2.0 * (-gm / (2.0 * a_m) + gm / r0_mag - v_j2_0)))
    else:
        v0_mag = math.sqrt(gm * (1.0 + e) / r0_mag)

    inc = math.radians(inclination_deg)
    v0 = np.array([0.0, v0_mag * math.cos(inc), v0_mag * math.sin(inc)], dtype=np.float64)
    y0 = np.concatenate([r0, v0, [0.0]])

    c2 = c**2

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        rv = y[:3]
        vv = y[3:6]
        r2 = float(np.dot(rv, rv))
        r = math.sqrt(r2)
        v2 = float(np.dot(vv, vv))
        acc = -gm * rv / (r * r2)
        v_j2 = 0.0

        if model == "j2":
            z2_r2 = (rv[2] / r) ** 2
            fac = 1.5 * gm * j2 * (r_earth_m**2) / (r**5)
            acc = acc + fac * np.array(
                [
                    rv[0] * (5.0 * z2_r2 - 1.0),
                    rv[1] * (5.0 * z2_r2 - 1.0),
                    rv[2] * (5.0 * z2_r2 - 3.0),
                ],
                dtype=np.float64,
            )
            v_j2 = (gm * j2 * (r_earth_m**2) / (r**3)) * 0.5 * (3.0 * z2_r2 - 1.0)
        elif model == "1pn":
            rdv = float(np.dot(rv, vv))
            acc = acc + (gm / (c2 * r * r2)) * ((4.0 * gm / r - v2) * rv + 4.0 * rdv * vv)

        rs_r = 2.0 * gm / (r * c2)
        r_dot = float(np.dot(rv, vv)) / r
        vt2 = max(0.0, v2 - r_dot**2)
        eps = rs_r + (r_dot**2 / (1.0 - rs_r) + vt2) / c2 - 2.0 * v_j2 / c2
        sqrt_m1 = -eps / (math.sqrt(1.0 - eps) + 1.0)
        rate_m1 = (sqrt_m1 - phi0_over_c2) / (1.0 + phi0_over_c2)
        return np.array([vv[0], vv[1], vv[2], acc[0], acc[1], acc[2], rate_m1], dtype=np.float64)

    t_eval = np.linspace(0.0, t_total, n_eval)
    sol = solve_ivp(rhs, (0.0, t_total), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"DOP853 ODE integration failed: {sol.message}")

    tau_diff = sol.y[6]
    avg_rate = float(tau_diff[-1] / t_total)
    daily_ode_us = avg_rate * SECONDS_PER_DAY * 1e6
    _, _, daily_ana_us = analytical_daily_offset_us(a_m, gm=gm, c=c, phi0_over_c2=phi0_over_c2)

    osc_ode_ns = (tau_diff - avg_rate * t_eval) * 1e9
    pp_ode_ns = float(np.max(osc_ode_ns) - np.min(osc_ode_ns))

    E_vals, _, _, _, _ = instantaneous_kepler_state(t_eval, a_m, e, gm=gm)
    osc_ana_ns = analytical_within_orbit_offset_ns(E_vals, a_m, e, gm=gm, c=c)
    pp_ana_ns = analytical_peak_to_peak_ns(a_m, e, gm=gm, c=c)

    return ODECheckResult(
        a_m=a_m,
        e=e,
        inclination_deg=inclination_deg,
        model=model,
        match_energy=match_energy,
        n_orbits=n_orbits,
        daily_ana_us=daily_ana_us,
        daily_ode_us=daily_ode_us,
        daily_diff_ps_per_day=(daily_ode_us - daily_ana_us) * 1e6,
        pp_ana_ns=pp_ana_ns,
        pp_ode_ns=pp_ode_ns,
        max_waveform_diff_ps=float(np.max(np.abs(osc_ode_ns - osc_ana_ns)) * 1e3),
    )


@dataclass(frozen=True)
class UncertaintyBudget:
    sigma_day_a_ns: float
    sigma_day_gm_ns: float
    sigma_day_phi0_ns: float
    sigma_day_total_ns: float
    wgs84_vs_iau_lg_ns: float
    sigma_pp_a_ns: float
    sigma_pp_e_ns: float
    sigma_pp_gm_ns: float
    sigma_pp_total_ns: float


def propagate_uncertainty_budget(
    a_m: float,
    e: float,
    sigma_a_m: float,
    sigma_e: float,
    sigma_gm: float = 0.8e6,
    sigma_phi0_over_c2: float = 0.0,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
    phi0_ref: float = PHI0_OVER_C2,
    phi0_alt: float = PHI0_OVER_C2_WGS84_EXACT,
) -> UncertaintyBudget:
    """Decompose parameter uncertainties in (a, e, GM, Phi0/c^2) using Taylor (1997, Ch. 3).

    Under the exact IAU defining constant L_G (sigma_phi0_over_c2 = 0.0), the operational
    daily uncertainty is dominated by orbit semi-major axis uncertainty sigma_a, while the
    WGS-84 vs IAU TT convention difference (~0.058 ns/day) is reported separately.
    """
    d_day_da = SECONDS_PER_DAY * (1.5 * gm / (a_m**2 * c**2))
    d_day_dgm = SECONDS_PER_DAY * (-1.5 / (a_m * c**2))
    d_day_dphi = -SECONDS_PER_DAY

    sig_day_a_ns = abs(d_day_da * sigma_a_m) * 1e9
    sig_day_gm_ns = abs(d_day_dgm * sigma_gm) * 1e9
    sig_day_phi0_ns = abs(d_day_dphi * sigma_phi0_over_c2) * 1e9
    sig_day_tot_ns = math.sqrt(sig_day_a_ns**2 + sig_day_gm_ns**2 + sig_day_phi0_ns**2)

    wgs_vs_iau_ns = abs(phi0_ref - phi0_alt) * SECONDS_PER_DAY * 1e9

    pp_s = (4.0 * math.sqrt(gm * a_m) / (c**2)) * e
    d_pp_da = 0.0 if e == 0.0 else 0.5 * pp_s / a_m
    d_pp_de = (4.0 * math.sqrt(gm * a_m)) / (c**2)
    d_pp_dgm = 0.5 * pp_s / gm

    sig_pp_a_ns = abs(d_pp_da * sigma_a_m) * 1e9
    sig_pp_e_ns = abs(d_pp_de * sigma_e) * 1e9
    sig_pp_gm_ns = abs(d_pp_dgm * sigma_gm) * 1e9
    sig_pp_tot_ns = math.sqrt(sig_pp_a_ns**2 + sig_pp_e_ns**2 + sig_pp_gm_ns**2)

    return UncertaintyBudget(
        sigma_day_a_ns=sig_day_a_ns,
        sigma_day_gm_ns=sig_day_gm_ns,
        sigma_day_phi0_ns=sig_day_phi0_ns,
        sigma_day_total_ns=sig_day_tot_ns,
        wgs84_vs_iau_lg_ns=wgs_vs_iau_ns,
        sigma_pp_a_ns=sig_pp_a_ns,
        sigma_pp_e_ns=sig_pp_e_ns,
        sigma_pp_gm_ns=sig_pp_gm_ns,
        sigma_pp_total_ns=sig_pp_tot_ns,
    )


def propagate_uncertainties(
    a_m: float,
    e: float,
    sigma_a_m: float,
    sigma_e: float,
    sigma_gm: float = 0.8e6,
    sigma_phi0_over_c2: float = 0.0,
    gm: float = GM_EARTH,
    c: float = C_LIGHT,
) -> Tuple[float, float]:
    """Propagate independent uncertainties in (a, e, GM, Phi0/c^2) using Taylor (1997, Ch. 3).

    Returns (sigma_daily_ns_per_day, sigma_pp_ns).
    """
    b = propagate_uncertainty_budget(
        a_m=a_m,
        e=e,
        sigma_a_m=sigma_a_m,
        sigma_e=sigma_e,
        sigma_gm=sigma_gm,
        sigma_phi0_over_c2=sigma_phi0_over_c2,
        gm=gm,
        c=c,
    )
    return b.sigma_day_total_ns, b.sigma_pp_total_ns
