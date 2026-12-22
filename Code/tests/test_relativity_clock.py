"""Unit and validation tests for relativistic satellite clock offsets."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from constants import (
    C_LIGHT,
    GALILEO_ECC_A_M,
    GM_EARTH,
    PHI0_OVER_C2_ASHBY_ROUNDED,
    R_EARTH_EQ,
)
from relativity_clock import (
    analytical_daily_offset_us,
    analytical_eccentricity_amplitude_ns,
    analytical_fractional_components,
    analytical_gravitational_pp_ns,
    analytical_peak_to_peak_ns,
    check_orbit_numerically,
    j2_clock_perturbation,
    max_allowed_eccentricity,
    propagate_uncertainties,
    solve_kepler_eccentric_anomaly,
    validate_orbit,
    zero_offset_circular_radius_m,
)


def test_perigee_constraint_enforced() -> None:
    # Valid 300 km circular orbit
    validate_orbit(R_EARTH_EQ + 300.0e3, 0.0)
    # Valid Molniya-like orbit (r_p = 26600*(1 - 0.72) = 7448 km > 6678.137 km)
    validate_orbit(26600.0e3, 0.72)

    # Invalid sub-300 km circular orbit
    with pytest.raises(ValueError, match="perigee"):
        validate_orbit(R_EARTH_EQ + 250.0e3, 0.0)

    # Invalid eccentric orbit dipping below 300 km
    with pytest.raises(ValueError, match="perigee"):
        validate_orbit(10000.0e3, 0.40)

    assert max_allowed_eccentricity(R_EARTH_EQ + 300.0e3) == pytest.approx(0.0, abs=1e-12)


def test_kepler_solver_machine_precision() -> None:
    mean_anomalies = np.linspace(0.0, 2.0 * np.pi, 500)
    for ecc in [0.0, 0.01, 0.162, 0.75]:
        E = solve_kepler_eccentric_anomaly(mean_anomalies, ecc)
        residual = np.abs(E - ecc * np.sin(E) - mean_anomalies)
        assert np.max(residual) < 1e-13


def test_ashby_gps_circular_benchmark() -> None:
    # Ashby (2003, p. 16, Eq. 35; p. 28, a_0 = 26,561.75 km)
    a_gps = 26561.75e3
    grav, vel, net = analytical_fractional_components(
        a_gps, phi0_over_c2=PHI0_OVER_C2_ASHBY_ROUNDED
    )
    # Ashby Eq. (35) gives -4.4647e-10 for receiver correction, so satellite clock runs fast by +4.4647e-10
    assert net == pytest.approx(4.4647e-10, abs=1e-14)

    _, _, daily_us = analytical_daily_offset_us(a_gps)
    assert daily_us == pytest.approx(38.575, abs=0.01)
    assert grav > 0.0 and vel < 0.0


def test_ashby_zero_offset_radius_benchmark() -> None:
    # Ashby (2003, p. 16, Fig. 2): "The effects cancel at a ~ 9545 km."
    a_zero_km = zero_offset_circular_radius_m() / 1e3
    assert a_zero_km == pytest.approx(9545.0, abs=3.0)
    _, _, net_at_zero = analytical_fractional_components(a_zero_km * 1e3)
    assert abs(net_at_zero) < 1e-16


def test_ashby_gps_eccentricity_amplitude() -> None:
    # Ashby (2003, p. 17, Eq. 39): coeff = 4.4428e-10 s/m^(1/2), GPS e=0.01 -> ~23 ns
    coeff = 2.0 * math.sqrt(GM_EARTH) / (C_LIGHT**2)
    assert coeff == pytest.approx(4.4428e-10, rel=1e-4)

    amp_ns = analytical_eccentricity_amplitude_ns(26561.75e3, 0.01)
    assert amp_ns == pytest.approx(22.90, abs=0.1)


def test_numerical_integration_checks_analytical_across_regimes() -> None:
    cases = [
        (R_EARTH_EQ + 420.0e3, 0.0005),  # LEO
        (26561.75e3, 0.0),               # GPS circular
        (26561.75e3, 0.01),              # GPS nominal eccentric
        (GALILEO_ECC_A_M, 0.162),        # Galileo eccentric
        (26600.0e3, 0.72),               # Molniya HEO
    ]
    for a_m, e in cases:
        res = check_orbit_numerically(a_m, e, n_steps=4096)
        # Weak-field numerical integration must match analytical formulas to < 1e-4 ps/day & < 0.1 ps
        assert res.daily_err_wf_ps_per_day < 1e-3
        assert abs(res.daily_quad_wf_us - res.daily_ana_us) * 1e6 < 1e-3
        assert res.max_waveform_err_wf_ps < 0.1
        # Exact Schwarzschild agrees to sub-picosecond level in weak Earth field
        assert res.daily_err_sch_ps_per_day < 1.0
        assert res.max_waveform_err_sch_ps < 1.0


def test_numerical_simpson_convergence_order() -> None:
    # Verify error shrinks rapidly as N increases for Molniya (e=0.72)
    r_coarse = check_orbit_numerically(26600.0e3, 0.72, n_steps=128)
    r_fine = check_orbit_numerically(26600.0e3, 0.72, n_steps=2048)
    assert r_fine.max_waveform_err_wf_ps < r_coarse.max_waveform_err_wf_ps
    assert r_fine.max_waveform_err_wf_ps < 0.05


def test_galileo_eccentric_and_j2_order_of_magnitude() -> None:
    # Delva et al. (2018, pp. 2-4, Fig. 4): e=0.162, T~13h -> gravitational periodic term
    # alone is ~381 ns (~0.4 us) peak-to-peak; total (grav + velocity) is 2x = ~763 ns.
    grav_pp_ns = analytical_gravitational_pp_ns(GALILEO_ECC_A_M, 0.162)
    tot_pp_ns = analytical_peak_to_peak_ns(GALILEO_ECC_A_M, 0.162)
    assert 370.0 < grav_pp_ns < 410.0
    assert tot_pp_ns == pytest.approx(2.0 * grav_pp_ns, rel=1e-12)

    sec_j2_ns_day, pp_j2_ps = j2_clock_perturbation(GALILEO_ECC_A_M, 0.162, inclination_deg=55.0)
    assert abs(sec_j2_ns_day) < 5.0
    assert 10.0 < pp_j2_ps < 100.0


def test_uncertainty_propagation_monotonicity() -> None:
    s_day_1, s_pp_1 = propagate_uncertainties(26561.75e3, 0.01, sigma_a_m=1.0, sigma_e=1e-6)
    s_day_2, s_pp_2 = propagate_uncertainties(26561.75e3, 0.01, sigma_a_m=10.0, sigma_e=1e-5)
    assert s_day_2 > s_day_1 > 0.0
    assert s_pp_2 > s_pp_1 > 0.0
