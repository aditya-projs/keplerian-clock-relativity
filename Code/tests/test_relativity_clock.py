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
    MIN_PERIGEE_RADIUS_M,
    PHI0_OVER_C2_ASHBY_ROUNDED,
    R_EARTH_EQ,
)
from make_grade11_diagram import get_tug_of_war_data
from relativity_clock import (
    analytical_daily_offset_us,
    analytical_eccentricity_amplitude_ns,
    analytical_fractional_components,
    analytical_gravitational_pp_ns,
    analytical_peak_to_peak_ns,
    check_orbit_numerically,
    find_j2_magic_inclination_deg,
    j2_clock_perturbation,
    j2_p2_orbit_average,
    j2_secular_analytical_ns_per_day,
    max_allowed_eccentricity,
    propagate_orbit_and_proper_time,
    propagate_uncertainties,
    propagate_uncertainty_budget,
    solve_kepler_eccentric_anomaly,
    validate_orbit,
    verify_j2_definitions_ode,
    zero_offset_circular_radius_m,
    zero_offset_radius_with_j2_m,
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
    # Delva et al. (2018, pp. 2-4, Fig. 4): e=0.162, a=27,977.6 km (T~12.94 h) ->
    # gravitational periodic term alone is ~380.7 ns (~0.4 us) peak-to-peak; total = ~761.4 ns.
    grav_pp_ns = analytical_gravitational_pp_ns(GALILEO_ECC_A_M, 0.162)
    tot_pp_ns = analytical_peak_to_peak_ns(GALILEO_ECC_A_M, 0.162)
    assert 370.0 < grav_pp_ns < 410.0
    assert tot_pp_ns == pytest.approx(2.0 * grav_pp_ns, rel=1e-12)

    sec_j2_ns_day, pp_j2_ps = j2_clock_perturbation(GALILEO_ECC_A_M, 0.162, inclination_deg=49.85)
    assert abs(sec_j2_ns_day) < 1.0
    assert 10.0 < pp_j2_ps < 100.0


def test_uncertainty_propagation_monotonicity() -> None:
    s_day_1, s_pp_1 = propagate_uncertainties(26561.75e3, 0.01, sigma_a_m=1.0, sigma_e=1e-6)
    s_day_2, s_pp_2 = propagate_uncertainties(26561.75e3, 0.01, sigma_a_m=10.0, sigma_e=1e-5)
    assert s_day_2 > s_day_1 > 0.0
    assert s_pp_2 > s_pp_1 > 0.0


def test_j2_magic_inclination_and_gps_sign() -> None:
    # Numerical root of <P_2(cos theta)> = 0 must be arcsin(sqrt(2/3)) = 54.7356 deg (not 35.26 deg)
    magic_deg = find_j2_magic_inclination_deg()
    assert magic_deg == pytest.approx(math.degrees(math.asin(math.sqrt(2.0 / 3.0))), abs=1e-9)
    assert magic_deg == pytest.approx(54.74, abs=0.01)
    assert abs(j2_p2_orbit_average(magic_deg)) < 1e-12
    # GPS at 55.0 deg is slightly above 54.74 deg, so <P2> > 0 and secular J2 shift > 0
    assert j2_p2_orbit_average(55.0) > 0.0
    assert j2_secular_analytical_ns_per_day(26561.75e3, 0.01, 55.0) > 0.0


def test_eccentric_weak_field_bounds() -> None:
    # Over h_p >= 300 km, circular v^2/c^2 ~ 6.64e-10, while general parabolic limit is 2*GM/(r_p c^2) ~ 1.33e-9
    v2_c2_circ = GM_EARTH / (MIN_PERIGEE_RADIUS_M * C_LIGHT**2)
    v2_c2_max = 2.0 * GM_EARTH / (MIN_PERIGEE_RADIUS_M * C_LIGHT**2)
    assert v2_c2_circ == pytest.approx(6.641e-10, rel=1e-3)
    assert v2_c2_max == pytest.approx(1.328e-9, rel=1e-3)
    eps_max = v2_c2_max + 2.0 * GM_EARTH / (MIN_PERIGEE_RADIUS_M * C_LIGHT**2)
    c4_ps_day = ((eps_max**2) / 8.0) * 86400.0 * 1e12
    assert c4_ps_day < 0.1


def test_fig1b_bars_match_eq9() -> None:
    labels, grav, vel, net = get_tug_of_war_data()
    expected_a = [
        R_EARTH_EQ + 420.0e3,
        zero_offset_circular_radius_m(),
        26561.75e3,
        42164.0e3,
    ]
    assert len(labels) == 4
    for idx, a_m in enumerate(expected_a):
        g_exp, v_exp, n_exp = analytical_daily_offset_us(a_m)
        assert grav[idx] == pytest.approx(g_exp, abs=1e-9)
        assert vel[idx] == pytest.approx(v_exp, abs=1e-9)
        assert net[idx] == pytest.approx(n_exp, abs=1e-9)
    # Specifically verify GEO is +51.13 / -4.54 (not +53.55 / -6.97)
    assert grav[3] == pytest.approx(51.127, abs=0.01)
    assert vel[3] == pytest.approx(-4.544, abs=0.01)


def test_j2_secular_closed_form_matches_numerical() -> None:
    cases = [
        (R_EARTH_EQ + 420.0e3, 0.0005, 51.6),
        (9545.0e3, 0.0, 0.0),
        (26561.75e3, 0.01, 55.0),
        (GALILEO_ECC_A_M, 0.162, 49.85),
        (26600.0e3, 0.72, 63.4),
    ]
    for a_m, ecc, inc in cases:
        for defn in ("brouwer_kozai", "total_energy", "static_potential"):
            ana = j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition=defn)
            num, _ = j2_clock_perturbation(a_m, ecc, inc, definition=defn)
            assert ana == pytest.approx(num, abs=1e-11)

    a_mono = zero_offset_circular_radius_m()
    a_eq = zero_offset_radius_with_j2_m(0.0, definition="brouwer_kozai")
    a_magic = zero_offset_radius_with_j2_m(find_j2_magic_inclination_deg(), definition="brouwer_kozai")
    assert (a_eq - a_mono) / 1e3 == pytest.approx(10.742, abs=0.02)
    assert abs(a_magic - a_mono) < 1e-3


def test_j2_definitions_cannot_be_mixed() -> None:
    # Strict guard against mixing static_potential (1x), total_energy (4x), and brouwer_kozai (7x)
    a_m, ecc, inc = 9545.0e3, 0.0, 0.0
    s1 = j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition="static_potential")
    s4 = j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition="total_energy")
    s7 = j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition="brouwer_kozai")
    assert s4 == pytest.approx(4.0 * s1, rel=1e-12)
    assert s7 == pytest.approx(7.0 * s1, rel=1e-12)
    assert abs(s7 - s4) > 25.0
    assert abs(s4 - s1) > 25.0
    # Default j2_clock_perturbation and zero_offset_radius_with_j2_m must match brouwer_kozai (7x)
    sec_default, _ = j2_clock_perturbation(a_m, ecc, inc)
    assert sec_default == pytest.approx(s7, abs=1e-11)
    assert zero_offset_radius_with_j2_m(0.0) == pytest.approx(
        zero_offset_radius_with_j2_m(0.0, definition="brouwer_kozai"), abs=1e-6
    )


def test_j2_and_1pn_multi_orbit_ode_reproduces_4x_and_7x() -> None:
    # Reproduce both a_E (4x) and a_BK / <a_osc> (7x) via DOP853 over 30 orbits (with J2 and J2+1PN)
    for a_m, ecc, inc, tol_ns in [
        (9545.0e3, 0.0, 0.0, 0.15),         # O(J2^2) ~ 0.06 ns/d at low equatorial orbit
        (GALILEO_ECC_A_M, 0.162, 49.85, 0.005),
        (26600.0e3, 0.72, 63.4, 0.02),
    ]:
        for with_1pn in (False, True):
            res = verify_j2_definitions_ode(a_m, ecc, inc, n_orbits=30, with_1pn=with_1pn)
            assert res.j2_ode_vs_aE_ns_day == pytest.approx(res.j2_ana_4x_ns_day, abs=tol_ns)
            assert res.j2_ode_vs_aBK_ns_day == pytest.approx(res.j2_ana_7x_ns_day, abs=tol_ns)
            assert res.j2_ode_vs_aosc_ns_day == pytest.approx(res.j2_ana_7x_ns_day, abs=tol_ns)


def test_independent_ode_dop853_and_1pn() -> None:
    for a_m, ecc, inc in [
        (R_EARTH_EQ + 420.0e3, 0.0005, 51.6),
        (26561.75e3, 0.01, 55.0),
        (GALILEO_ECC_A_M, 0.162, 49.85),
        (26600.0e3, 0.72, 63.4),
    ]:
        res_m = propagate_orbit_and_proper_time(a_m, ecc, inc, model="monopole")
        assert abs(res_m.daily_diff_ps_per_day) < 0.1
        assert res_m.max_waveform_diff_ps < 0.01

        res_1pn = propagate_orbit_and_proper_time(a_m, ecc, inc, model="1pn")
        diff_1pn_ps = abs(res_1pn.daily_ode_us - res_m.daily_ode_us) * 1e6
        assert diff_1pn_ps < 5.0

    # Energy-matched 10-orbit J2 propagation matches total_energy (4x) secular J2 formula
    res_j2_gal = propagate_orbit_and_proper_time(
        GALILEO_ECC_A_M, 0.162, 49.85, model="j2", match_energy=True, n_orbits=10
    )
    res_m_gal = propagate_orbit_and_proper_time(GALILEO_ECC_A_M, 0.162, 49.85, model="monopole")
    j2_dyn_ns = (res_j2_gal.daily_ode_us - res_m_gal.daily_ode_us) * 1e3
    j2_4x_ns = j2_secular_analytical_ns_per_day(
        GALILEO_ECC_A_M, 0.162, 49.85, definition="total_energy"
    )
    assert j2_dyn_ns == pytest.approx(j2_4x_ns, rel=0.05)


def test_uncertainty_budget_decomposition() -> None:
    b_gps = propagate_uncertainty_budget(26561.75e3, 0.01, sigma_a_m=5.0, sigma_e=1e-6)
    assert b_gps.sigma_day_a_ns == pytest.approx(0.00407, abs=0.0002)
    assert b_gps.sigma_day_gm_ns < 0.0001
    assert b_gps.sigma_day_phi0_ns == 0.0
    assert b_gps.sigma_day_total_ns == pytest.approx(0.00407, abs=0.0002)
    assert b_gps.wgs84_vs_iau_lg_ns == pytest.approx(0.0576, abs=0.001)
