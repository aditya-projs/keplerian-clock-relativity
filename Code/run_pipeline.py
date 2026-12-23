"""End-to-end simulation, validation, sweep, and uncertainty pipeline (Stages C, D, E).

Generates all raw CSV/JSON data in Data/ and provenance/summary metrics in Results/.
Every number reported in the manuscript comes directly from these saved outputs.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
RESULTS_DIR = ROOT / "Results"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from constants import (
    C_LIGHT,
    GALILEO_ECC_A_M,
    GM_EARTH,
    J2_EARTH,
    MIN_PERIGEE_ALT_M,
    MIN_PERIGEE_RADIUS_M,
    ORBIT_CATALOG,
    PHI0_OVER_C2,
    PHI0_OVER_C2_ASHBY_ROUNDED,
    PHI0_OVER_C2_IAU_TT,
    PHI0_OVER_C2_WGS84_EXACT,
    R_EARTH_EQ,
    SECONDS_PER_DAY,
)
from relativity_clock import (
    analytical_daily_offset_us,
    analytical_eccentricity_amplitude_ns,
    analytical_fractional_components,
    analytical_gravitational_pp_ns,
    analytical_peak_to_peak_ns,
    analytical_within_orbit_offset_ns,
    apogee_radius_m,
    check_orbit_numerically,
    find_j2_magic_inclination_deg,
    instantaneous_kepler_state,
    j2_clock_perturbation,
    j2_secular_analytical_ns_per_day,
    j2_short_period_semi_major_axis_amp_m,
    max_allowed_eccentricity,
    orbital_period_s,
    perigee_altitude_m,
    propagate_orbit_and_proper_time,
    propagate_uncertainties,
    propagate_uncertainty_budget,
    schwarzschild_rate_minus_one,
    verify_j2_definitions_ode,
    weak_field_rate_minus_one,
    zero_offset_circular_radius_m,
    zero_offset_radius_with_j2_m,
)


def run_stage_c_validation() -> dict:
    """Validate analytical and numerical solvers against Ashby (2003) and convergence."""
    # 1. Ashby GPS circular benchmark (p. 16, Eq. 35; p. 28)
    a_gps = 26561.75e3
    g_ash, v_ash, net_ash = analytical_fractional_components(
        a_gps, phi0_over_c2=PHI0_OVER_C2_ASHBY_ROUNDED
    )
    g_wgs, v_wgs, net_wgs = analytical_fractional_components(a_gps, phi0_over_c2=PHI0_OVER_C2)
    g_us, v_us, net_us = analytical_daily_offset_us(a_gps, phi0_over_c2=PHI0_OVER_C2)

    # 2. Zero-offset circular radius benchmark (Ashby 2003, p. 16, Fig. 2: a ~ 9545 km)
    a_zero_m = zero_offset_circular_radius_m(phi0_over_c2=PHI0_OVER_C2)
    a_zero_ashby_m = zero_offset_circular_radius_m(phi0_over_c2=PHI0_OVER_C2_ASHBY_ROUNDED)

    # 3. GPS e=0.01 periodic amplitude (Ashby 2003, p. 17: ~23 ns)
    gps_e001_amp_ns = analytical_eccentricity_amplitude_ns(a_gps, 0.01)

    # 4. Numerical quadrature convergence study for Molniya (e=0.72) & Galileo (e=0.162)
    conv_rows = []
    for label, a_m, ecc in [
        ("Galileo_ecc", GALILEO_ECC_A_M, 0.162),
        ("Molniya_HEO", 26600.0e3, 0.72),
    ]:
        for n_steps in [64, 128, 256, 512, 1024, 2048, 4096]:
            res = check_orbit_numerically(a_m, ecc, n_steps=n_steps)
            conv_rows.append(
                {
                    "orbit": label,
                    "a_km": a_m / 1e3,
                    "e": ecc,
                    "n_steps": n_steps,
                    "daily_ana_us": res.daily_ana_us,
                    "daily_simpson_wf_us": res.daily_simpson_wf_us,
                    "daily_quad_wf_us": res.daily_quad_wf_us,
                    "daily_simpson_sch_us": res.daily_simpson_sch_us,
                    "daily_err_wf_ps_day": res.daily_err_wf_ps_per_day,
                    "daily_err_sch_ps_day": res.daily_err_sch_ps_per_day,
                    "pp_ana_ns": res.pp_ana_ns,
                    "pp_num_wf_ns": res.pp_num_wf_ns,
                    "max_waveform_err_wf_ps": res.max_waveform_err_wf_ps,
                    "max_waveform_err_sch_ps": res.max_waveform_err_sch_ps,
                }
            )
    pd.DataFrame(conv_rows).to_csv(DATA_DIR / "stage_c_convergence.csv", index=False)

    # 5. Truly independent 3D Cartesian ODE propagation (DOP853, rtol=1e-12)
    ode_cases = [
        ("LEO (ISS-like)", R_EARTH_EQ + 420.0e3, 0.0005, 51.6),
        ("GPS (e = 0.01)", 26561.75e3, 0.01, 55.0),
        ("Galileo (eccentric 5/6)", GALILEO_ECC_A_M, 0.162, 49.85),
        ("Molniya (HEO)", 26600.0e3, 0.72, 63.4),
    ]
    ode_rows = []
    for label, a_m, ecc, inc in ode_cases:
        res_m = propagate_orbit_and_proper_time(a_m, ecc, inc, model="monopole")
        res_1pn = propagate_orbit_and_proper_time(a_m, ecc, inc, model="1pn")
        res_j2_fixed = propagate_orbit_and_proper_time(a_m, ecc, inc, model="j2", match_energy=False, n_orbits=1)
        res_j2_emat = propagate_orbit_and_proper_time(a_m, ecc, inc, model="j2", match_energy=True, n_orbits=10)
        ode_rows.append(
            {
                "orbit": label,
                "a_km": a_m / 1e3,
                "e": ecc,
                "inclination_deg": inc,
                "daily_ana_us": res_m.daily_ana_us,
                "daily_ode_monopole_us": res_m.daily_ode_us,
                "monopole_vs_ana_ps_day": res_m.daily_diff_ps_per_day,
                "monopole_waveform_diff_ps": res_m.max_waveform_diff_ps,
                "daily_ode_1pn_us": res_1pn.daily_ode_us,
                "1pn_minus_monopole_ps_day": (res_1pn.daily_ode_us - res_m.daily_ode_us) * 1e6,
                "j2_fixed_ic_minus_mono_ns_day": (res_j2_fixed.daily_ode_us - res_m.daily_ode_us) * 1e3,
                "j2_emat_10orb_minus_mono_ns_day": (res_j2_emat.daily_ode_us - res_m.daily_ode_us) * 1e3,
                "j2_static_analytical_ns_day": j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition="static_potential"),
                "j2_energy_4x_analytical_ns_day": j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition="total_energy"),
                "j2_bk_7x_analytical_ns_day": j2_secular_analytical_ns_per_day(a_m, ecc, inc, definition="brouwer_kozai"),
                "pp_ana_ns": res_m.pp_ana_ns,
                "pp_ode_monopole_ns": res_m.pp_ode_ns,
                "pp_ode_j2_fixed_ns": res_j2_fixed.pp_ode_ns,
            }
        )
    ode_df = pd.DataFrame(ode_rows)
    ode_df.to_csv(DATA_DIR / "stage_c_ode_verification.csv", index=False)

    # 6. Multi-orbit DOP853 verification of J2 and J2+1PN semi-major axis definitions (4x a_E vs 7x a_BK)
    j2_ode_rows = []
    for label, a_m, ecc, inc in [
        ("Zero-offset (Ashby)", 9545.0e3, 0.0, 0.0),
        ("LEO (ISS-like)", R_EARTH_EQ + 420.0e3, 0.0005, 51.6),
        ("GPS (e = 0.01)", 26561.75e3, 0.01, 55.0),
        ("Galileo (eccentric 5/6)", GALILEO_ECC_A_M, 0.162, 49.85),
        ("Molniya (HEO)", 26600.0e3, 0.72, 63.4),
    ]:
        for with_1pn in (False, True):
            jr = verify_j2_definitions_ode(a_m, ecc, inc, n_orbits=35, with_1pn=with_1pn)
            j2_ode_rows.append(
                {
                    "orbit": label,
                    "a_init_km": a_m / 1e3,
                    "e": ecc,
                    "inclination_deg": inc,
                    "with_1pn": with_1pn,
                    "a_E_km": jr.a_E_m / 1e3,
                    "a_BK_km": jr.a_BK_m / 1e3,
                    "a_osc_mean_km": jr.a_osc_mean_m / 1e3,
                    "daily_ode_us": jr.daily_ode_us,
                    "j2_ode_vs_aE_ns_day": jr.j2_ode_vs_aE_ns_day,
                    "j2_ana_4x_ns_day": jr.j2_ana_4x_ns_day,
                    "j2_ode_vs_aBK_ns_day": jr.j2_ode_vs_aBK_ns_day,
                    "j2_ode_vs_aosc_ns_day": jr.j2_ode_vs_aosc_ns_day,
                    "j2_ana_7x_ns_day": jr.j2_ana_7x_ns_day,
                    "j2_static_1x_ns_day": jr.j2_static_1x_ns_day,
                }
            )
    pd.DataFrame(j2_ode_rows).to_csv(DATA_DIR / "stage_c_j2_definitions_ode.csv", index=False)

    # Weak-field expansion bounds across h_p >= 300 km domain
    a_e075 = MIN_PERIGEE_RADIUS_M / (1.0 - 0.75)
    max_v2_c2_grid = GM_EARTH * (2.0 / MIN_PERIGEE_RADIUS_M - 1.0 / a_e075) / (C_LIGHT**2)
    max_v2_c2_general = 2.0 * GM_EARTH / (MIN_PERIGEE_RADIUS_M * C_LIGHT**2)
    max_rs_r = 2.0 * GM_EARTH / (MIN_PERIGEE_RADIUS_M * C_LIGHT**2)
    eps_max_general = max_rs_r + max_v2_c2_general
    c4_remainder_ps_day = ((eps_max_general**2) / 8.0) * SECONDS_PER_DAY * 1e12

    return {
        "gps_a_km": a_gps / 1e3,
        "gps_net_frac_ashby_phi0": net_ash,
        "gps_net_frac_iau_lg": net_wgs,
        "gps_grav_daily_us": g_us,
        "gps_vel_daily_us": v_us,
        "gps_net_daily_us": net_us,
        "zero_offset_a_km_iau_lg": a_zero_m / 1e3,
        "zero_offset_alt_km_iau_lg": (a_zero_m - R_EARTH_EQ) / 1e3,
        "zero_offset_a_km_wgs84": zero_offset_circular_radius_m(phi0_over_c2=PHI0_OVER_C2_WGS84_EXACT) / 1e3,
        "zero_offset_a_km_ashby_phi0": a_zero_ashby_m / 1e3,
        "gps_e001_amp_ns": gps_e001_amp_ns,
        "gps_e001_pp_ns": 2.0 * gps_e001_amp_ns,
        "ode_max_monopole_vs_ana_ps_day": float(ode_df["monopole_vs_ana_ps_day"].abs().max()),
        "ode_max_monopole_waveform_ps": float(ode_df["monopole_waveform_diff_ps"].max()),
        "ode_max_1pn_shift_ps_day": float(ode_df["1pn_minus_monopole_ps_day"].abs().max()),
        "max_v2_c2_grid": max_v2_c2_grid,
        "max_v2_c2_general": max_v2_c2_general,
        "max_rs_r_general": max_rs_r,
        "c4_binomial_remainder_ps_day": c4_remainder_ps_day,
    }


def run_stage_d_investigation() -> dict:
    """Run main parameter study across named orbits, circular sweep, 2D (a, e) grid, and waveforms."""
    # 1. Named orbit catalog + numerical verification
    cat_rows = []
    for orb in ORBIT_CATALOG:
        num = check_orbit_numerically(orb.a_m, orb.e, n_steps=4096)
        g_us, v_us, net_us = analytical_daily_offset_us(orb.a_m)
        amp_ns = analytical_eccentricity_amplitude_ns(orb.a_m, orb.e)
        pp_tot_ns = analytical_peak_to_peak_ns(orb.a_m, orb.e)
        pp_grav_ns = analytical_gravitational_pp_ns(orb.a_m, orb.e)
        cat_rows.append(
            {
                "name": orb.name,
                "regime": orb.regime,
                "a_km": orb.a_m / 1e3,
                "e": orb.e,
                "perigee_alt_km": perigee_altitude_m(orb.a_m, orb.e) / 1e3,
                "apogee_alt_km": (apogee_radius_m(orb.a_m, orb.e) - R_EARTH_EQ) / 1e3,
                "period_h": orbital_period_s(orb.a_m) / 3600.0,
                "inclination_deg": orb.inclination_deg,
                "grav_daily_us": g_us,
                "vel_daily_us": v_us,
                "net_daily_us": net_us,
                "num_wf_daily_us": num.daily_simpson_wf_us,
                "num_quad_daily_us": num.daily_quad_wf_us,
                "num_sch_daily_us": num.daily_simpson_sch_us,
                "daily_err_wf_ps_day": num.daily_err_wf_ps_per_day,
                "daily_err_sch_ps_day": num.daily_err_sch_ps_per_day,
                "amp_ns": amp_ns,
                "pp_total_ns": pp_tot_ns,
                "pp_grav_only_ns": pp_grav_ns,
                "pp_num_wf_ns": num.pp_num_wf_ns,
                "pp_num_sch_ns": num.pp_num_sch_ns,
                "waveform_err_wf_ps": num.max_waveform_err_wf_ps,
                "waveform_err_sch_ps": num.max_waveform_err_sch_ps,
                "reference": orb.reference,
            }
        )
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(DATA_DIR / "stage_d_catalog.csv", index=False)

    # 2. Circular orbit sweep from h = 300 km to a = 45,000 km
    a_circ_grid = np.linspace(MIN_PERIGEE_RADIUS_M, 45000.0e3, 220)
    circ_rows = []
    for a_m in a_circ_grid:
        g_us, v_us, net_us = analytical_daily_offset_us(float(a_m))
        num = check_orbit_numerically(float(a_m), 0.0, n_steps=512)
        circ_rows.append(
            {
                "a_km": float(a_m) / 1e3,
                "alt_km": (float(a_m) - R_EARTH_EQ) / 1e3,
                "period_h": orbital_period_s(float(a_m)) / 3600.0,
                "grav_daily_us": g_us,
                "vel_daily_us": v_us,
                "net_daily_us": net_us,
                "num_wf_daily_us": num.daily_simpson_wf_us,
                "num_sch_daily_us": num.daily_simpson_sch_us,
                "daily_err_wf_ps_day": num.daily_err_wf_ps_per_day,
            }
        )
    pd.DataFrame(circ_rows).to_csv(DATA_DIR / "stage_d_circular_sweep.csv", index=False)

    # 3. 2D (a, e) parameter grid with perigee >= 300 km mask
    a_vals = np.linspace(MIN_PERIGEE_RADIUS_M, 45000.0e3, 120)
    e_vals = np.linspace(0.0, 0.75, 76)
    grid_rows = []
    for a_m in a_vals:
        e_max = max_allowed_eccentricity(float(a_m))
        _, _, net_us = analytical_daily_offset_us(float(a_m))
        for ecc in e_vals:
            hp_km = perigee_altitude_m(float(a_m), float(ecc)) / 1e3
            ha_km = (apogee_radius_m(float(a_m), float(ecc)) - R_EARTH_EQ) / 1e3
            valid = hp_km >= (MIN_PERIGEE_ALT_M / 1e3 - 1e-6)
            amp_ns = analytical_eccentricity_amplitude_ns(float(a_m), float(ecc)) if valid else np.nan
            pp_ns = 2.0 * amp_ns if valid else np.nan
            grid_rows.append(
                {
                    "a_km": float(a_m) / 1e3,
                    "e": float(ecc),
                    "e_max_allowed": e_max,
                    "perigee_alt_km": hp_km,
                    "apogee_alt_km": ha_km,
                    "valid_perigee": bool(valid),
                    "net_daily_us": net_us if valid else np.nan,
                    "amp_ns": amp_ns,
                    "pp_total_ns": pp_ns,
                }
            )
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(DATA_DIR / "stage_d_ae_grid.csv", index=False)

    # Representative 2D numerical check across valid (a, e) grid
    check_a_kms = [7500.0, 10000.0, 15000.0, 26561.75, 35000.0, 42164.0]
    check_es = [0.0, 0.05, 0.15, 0.30, 0.50, 0.72]
    grid_check_rows = []
    for a_km in check_a_kms:
        a_m = a_km * 1e3
        e_max = max_allowed_eccentricity(a_m)
        for ecc in check_es:
            if ecc <= e_max - 1e-9:
                num = check_orbit_numerically(a_m, ecc, n_steps=4096)
                grid_check_rows.append(
                    {
                        "a_km": a_km,
                        "e": ecc,
                        "perigee_alt_km": perigee_altitude_m(a_m, ecc) / 1e3,
                        "daily_err_wf_ps_day": num.daily_err_wf_ps_per_day,
                        "daily_err_sch_ps_day": num.daily_err_sch_ps_per_day,
                        "waveform_err_wf_ps": num.max_waveform_err_wf_ps,
                        "waveform_err_sch_ps": num.max_waveform_err_sch_ps,
                    }
                )
    grid_check_df = pd.DataFrame(grid_check_rows)
    grid_check_df.to_csv(DATA_DIR / "stage_d_grid_num_checks.csv", index=False)

    # 4. Within-orbit waveforms and time-asymmetry metrics for 4 eccentric orbits
    wave_orbits = [
        ("GPS_e001", 26561.75e3, 0.01),
        ("QZSS_e010", 42164.0e3, 0.10),
        ("Galileo_e0162", GALILEO_ECC_A_M, 0.162),
        ("Molniya_e072", 26600.0e3, 0.72),
    ]
    wave_rows = []
    asym_rows = []
    for label, a_m, ecc in wave_orbits:
        T = orbital_period_s(a_m)
        t_grid = np.linspace(0.0, T, 501)
        E, r, v, r_dot, r_f_dot = instantaneous_kepler_state(t_grid, a_m, ecc)
        _, _, net_frac = analytical_fractional_components(a_m)
        rate_wf = weak_field_rate_minus_one(r, v)
        rate_sch = schwarzschild_rate_minus_one(r, r_dot, r_f_dot)
        osc_ana_ns = analytical_within_orbit_offset_ns(E, a_m, ecc)

        # Numerical cumulative Simpson check on same 501 grid (or finer 4097 subsampled)
        num = check_orbit_numerically(a_m, ecc, n_steps=4096)

        # Analytical time asymmetry metrics:
        # Clock ticks slower than mean when cos(E) > 0 (i.e. E in (-pi/2, pi/2)),
        # and faster than mean when cos(E) < 0 (E in (pi/2, 3pi/2)).
        # Fraction of orbital period spent running slower than mean:
        # t(E=pi/2)/T - t(E=-pi/2)/T = 2*(pi/2 - e)/ (2*pi) = 0.5 - e/pi!
        frac_time_slower_than_mean = 0.5 - ecc / math.pi
        frac_time_faster_than_mean = 0.5 + ecc / math.pi
        # Instantaneous rate deviation at perigee vs apogee
        rate_dev_perigee_1e10 = (float(rate_wf[0]) - net_frac) * 1e10
        idx_apogee = len(t_grid) // 2
        rate_dev_apogee_1e10 = (float(rate_wf[idx_apogee]) - net_frac) * 1e10

        asym_rows.append(
            {
                "orbit": label,
                "a_km": a_m / 1e3,
                "e": ecc,
                "period_h": T / 3600.0,
                "frac_time_slower_than_mean": frac_time_slower_than_mean,
                "frac_time_faster_than_mean": frac_time_faster_than_mean,
                "rate_dev_perigee_1e10": rate_dev_perigee_1e10,
                "rate_dev_apogee_1e10": rate_dev_apogee_1e10,
                "perigee_to_apogee_slope_ratio": abs(rate_dev_perigee_1e10 / rate_dev_apogee_1e10),
                "pp_total_ns": num.pp_ana_ns,
                "max_waveform_err_wf_ps": num.max_waveform_err_wf_ps,
            }
        )

        for k in range(len(t_grid)):
            wave_rows.append(
                {
                    "orbit": label,
                    "t_over_T": float(t_grid[k] / T),
                    "t_h": float(t_grid[k] / 3600.0),
                    "E_rad": float(E[k]),
                    "r_km": float(r[k] / 1e3),
                    "v_km_s": float(v[k] / 1e3),
                    "osc_ana_ns": float(osc_ana_ns[k]),
                    "rate_dev_wf_1e10": float((rate_wf[k] - net_frac) * 1e10),
                    "rate_dev_sch_1e10": float((rate_sch[k] - net_frac) * 1e10),
                }
            )
    pd.DataFrame(wave_rows).to_csv(DATA_DIR / "stage_d_waveforms.csv", index=False)
    pd.DataFrame(asym_rows).to_csv(DATA_DIR / "stage_d_waveform_asymmetry.csv", index=False)

    return {
        "max_grid_wf_daily_err_ps_day": float(grid_check_df["daily_err_wf_ps_day"].max()),
        "max_grid_sch_daily_err_ps_day": float(grid_check_df["daily_err_sch_ps_day"].max()),
        "max_grid_wf_waveform_err_ps": float(grid_check_df["waveform_err_wf_ps"].max()),
        "max_grid_sch_waveform_err_ps": float(grid_check_df["waveform_err_sch_ps"].max()),
        "molniya_pp_ns": float(cat_df.loc[cat_df["name"] == "Molniya (HEO)", "pp_total_ns"].iloc[0]),
        "galileo_ecc_pp_total_ns": float(
            cat_df.loc[cat_df["name"] == "Galileo (eccentric 5/6)", "pp_total_ns"].iloc[0]
        ),
        "galileo_ecc_pp_grav_ns": float(
            cat_df.loc[cat_df["name"] == "Galileo (eccentric 5/6)", "pp_grav_only_ns"].iloc[0]
        ),
        "galileo_ecc_daily_us": float(
            cat_df.loc[cat_df["name"] == "Galileo (eccentric 5/6)", "net_daily_us"].iloc[0]
        ),
    }


def run_stage_e_uncertainty() -> dict:
    """Quantify J2 oblateness, geoid convention, and decomposed parameter uncertainty budget."""
    rows = []
    # Compare operational precision (sigma_a = 5 m, sigma_e = 1e-6) vs preliminary (100 m, 1e-4)
    for orb in ORBIT_CATALOG:
        sec_j2_ns_day, pp_j2_ps = j2_clock_perturbation(
            orb.a_m, orb.e, inclination_deg=orb.inclination_deg, definition="brouwer_kozai"
        )
        sec_j2_ana_7x_ns_day = j2_secular_analytical_ns_per_day(
            orb.a_m, orb.e, inclination_deg=orb.inclination_deg, definition="brouwer_kozai"
        )
        sec_j2_ana_4x_ns_day = j2_secular_analytical_ns_per_day(
            orb.a_m, orb.e, inclination_deg=orb.inclination_deg, definition="total_energy"
        )
        sec_j2_ana_1x_ns_day = j2_secular_analytical_ns_per_day(
            orb.a_m, orb.e, inclination_deg=orb.inclination_deg, definition="static_potential"
        )
        da_j2_m = j2_short_period_semi_major_axis_amp_m(orb.a_m, orb.inclination_deg)
        d_day_da_ns_per_m = SECONDS_PER_DAY * (1.5 * GM_EARTH / (orb.a_m**2 * C_LIGHT**2)) * 1e9
        da_j2_rate_ns_day = da_j2_m * d_day_da_ns_per_m
        aE_minus_aBK_m = (
            J2_EARTH
            * (R_EARTH_EQ**2)
            * (3.0 * (math.sin(math.radians(orb.inclination_deg)) ** 2) - 2.0)
            / (2.0 * orb.a_m * ((1.0 - orb.e**2) ** 1.5))
        )

        b_op = propagate_uncertainty_budget(orb.a_m, orb.e, sigma_a_m=5.0, sigma_e=1e-6)
        b_pre = propagate_uncertainty_budget(orb.a_m, orb.e, sigma_a_m=100.0, sigma_e=1e-4)

        _, _, daily_iau = analytical_daily_offset_us(orb.a_m, phi0_over_c2=PHI0_OVER_C2_IAU_TT)
        _, _, daily_wgs = analytical_daily_offset_us(orb.a_m, phi0_over_c2=PHI0_OVER_C2_WGS84_EXACT)
        diff_phi0_ns_day = abs(daily_iau - daily_wgs) * 1e3

        num = check_orbit_numerically(orb.a_m, orb.e, n_steps=4096)

        rows.append(
            {
                "name": orb.name,
                "a_km": orb.a_m / 1e3,
                "e": orb.e,
                "inclination_deg": orb.inclination_deg,
                "j2_secular_ns_day": sec_j2_ns_day,
                "j2_secular_analytical_ns_day": sec_j2_ana_7x_ns_day,
                "j2_secular_energy_4x_ns_day": sec_j2_ana_4x_ns_day,
                "j2_secular_static_1x_ns_day": sec_j2_ana_1x_ns_day,
                "j2_periodic_pp_ps": pp_j2_ps,
                "j2_short_period_da_m": da_j2_m,
                "j2_short_period_rate_ns_day": da_j2_rate_ns_day,
                "aE_minus_aBK_m": aE_minus_aBK_m,
                "sigma_day_op_a_ns": b_op.sigma_day_a_ns,
                "sigma_day_op_gm_ns": b_op.sigma_day_gm_ns,
                "sigma_daily_op_ns_day": b_op.sigma_day_total_ns,
                "sigma_pp_op_ps": b_op.sigma_pp_total_ns * 1e3,
                "sigma_day_pre_a_ns": b_pre.sigma_day_a_ns,
                "sigma_day_pre_gm_ns": b_pre.sigma_day_gm_ns,
                "sigma_daily_pre_ns_day": b_pre.sigma_day_total_ns,
                "sigma_pp_pre_ns": b_pre.sigma_pp_total_ns,
                "phi0_wgs_vs_iau_ns_day": diff_phi0_ns_day,
                "sch_vs_wf_daily_ps_day": num.daily_err_sch_ps_per_day,
                "sch_vs_wf_waveform_ps": num.max_waveform_err_sch_ps,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "stage_e_uncertainty_j2.csv", index=False)

    # Zero-offset circular radius shift from J2 across inclinations
    magic_inc = find_j2_magic_inclination_deg()
    a_zero_mono_km = zero_offset_circular_radius_m() / 1e3
    shift_rows = []
    for inc in [0.0, 49.85, 51.6, magic_inc, 55.0, 90.0]:
        a_j2_km = zero_offset_radius_with_j2_m(inc) / 1e3
        shift_rows.append(
            {
                "inclination_deg": inc,
                "a_zero_mono_km": a_zero_mono_km,
                "a_zero_with_j2_km": a_j2_km,
                "j2_radius_shift_km": a_j2_km - a_zero_mono_km,
            }
        )
    pd.DataFrame(shift_rows).to_csv(DATA_DIR / "stage_e_j2_zero_offset_shifts.csv", index=False)

    return {
        "max_j2_secular_ns_day": float(df["j2_secular_ns_day"].abs().max()),
        "max_j2_periodic_pp_ps": float(df["j2_periodic_pp_ps"].max()),
        "galileo_ecc_j2_secular_ns_day": float(
            df.loc[df["name"] == "Galileo (eccentric 5/6)", "j2_secular_ns_day"].iloc[0]
        ),
        "galileo_ecc_j2_pp_ps": float(
            df.loc[df["name"] == "Galileo (eccentric 5/6)", "j2_periodic_pp_ps"].iloc[0]
        ),
        "j2_magic_inclination_deg": magic_inc,
        "j2_zero_offset_shift_eq_km": float(shift_rows[0]["j2_radius_shift_km"]),
        "gps_sigma_daily_op_ns_day": float(
            df.loc[df["name"] == "GPS (e = 0.01)", "sigma_daily_op_ns_day"].iloc[0]
        ),
        "iss_sigma_daily_op_ns_day": float(
            df.loc[df["name"] == "LEO (ISS-like)", "sigma_daily_op_ns_day"].iloc[0]
        ),
        "phi0_wgs_vs_iau_ns_day": float(df["phi0_wgs_vs_iau_ns_day"].iloc[0]),
        "max_sch_vs_wf_daily_ps_day": float(df["sch_vs_wf_daily_ps_day"].max()),
        "max_sch_vs_wf_waveform_ps": float(df["sch_vs_wf_waveform_ps"].max()),
    }


def save_provenance(summary: dict) -> None:
    """Save exact software/platform provenance and summary metrics."""
    pkgs = ["numpy", "scipy", "matplotlib", "pandas", "pytest", "pymupdf", "mistune"]
    pkg_versions = {}
    for p in pkgs:
        try:
            pkg_versions[p] = pkg_version(p)
        except Exception:
            pkg_versions[p] = "unknown"

    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": pkg_versions,
        "constants": {
            "GM_EARTH_m3_s2": GM_EARTH,
            "R_EARTH_EQ_m": R_EARTH_EQ,
            "C_LIGHT_m_s": C_LIGHT,
            "PHI0_OVER_C2_IAU_TT": PHI0_OVER_C2,
            "PHI0_OVER_C2_WGS84_EXACT": PHI0_OVER_C2_WGS84_EXACT,
            "MIN_PERIGEE_ALT_m": MIN_PERIGEE_ALT_M,
        },
    }
    (RESULTS_DIR / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (RESULTS_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    c_metrics = run_stage_c_validation()
    d_metrics = run_stage_d_investigation()
    e_metrics = run_stage_e_uncertainty()
    summary = {"stage_c": c_metrics, "stage_d": d_metrics, "stage_e": e_metrics}
    save_provenance(summary)
    print("Pipeline completed successfully. Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
