"""Generate all 5 publication-grade figures for Results/figures/ from Data/ CSVs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
FIG_DIR = ROOT / "Results" / "figures"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from constants import C_LIGHT, GM_EARTH, MIN_PERIGEE_RADIUS_M, R_EARTH_EQ
from relativity_clock import (
    analytical_daily_offset_us,
    analytical_peak_to_peak_ns,
    max_allowed_eccentricity,
    zero_offset_circular_radius_m,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1() -> None:
    circ = pd.read_csv(DATA_DIR / "stage_d_circular_sweep.csv")
    cat = pd.read_csv(DATA_DIR / "stage_d_catalog.csv")
    conv = pd.read_csv(DATA_DIR / "stage_c_convergence.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Panel (a): Circular daily offset decomposition + Ashby benchmarks
    a_km = circ["a_km"].to_numpy()
    ax1.plot(a_km / 1e3, circ["grav_daily_us"], "--", color="#1b9e77", lw=1.6, label="Gravitational blueshift (> 0)")
    ax1.plot(a_km / 1e3, circ["vel_daily_us"], "-.", color="#d95f02", lw=1.6, label="Velocity time dilation (< 0)")
    ax1.plot(a_km / 1e3, circ["net_daily_us"], "-", color="#1f4e78", lw=2.3, label="Net daily offset (analytical)")
    ax1.plot(
        a_km[::10] / 1e3,
        circ["num_wf_daily_us"].iloc[::10],
        "o",
        color="#1f4e78",
        ms=3.5,
        alpha=0.7,
        label="Numerical check (Simpson)",
    )
    ax1.axhline(0.0, color="black", lw=0.8, alpha=0.6)

    a_zero_km = zero_offset_circular_radius_m() / 1e3
    ax1.axvline(a_zero_km / 1e3, color="#666666", ls=":", lw=1.1)
    ax1.scatter([a_zero_km / 1e3], [0.0], color="#e7298a", zorder=5, s=42)
    ax1.annotate(
        f"Zero-offset\n$a_0 = {a_zero_km:.1f}$ km\n(Ashby p. 16: ~9545 km)",
        xy=(a_zero_km / 1e3, 0.0),
        xytext=(12.3, -14.5),
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
    )

    markers = [
        ("LEO (ISS-like)", (9.2, -29.5), "ISS"),
        ("GPS (circular)", (23.0, 24.5), "GPS\n(+38.58 μs/d)"),
        ("Galileo (nominal)", (30.5, 29.0), "Galileo"),
        ("Geostationary (GEO)", (35.5, 51.5), "GEO"),
    ]
    for name, xy_txt, short_lbl in markers:
        row = cat.loc[cat["name"] == name].iloc[0]
        ax1.scatter([row["a_km"] / 1e3], [row["net_daily_us"]], color="#d62728", s=34, zorder=6)
        ax1.annotate(
            short_lbl,
            xy=(row["a_km"] / 1e3, row["net_daily_us"]),
            xytext=xy_txt,
            fontsize=7.6,
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.7),
        )

    ax1.set_xlabel("Semi-major axis $a$ ($10^3$ km)")
    ax1.set_ylabel("Average daily clock offset ($\\mu$s/day)")
    ax1.set_title("(a) Circular Orbit Drift & Ashby (2003) Validation")
    ax1.set_xlim(6.0, 45.5)
    ax1.set_ylim(-36.0, 62.0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Numerical convergence check
    for orb, lbl, col, mk in [
        ("Galileo_ecc", "Galileo ($e = 0.162$)", "#2b8cbe", "s"),
        ("Molniya_HEO", "Molniya ($e = 0.72$)", "#d95f02", "o"),
    ]:
        sub = conv.loc[conv["orbit"] == orb]
        n_vals = sub["n_steps"].to_numpy()
        errs = np.maximum(sub["max_waveform_err_wf_ps"].to_numpy(), 1e-8)
        ax2.loglog(n_vals, errs, f"-{mk}", color=col, lw=1.8, ms=5, label=lbl)

    # Reference N^-4 slope line
    n_ref = np.array([128.0, 2048.0])
    ax2.loglog(n_ref, 3e2 * (n_ref / 128.0) ** (-4), "k--", lw=1.1, alpha=0.7, label="Reference $\\propto N^{-4}$ (Simpson)")
    ax2.set_xlabel("Integration steps per orbit $N$")
    ax2.set_ylabel("Max waveform discrepancy vs. analytical (ps)")
    ax2.set_title("(b) Numerical Quadrature Convergence Check")
    ax2.set_ylim(1e-7, 2e4)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig1_validation_benchmarks.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    grid = pd.read_csv(DATA_DIR / "stage_d_ae_grid.csv")
    cat = pd.read_csv(DATA_DIR / "stage_d_catalog.csv")

    a_unique = np.sort(grid["a_km"].unique())
    e_unique = np.sort(grid["e"].unique())
    Z = grid.pivot(index="e", columns="a_km", values="pp_total_ns").to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Panel (a): 2D heatmap of peak-to-peak within-orbit variation with forbidden zone
    Z_masked = np.ma.masked_invalid(Z)
    # Plot log10(pp + 1) or masked log scale for positive e
    Z_plot = np.ma.masked_where((~np.isfinite(Z)) | (Z <= 0), np.log10(np.maximum(Z, 1e-3)))
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#e5e5e5")

    mesh = ax1.pcolormesh(
        a_unique / 1e3,
        e_unique,
        Z_plot,
        shading="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=3.75,
    )
    cbar = fig.colorbar(mesh, ax=ax1, pad=0.02)
    cbar.set_label("$\\log_{10}(\\Delta\\tau_{\\mathrm{pp}} / \\mathrm{ns})$")

    # Contour lines in physical ns
    A_mesh, E_mesh = np.meshgrid(a_unique, e_unique)
    coeff_ns_per_sqrt_m = (4.0 * np.sqrt(GM_EARTH) / (C_LIGHT**2)) * 1e9
    pp_exact = np.where(
        A_mesh * (1.0 - E_mesh) >= MIN_PERIGEE_RADIUS_M / 1e3,
        coeff_ns_per_sqrt_m * E_mesh * np.sqrt(A_mesh * 1e3),
        np.nan,
    )
    cs = ax1.contour(
        a_unique / 1e3,
        e_unique,
        pp_exact,
        levels=[50, 200, 500, 1000, 2000, 3500],
        colors="white",
        linewidths=0.9,
        alpha=0.85,
    )
    ax1.clabel(
        cs,
        fmt="%d ns",
        fontsize=7.2,
        inline=True,
        manual=[(15.5, 0.015), (17.5, 0.055), (14.0, 0.14), (34.5, 0.195), (34.0, 0.39), (38.0, 0.64)],
    )

    # Minimum perigee boundary curve e_max(a)
    e_bound = np.array([max(0.0, max_allowed_eccentricity(a * 1e3)) for a in a_unique])
    ax1.plot(a_unique / 1e3, e_bound, color="#d62728", lw=2.0, label="$h_p = 300$ km boundary")
    ax1.fill_between(a_unique / 1e3, e_bound, 0.75, color="#cccccc", alpha=0.55, hatch="//")
    ax1.text(7.6, 0.62, "Forbidden\n($h_p < 300$ km)", fontsize=7.8, color="#333333", fontweight="bold")

    # Overlay named eccentric orbits
    plot_orbs = [
        ("GPS (e = 0.01)", (19.5, 0.095), "GPS\n($e=0.01$)"),
        ("QZSS (elliptical GEO)", (35.5, 0.16), "QZSS"),
        ("Galileo (eccentric 5/6)", (29.5, 0.21), "Galileo\n($e=0.162$)"),
        ("Molniya (HEO)", (29.5, 0.68), "Molniya\n($e=0.72$)"),
    ]
    for name, xy_txt, lbl in plot_orbs:
        r = cat.loc[cat["name"] == name].iloc[0]
        ax1.scatter([r["a_km"] / 1e3], [r["e"]], color="#ff3333", edgecolor="white", s=45, zorder=7)
        ax1.annotate(
            lbl,
            xy=(r["a_km"] / 1e3, r["e"]),
            xytext=xy_txt,
            fontsize=7.5,
            color="white" if r["e"] < 0.5 else "black",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="white" if r["e"] < 0.5 else "black", lw=0.8),
        )

    ax1.set_xlabel("Semi-major axis $a$ ($10^3$ km)")
    ax1.set_ylabel("Orbital eccentricity $e$")
    ax1.set_title("(a) Within-Orbit Variation $\\Delta\\tau_{\\mathrm{pp}}(a, e)$ & Perigee Limit")
    ax1.set_xlim(6.68, 45.0)
    ax1.set_ylim(0.0, 0.75)

    # Panel (b): Slices of Delta tau_pp vs e at fixed a, plus daily offset invariance note
    fixed_a = [
        (7500.0e3, "LEO ($a = 7,500$ km, $\\Delta\\tau_{\\mathrm{day}} = -14.7\\,\\mu$s/d)", "#7570b3"),
        (15000.0e3, "Low MEO ($a = 15,000$ km, $+23.0\\,\\mu$s/d)", "#1b9e77"),
        (26561.75e3, "GPS MEO ($a = 26,562$ km, $+38.6\\,\\mu$s/d)", "#1f78b4"),
        (42164.0e3, "GEO ($a = 42,164$ km, $+46.6\\,\\mu$s/d)", "#d95f02"),
    ]
    for a_m, lbl, col in fixed_a:
        e_max = max_allowed_eccentricity(a_m)
        e_arr = np.linspace(0.0, min(0.75, e_max), 120)
        pp_arr = np.array([analytical_peak_to_peak_ns(a_m, float(ei)) for ei in e_arr])
        ax2.plot(e_arr, pp_arr / 1e3, color=col, lw=2.0, label=lbl)
        # Mark termination at e_max if < 0.75
        if e_max < 0.75:
            pp_end = analytical_peak_to_peak_ns(a_m, e_max) / 1e3
            ax2.scatter([e_max], [pp_end], color=col, s=36, zorder=5)

    ax2.scatter([0.72], [3.2996], color="#d62728", s=45, zorder=6)
    ax2.annotate("Molniya\n(3.30 μs)", xy=(0.72, 3.30), xytext=(0.55, 3.65), fontsize=7.6,
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8))

    ax2.set_xlabel("Orbital eccentricity $e$")
    ax2.set_ylabel("Peak-to-peak within-orbit variation $\\Delta\\tau_{\\mathrm{pp}}$ ($\\mu$s)")
    ax2.set_title("(b) Linear Scaling $\\Delta\\tau_{\\mathrm{pp}} \\propto e\\sqrt{a}$ (Truncated at $h_p = 300$ km)")
    ax2.set_xlim(0.0, 0.76)
    ax2.set_ylim(0.0, 4.55)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig2_ae_design_space.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    wave = pd.read_csv(DATA_DIR / "stage_d_waveforms.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    styles = [
        ("GPS_e001", "GPS ($e = 0.01$)", "#1f78b4", "--"),
        ("QZSS_e010", "QZSS ($e = 0.10$)", "#1b9e77", "-."),
        ("Galileo_e0162", "Galileo 5/6 ($e = 0.162$)", "#7570b3", "-"),
        ("Molniya_e072", "Molniya ($e = 0.72$)", "#d95f02", "-"),
    ]

    # Panel (a): Normalized waveform showing Keplerian time skew
    for orb, lbl, col, ls in styles:
        sub = wave.loc[wave["orbit"] == orb]
        t_norm = sub["t_over_T"].to_numpy()
        y_vals = sub["osc_ana_ns"].to_numpy()
        amp = np.max(np.abs(y_vals))
        ax1.plot(t_norm, y_vals / amp, ls=ls, color=col, lw=1.9, label=lbl)

    ax1.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax1.axvline(0.5, color="#666666", ls=":", lw=0.9)
    ax1.text(0.35, 0.85, "Apogee\n($t/T = 0.5$)", fontsize=7.8, color="#444444")
    ax1.text(0.015, -0.92, "Perigee\n($t/T = 0$)", fontsize=7.8, color="#444444")
    ax1.set_xlabel("Fraction of orbital period $t / T$")
    ax1.set_ylabel("Normalized periodic offset $\\Delta\\tau_{\\mathrm{osc}}(t) / A_{\\mathrm{osc}}$")
    ax1.set_title("(a) Eccentricity Skews Clock Timing in Time $t$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-1.12, 1.12)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (b): Physical scale in nanoseconds
    for orb, lbl, col, ls in styles:
        sub = wave.loc[wave["orbit"] == orb]
        ax2.plot(sub["t_over_T"], sub["osc_ana_ns"], ls=ls, color=col, lw=1.9, label=lbl)

    ax2.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax2.set_xlabel("Fraction of orbital period $t / T$")
    ax2.set_ylabel("Within-orbit clock residual $\\Delta\\tau_{\\mathrm{osc}}(t)$ (ns)")
    ax2.set_title("(b) Absolute Within-Orbit Clock Swings Across Regimes")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-1850, 1850)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig3_within_orbit_waveforms.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    wave = pd.read_csv(DATA_DIR / "stage_d_waveforms.csv")
    asym = pd.read_csv(DATA_DIR / "stage_d_waveform_asymmetry.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Panel (a): Instantaneous clock rate deviation + 50/50 grav vs velocity split for Molniya & Galileo
    for orb, lbl, col in [
        ("Galileo_e0162", "Galileo ($e = 0.162$): total", "#7570b3"),
        ("Molniya_e072", "Molniya ($e = 0.72$): total", "#d95f02"),
    ]:
        sub = wave.loc[wave["orbit"] == orb]
        t_norm = sub["t_over_T"].to_numpy()
        total_dev = sub["rate_dev_wf_1e10"].to_numpy()
        ax1.plot(t_norm, total_dev, "-", color=col, lw=2.0, label=lbl)
        if orb == "Molniya_e072":
            ax1.plot(
                t_norm,
                0.5 * total_dev,
                "--",
                color="#1b9e77",
                lw=1.4,
                label="Molniya grav-only = vel-only (50% each)",
            )

    ax1.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax1.annotate(
        "Molniya perigee:\n$-8.57 \\times 10^{-10}$\n(6.14$\\times$ apogee magnitude)",
        xy=(0.0, -8.57),
        xytext=(0.14, -5.2),
        fontsize=7.6,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
    )
    ax1.set_xlabel("Fraction of orbital period $t / T$")
    ax1.set_ylabel("Instantaneous rate minus mean ($10^{-10}$)")
    ax1.set_title("(a) Instantaneous Rate Deviation & 50/50 Vis-Viva Split")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-9.3, 2.3)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (b): Time spent slower vs faster than mean rate (0.5 -/+ e/pi)
    e_arr = np.linspace(0.0, 0.75, 100)
    ax2.plot(e_arr, 100.0 * (0.5 + e_arr / np.pi), "-", color="#1b9e77", lw=2.1, label="Faster than mean ($50\\% + 100e/\\pi$)")
    ax2.plot(e_arr, 100.0 * (0.5 - e_arr / np.pi), "--", color="#d95f02", lw=2.1, label="Slower than mean ($50\\% - 100e/\\pi$)")
    ax2.scatter(asym["e"], 100.0 * asym["frac_time_faster_than_mean"], color="#1b9e77", s=38, zorder=5)
    ax2.scatter(asym["e"], 100.0 * asym["frac_time_slower_than_mean"], color="#d95f02", s=38, zorder=5)

    for _, row in asym.iterrows():
        if row["e"] >= 0.15:
            short = "Galileo" if "Galileo" in row["orbit"] else "Molniya"
            offset_x = 0.04 if "Galileo" in row["orbit"] else -0.13
            offset_y = 6.5 if "Galileo" in row["orbit"] else 5.0
            ax2.annotate(
                f"{short}\n({100*row['frac_time_faster_than_mean']:.1f}%)",
                xy=(row["e"], 100.0 * row["frac_time_faster_than_mean"]),
                xytext=(row["e"] + offset_x, 100.0 * row["frac_time_faster_than_mean"] + offset_y),
                fontsize=7.4,
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.7),
            )

    ax2.set_xlabel("Orbital eccentricity $e$")
    ax2.set_ylabel("Share of orbital period (%)")
    ax2.set_title("(b) Duty Cycle of Faster vs. Slower Clock Intervals")
    ax2.set_xlim(0.0, 0.76)
    ax2.set_ylim(20.0, 84.0)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig4_galileo_molniya_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5() -> None:
    df = pd.read_csv(DATA_DIR / "stage_e_uncertainty_j2.csv")
    # Keep 8 distinct physical orbits for clean bar chart
    keep = [
        "LEO (ISS-like)",
        "Zero-offset benchmark",
        "GLONASS (nominal)",
        "GPS (e = 0.01)",
        "Galileo (eccentric 5/6)",
        "Galileo (nominal)",
        "QZSS (elliptical GEO)",
        "Molniya (HEO)",
    ]
    sub = df.loc[df["name"].isin(keep)].copy()
    short_names = [
        "ISS\n(LEO)",
        "Zero-pt\n(9545 km)",
        "GLONASS",
        "GPS\n(e=0.01)",
        "Galileo\n(e=0.162)",
        "Galileo\n(nom)",
        "QZSS\n(e=0.10)",
        "Molniya\n(e=0.72)",
    ]
    x = np.arange(len(sub))
    w = 0.24

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    # Panel (a): Daily offset perturbations & decomposed uncertainties (ns/day)
    j2_sec = np.maximum(sub["j2_secular_ns_day"].abs().to_numpy(), 1e-4)
    sig_a = sub["sigma_day_op_a_ns"].to_numpy()
    sig_gm = sub["sigma_day_op_gm_ns"].to_numpy()
    sch_diff = np.maximum(sub["sch_vs_wf_daily_ps_day"].to_numpy() / 1e3, 1e-6)  # ps/d -> ns/d

    ax1.bar(x - w, j2_sec, width=w, color="#d95f02", label="Earth $J_2$ secular ($a_{\\mathrm{BK}}$, Ashby Eq. 85)")
    ax1.bar(x, sig_a, width=w, color="#1f78b4", label="Orbit unc. $\\sigma_a = 5$ m (dominant)")
    ax1.bar(x, sig_gm, width=w, bottom=sig_a, color="#a6cee3", label="$GM_E$ unc. (<= 0.0002 ns/d)")
    ax1.bar(x + w, sch_diff, width=w, color="#1b9e77", label="Exact Schwarzschild vs. $O(c^{-2})$")
    ax1.axhline(sub["phi0_wgs_vs_iau_ns_day"].iloc[0], color="#666666", ls="--", lw=1.1, label="WGS-84 vs. IAU $L_G$ (0.058 ns/d)")

    ax1.set_yscale("log")
    ax1.set_ylim(1e-5, 450.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=7.5)
    ax1.set_ylabel("Magnitude of daily shift / uncertainty (ns/day)")
    ax1.set_title("(a) Secular Error Budget & Decomposed Uncertainty")
    ax1.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.92)

    # Panel (b): Within-orbit periodic perturbations & uncertainties (ps)
    j2_pp = np.maximum(sub["j2_periodic_pp_ps"].to_numpy(), 1e-4)
    sig_pp = sub["sigma_pp_op_ps"].to_numpy()
    sch_pp = np.maximum(sub["sch_vs_wf_waveform_ps"].to_numpy(), 1e-5)

    ax2.bar(x - w, j2_pp, width=w, color="#d95f02", label="Earth $J_2$ periodic pp")
    ax2.bar(x, sig_pp, width=w, color="#1f78b4", label="Param. uncertainty ($\\sigma_e = 10^{-6}$)")
    ax2.bar(x + w, sch_pp, width=w, color="#1b9e77", label="Exact Schwarzschild vs. $O(c^{-2})$")

    # Annotate Galileo 37.5 ps matching Delva et al. (2018, p. 3: ~40 ps)
    gal_idx = 4
    ax2.annotate(
        f"{j2_pp[gal_idx]:.1f} ps\n(Delva p. 3: ~40 ps)",
        xy=(gal_idx - w, j2_pp[gal_idx]),
        xytext=(1.4, 800.0),
        fontsize=7.3,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
    )

    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 1.5e5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=7.5)
    ax2.set_ylabel("Within-orbit periodic magnitude (ps)")
    ax2.set_title("(b) Within-Orbit Perturbations & Model Error")
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig5_stage_e_perturbations_uncertainty.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 figures in Results/figures/")


if __name__ == "__main__":
    main()
