"""Generate a labelled Grade 11 conceptual diagram of relativistic satellite clock effects."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Arc
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "Results" / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "figure.dpi": 300,
    })

    fig, (ax_orb, ax_bal) = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left panel: Elliptical orbit with Earth, geoid, perigee/apogee, velocity & gravity arrows
    a, e = 2.55, 0.42
    b = a * np.sqrt(1 - e**2)
    c_foc = a * e
    theta = np.linspace(0, 2 * np.pi, 400)
    x_orb = a * np.cos(theta) - c_foc
    y_orb = b * np.sin(theta)

    ax_orb.plot(x_orb, y_orb, color="#1f4e78", lw=2.0, label="Elliptical orbit (focus at Earth)")
    earth = Circle((0, 0), 0.92, facecolor="#4a90c2", edgecolor="#0b2545", lw=1.5, zorder=4)
    geoid = Circle((0, 0), 0.97, fill=False, linestyle="--", edgecolor="#e67e22", lw=1.2, zorder=5)
    ax_orb.add_patch(earth)
    ax_orb.add_patch(geoid)
    ax_orb.text(0, -0.08, "Earth\n(GM_E)", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold", zorder=6)
    ax_orb.text(0.0, -1.24, "Geoid reference clock (t_geoid)", ha="center", va="top", color="#b85d0b", fontsize=7.6)

    # Perigee & Apogee markers
    xp, yp = a - c_foc, 0.0
    xa, ya = -a - c_foc, 0.0
    ax_orb.scatter([xp, xa], [yp, ya], color="#d62728", s=36, zorder=7)
    ax_orb.text(xp + 0.12, -0.35, "Perigee r_p\n(fast v, deep V)", fontsize=7.5, color="#8b1a1a")
    ax_orb.text(xa - 0.12, 0.35, "Apogee r_a\n(slow v, shallow V)", ha="center", fontsize=7.5, color="#8b1a1a")

    # Semi-major axis line
    ax_orb.plot([-a - c_foc, a - c_foc], [0, 0], ":", color="#555555", lw=1.0)
    ax_orb.text(-c_foc, 0.18, "2a", ha="center", fontsize=8.0, color="#333333")

    # Satellite at E = 65 deg
    E_sat = np.deg2rad(65)
    xs = a * np.cos(E_sat) - c_foc
    ys = b * np.sin(E_sat)
    ax_orb.scatter([xs], [ys], color="#1b9e77", edgecolor="black", s=65, zorder=8)
    ax_orb.text(xs + 0.18, ys + 0.25, "Satellite clock (tau)", fontsize=8.0, fontweight="bold", color="#0f5c43")

    # Velocity tangent arrow
    dx = -a * np.sin(E_sat)
    dy = b * np.cos(E_sat)
    norm = np.hypot(dx, dy)
    ax_orb.annotate("v (SR slows)", xy=(xs + 0.85 * dx / norm, ys + 0.85 * dy / norm),
                    xytext=(xs + 0.55, ys + 1.05), fontsize=7.5, color="#d95f02",
                    arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.4))

    # Radial gravity arrow toward center
    r_norm = np.hypot(xs, ys)
    ax_orb.annotate("g (GR speeds)", xy=(xs * 0.45, ys * 0.45), xytext=(xs + 0.75, ys - 0.55),
                    fontsize=7.5, color="#1b9e77",
                    arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.4))

    ax_orb.set_aspect("equal")
    ax_orb.set_xlim(-4.3, 2.3)
    ax_orb.set_ylim(-2.6, 2.7)
    ax_orb.axis("off")
    ax_orb.set_title("(a) Orbital Geometry & Competing Effects", fontsize=10.0, fontweight="bold")

    # Right panel: Regime tug-of-war bar chart (from Data/stage_d_catalog.csv values)
    regimes = ["ISS (420 km)", "Zero-pt (9,545 km)", "GPS (26,562 km)", "GEO (42,164 km)"]
    grav = np.array([3.85, 19.67, 45.79, 53.55])
    vel = np.array([-28.18, -19.67, -7.21, -6.97])
    net = grav + vel
    x = np.arange(len(regimes))
    w = 0.25

    ax_bal.bar(x - w, grav, width=w, color="#1b9e77", label="GR blueshift (+)")
    ax_bal.bar(x, vel, width=w, color="#d95f02", label="SR Doppler (-)")
    ax_bal.bar(x + w, net, width=w, color="#1f4e78", label="Net daily offset")
    ax_bal.axhline(0, color="black", lw=0.9)
    ax_bal.set_xticks(x)
    ax_bal.set_xticklabels(regimes, fontsize=7.6, rotation=12, ha="right")
    ax_bal.set_ylabel("Daily rate offset (us/day)")
    ax_bal.set_title("(b) Tug-of-War by Altitude", fontsize=10.0, fontweight="bold")
    ax_bal.grid(axis="y", alpha=0.25)
    ax_bal.spines["top"].set_visible(False)
    ax_bal.spines["right"].set_visible(False)
    ax_bal.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.8)
    out = FIG_DIR / "fig0_grade11_time_dilation_concept.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
