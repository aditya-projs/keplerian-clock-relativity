"""Real-data validation against public IGS/CODE MGEX and Galileo BRDC products.

Downloads (if not cached in Data/mgex/) for GPS week 2237 day 0 (2022-11-20, DOY 324)
from the public BKG HTTPS archive:
  - CODE MGEX final SP3 orbit & 30-s RINEX clock:
    https://igs.bkg.bund.de/root_ftp/IGS/products/mgex/2237/com22370.{eph,clk}.Z
  - IGS/BKG Galileo broadcast navigation message:
    https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2022/324/BRDC00WRD_R_20223240000_01D_EN.rnx.gz

Analyzes E14 (GSAT0202), E18 (GSAT0201), and nominal circular control E01:
1. Extracts real ECEF trajectories from SP3, computes r(t), ECI velocity v_ECI = v_ECEF + omega x r,
   observed (a, e), and -2*(r . v_ECI)/c^2 along the real observed trajectory vs. Eq. (10).
2. Subtracts linear and quadratic clock-drift polynomials from the 30-s CODE RINEX CLK biases.
3. Compares the precise CODE .clk product against the Galileo broadcast clock polynomial
   (a_f0 + a_f1*dt + a_f2*dt^2) alone and with Galileo OS SIS ICD Eq. (14) Delta t_r added,
   demonstrating directly that neither precise .clk nor broadcast polynomials contain the
   ~760 ns periodic relativistic term (both tabulate smooth coordinate-time offsets).
"""

from __future__ import annotations

import gzip
import math
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
MGEX_DIR = DATA_DIR / "mgex"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from constants import C_LIGHT, GM_EARTH, OMEGA_EARTH
from relativity_clock import analytical_peak_to_peak_ns

MGEX_BASE_URL = "https://igs.bkg.bund.de/root_ftp/IGS/products/mgex/2237"
BRDC_BASE_URL = "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2022/324"
EPH_FILE = "com22370.eph.Z"
CLK_FILE = "com22370.clk.Z"
BRDC_FILE = "BRDC00WRD_R_20223240000_01D_EN.rnx.gz"

# Galileo OS SIS ICD v2.1 Section 5.1.4 Eq. (14) relativistic constant [s/m^(1/2)]
F_GALILEO_ICD: float = -4.442807309e-10


def ensure_mgex_files() -> tuple[Path, Path, Path]:
    MGEX_DIR.mkdir(parents=True, exist_ok=True)
    eph_path = MGEX_DIR / EPH_FILE
    clk_path = MGEX_DIR / CLK_FILE
    brdc_path = MGEX_DIR / BRDC_FILE
    for url, dest in [
        (f"{MGEX_BASE_URL}/{EPH_FILE}", eph_path),
        (f"{MGEX_BASE_URL}/{CLK_FILE}", clk_path),
        (f"{BRDC_BASE_URL}/{BRDC_FILE}", brdc_path),
    ]:
        if not dest.exists() or dest.stat().st_size == 0:
            print(f"Downloading {url} -> {dest} ...")
            urllib.request.urlretrieve(url, dest)
    return eph_path, clk_path, brdc_path


def _decompress_z(path: Path) -> str:
    return subprocess.check_output(["uncompress", "-c", str(path)], text=True)


def _decompress_gz(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_sp3_satellites(eph_text: str, sats: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    data: dict[str, list[dict[str, float]]] = {s: [] for s in sats}
    cur_t_s = None
    day0 = None
    for line in eph_text.splitlines():
        if line.startswith("* "):
            parts = line[2:].split()
            yr, mo, dy, hh, mm = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            ss = float(parts[5])
            ts = pd.Timestamp(year=yr, month=mo, day=dy, hour=hh, minute=mm) + pd.to_timedelta(ss, unit="s")
            if day0 is None:
                day0 = ts
            cur_t_s = (ts - day0).total_seconds()
        elif line.startswith("P") and cur_t_s is not None:
            sat = line[1:4]
            if sat in data:
                x_km = float(line[4:18])
                y_km = float(line[18:32])
                z_km = float(line[32:46])
                clk_us = float(line[46:60])
                data[sat].append(
                    {
                        "t_s": cur_t_s,
                        "x_m": x_km * 1e3,
                        "y_m": y_km * 1e3,
                        "z_m": z_km * 1e3,
                        "sp3_clk_us": clk_us,
                    }
                )
    return {s: pd.DataFrame(rows) for s, rows in data.items()}


def parse_rinex_clk(clk_text: str, sats: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    data: dict[str, list[dict[str, float]]] = {s: [] for s in sats}
    day0 = None
    for line in clk_text.splitlines():
        if line.startswith("AS "):
            sat = line[3:6].strip()
            if sat in data:
                parts = line.split()
                yr, mo, dy, hh, mm = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
                ss = float(parts[7])
                ts = pd.Timestamp(year=yr, month=mo, day=dy, hour=hh, minute=mm) + pd.to_timedelta(ss, unit="s")
                if day0 is None:
                    day0 = ts
                t_s = (ts - day0).total_seconds()
                bias_s = float(parts[9])
                data[sat].append({"t_s": t_s, "clk_bias_ns": bias_s * 1e9})
    return {s: pd.DataFrame(rows) for s, rows in data.items()}


def parse_galileo_brdc(
    brdc_text: str, sats: tuple[str, ...], data_source: int = 517
) -> dict[str, list[tuple[float, ...]]]:
    """Parse Galileo broadcast navigation records for a single message type (517 = I/NAV E1/E5b)."""

    def _pf(s: str) -> float:
        return float(s.replace("D", "E").replace("d", "E"))

    lines = brdc_text.splitlines()
    start_idx = next(i for i, l in enumerate(lines) if "END OF HEADER" in l) + 1
    out: dict[str, list[tuple[float, ...]]] = {s: [] for s in sats}
    i = start_idx
    while i + 7 < len(lines):
        hdr = lines[i]
        sat = hdr[:3].strip()
        if sat in out and len(hdr) > 23 and hdr[3] == " ":
            yr = int(hdr[4:8])
            mo = int(hdr[9:11])
            dy = int(hdr[12:14])
            hh = int(hdr[15:17])
            mm = int(hdr[18:20])
            ss = float(hdr[21:23])
            if yr == 2022 and mo == 11 and dy == 20:
                ds = int(round(_pf(lines[i + 5][23:42])))
                if ds == data_source:
                    t_oc = hh * 3600.0 + mm * 60.0 + ss
                    af0 = _pf(hdr[23:42])
                    af1 = _pf(hdr[42:61])
                    af2 = _pf(hdr[61:80])
                    l1 = lines[i + 1]
                    l2 = lines[i + 2]
                    l3 = lines[i + 3]
                    dn = _pf(l1[42:61])
                    m0 = _pf(l1[61:80])
                    ecc = _pf(l2[23:42])
                    sqrt_a = _pf(l2[61:80])
                    toe = _pf(l3[4:23])
                    out[sat].append((t_oc, af0, af1, af2, dn, m0, ecc, sqrt_a, toe))
            i += 8
        else:
            i += 1
    return out


def main() -> None:
    eph_path, clk_path, brdc_path = ensure_mgex_files()
    sats = ("E14", "E18", "E01")
    sp3_dict = parse_sp3_satellites(_decompress_z(eph_path), sats)
    clk_dict = parse_rinex_clk(_decompress_z(clk_path), sats)
    brdc_dict = parse_galileo_brdc(_decompress_gz(brdc_path), sats)

    summary_rows = []
    ts_rows = []

    for sat in sats:
        sp3 = sp3_dict[sat].copy()
        sp3 = sp3.loc[(sp3["t_s"] >= 0.0) & (sp3["t_s"] <= 86400.0)].reset_index(drop=True)
        t_sp3 = sp3["t_s"].to_numpy()
        x = sp3["x_m"].to_numpy()
        y = sp3["y_m"].to_numpy()
        z = sp3["z_m"].to_numpy()

        vx_ecef = CubicSpline(t_sp3, x)(t_sp3, 1)
        vy_ecef = CubicSpline(t_sp3, y)(t_sp3, 1)
        vz_ecef = CubicSpline(t_sp3, z)(t_sp3, 1)

        vx_eci = vx_ecef - OMEGA_EARTH * y
        vy_eci = vy_ecef + OMEGA_EARTH * x
        vz_eci = vz_ecef

        r_mag = np.sqrt(x**2 + y**2 + z**2)
        r_dot_v = x * vx_eci + y * vy_eci + z * vz_eci
        rel_sp3_ns = (-2.0 * r_dot_v / (C_LIGHT**2)) * 1e9

        r_min_km = float(np.min(r_mag) / 1e3)
        r_max_km = float(np.max(r_mag) / 1e3)
        a_obs_km = 0.5 * (r_min_km + r_max_km)
        e_obs = (r_max_km - r_min_km) / (r_max_km + r_min_km)
        eq10_pp_ns = analytical_peak_to_peak_ns(a_obs_km * 1e3, e_obs)

        clk = clk_dict[sat].copy()
        t_clk = clk["t_s"].to_numpy()
        b_ns = clk["clk_bias_ns"].to_numpy()
        poly1 = np.polyval(np.polyfit(t_clk, b_ns, 1), t_clk)
        poly2 = np.polyval(np.polyfit(t_clk, b_ns, 2), t_clk)
        res1_ns = b_ns - poly1
        res2_ns = b_ns - poly2

        # Broadcast nav comparison (BRDC polynomial alone vs BRDC + ICD Delta t_r)
        recs = sorted(brdc_dict[sat], key=lambda r: r[0])
        brdc_poly_ns = np.zeros_like(t_clk)
        brdc_dtr_ns = np.zeros_like(t_clk)
        for k, t_val in enumerate(t_clk):
            rec = min(recs, key=lambda r: abs(t_val - r[0]))
            t_oc, af0, af1, af2, dn, m0, ecc, sqrt_a, toe = rec
            dt_c = t_val - t_oc
            brdc_poly_ns[k] = (af0 + af1 * dt_c + af2 * (dt_c**2)) * 1e9
            a_m = sqrt_a**2
            n_val = math.sqrt(GM_EARTH / (a_m**3)) + dn
            m_anom = m0 + n_val * (t_val - toe)
            e_anom = m_anom
            for _ in range(12):
                e_anom = m_anom + ecc * math.sin(e_anom)
            brdc_dtr_ns[k] = (F_GALILEO_ICD * ecc * sqrt_a * math.sin(e_anom)) * 1e9

        code_minus_brdc_poly_pp_ns = float(np.ptp(b_ns - brdc_poly_ns))
        code_minus_brdc_with_dtr_pp_ns = float(np.ptp(b_ns - (brdc_poly_ns + brdc_dtr_ns)))

        summary_rows.append(
            {
                "sat": sat,
                "sp3_epochs": len(sp3),
                "clk_epochs": len(clk),
                "brdc_records": len(recs),
                "r_min_km": r_min_km,
                "r_max_km": r_max_km,
                "a_obs_km": a_obs_km,
                "e_obs": e_obs,
                "sp3_rel_pp_ns": float(np.ptp(rel_sp3_ns)),
                "eq10_pp_from_obs_ae_ns": eq10_pp_ns,
                "sp3_vs_eq10_pp_diff_ns": float(np.ptp(rel_sp3_ns) - eq10_pp_ns),
                "clk_lin_res_pp_ns": float(np.ptp(res1_ns)),
                "clk_lin_res_rms_ns": float(np.sqrt(np.mean(res1_ns**2))),
                "clk_quad_res_pp_ns": float(np.ptp(res2_ns)),
                "clk_quad_res_rms_ns": float(np.sqrt(np.mean(res2_ns**2))),
                "code_minus_brdc_poly_pp_ns": code_minus_brdc_poly_pp_ns,
                "code_minus_brdc_plus_dtr_pp_ns": code_minus_brdc_with_dtr_pp_ns,
                "brdc_dtr_pp_ns": float(np.ptp(brdc_dtr_ns)),
            }
        )

        res2_at_sp3 = np.interp(t_sp3, t_clk, res2_ns)
        for k in range(len(t_sp3)):
            ts_rows.append(
                {
                    "sat": sat,
                    "t_h": float(t_sp3[k] / 3600.0),
                    "r_km": float(r_mag[k] / 1e3),
                    "sp3_rel_osc_ns": float(rel_sp3_ns[k]),
                    "clk_quad_res_ns": float(res2_at_sp3[k]),
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    ts_df = pd.DataFrame(ts_rows)
    sum_df.to_csv(DATA_DIR / "stage_f_galileo_mgex_summary.csv", index=False)
    ts_df.to_csv(DATA_DIR / "stage_f_galileo_mgex_timeseries.csv", index=False)
    print("Real CODE MGEX + BRDC Validation Summary (2022-11-20):")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()