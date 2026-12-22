"""Physical constants and reference satellite orbit catalog.

All Earth/WGS-84 constants are taken directly from Ashby (2003),
'Relativity in the Global Positioning System', Living Rev. Relativ. 6, 1
(pp. 7, 10-11, 28), and Taylor, Wheeler & Bertschinger (2017, p. 9) for c.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Exact SI speed of light [m/s] (Taylor, Wheeler & Bertschinger 2017, p. 9)
C_LIGHT: float = 2.99792458e8

# WGS-84 (G873) Earth parameters (Ashby 2003, pp. 7, 10)
GM_EARTH: float = 3.986004418e14        # m^3 / s^2
R_EARTH_EQ: float = 6.3781370e6         # m (equatorial radius a_1)
J2_EARTH: float = 1.0826300e-3          # Earth quadrupole moment coefficient
OMEGA_EARTH: float = 7.2921151467e-5    # rad / s

# Minimum perigee altitude constraint [m] (Stage A plan: >= 300 km)
MIN_PERIGEE_ALT_M: float = 300.0e3
MIN_PERIGEE_RADIUS_M: float = R_EARTH_EQ + MIN_PERIGEE_ALT_M  # 6,678,137 m

SECONDS_PER_DAY: float = 86400.0

# Effective geoid potential / c^2 from Ashby (2003) Eq. (18), p. 11:
# Phi_0 / c^2 = -GM/(a1*c^2) - GM*J2/(2*a1*c^2) - omega^2 * a1^2 / (2*c^2)
PHI0_OVER_C2_WGS84_EXACT: float = (
    -GM_EARTH / (R_EARTH_EQ * C_LIGHT**2)
    - (GM_EARTH * J2_EARTH) / (2.0 * R_EARTH_EQ * C_LIGHT**2)
    - (OMEGA_EARTH**2 * R_EARTH_EQ**2) / (2.0 * C_LIGHT**2)
)
# Ashby (2003, Eq. 18, p. 11) printed rounded value & IAU TT value (p. 11)
PHI0_OVER_C2_ASHBY_ROUNDED: float = -6.96927e-10
PHI0_OVER_C2_IAU_TT: float = -6.969290134e-10

# Default choice for baseline calculations: WGS-84 Eq. (18) exact evaluation
PHI0_OVER_C2: float = PHI0_OVER_C2_WGS84_EXACT


@dataclass(frozen=True)
class OrbitPreset:
    name: str
    regime: str
    a_m: float
    e: float
    inclination_deg: float
    reference: str


# Eccentric Galileo (GSAT0201/0202) semi-major axis from Delva et al. (2018, p. 2):
# orbital period T ~ 13 h -> a = (GM * (T / 2pi)^2)^(1/3)
GALILEO_ECC_PERIOD_S: float = 13.0 * 3600.0
GALILEO_ECC_A_M: float = (GM_EARTH * (GALILEO_ECC_PERIOD_S / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)

ORBIT_CATALOG: tuple[OrbitPreset, ...] = (
    OrbitPreset(
        name="LEO (ISS-like)",
        regime="LEO",
        a_m=R_EARTH_EQ + 420.0e3,
        e=0.0005,
        inclination_deg=51.6,
        reference="Representative 420 km LEO",
    ),
    OrbitPreset(
        name="Zero-offset benchmark",
        regime="MEO",
        a_m=9545.0e3,
        e=0.0,
        inclination_deg=0.0,
        reference="Ashby (2003, p. 16, Fig. 2)",
    ),
    OrbitPreset(
        name="GLONASS (nominal)",
        regime="MEO",
        a_m=25508.0e3,
        e=0.001,
        inclination_deg=64.8,
        reference="Ashby (2003, pp. 16, 38)",
    ),
    OrbitPreset(
        name="GPS (circular)",
        regime="MEO",
        a_m=26561.75e3,
        e=0.0,
        inclination_deg=55.0,
        reference="Ashby (2003, pp. 16, 28)",
    ),
    OrbitPreset(
        name="GPS (e = 0.01)",
        regime="MEO",
        a_m=26561.75e3,
        e=0.01,
        inclination_deg=55.0,
        reference="Ashby (2003, p. 17)",
    ),
    OrbitPreset(
        name="Galileo (eccentric 5/6)",
        regime="MEO",
        a_m=GALILEO_ECC_A_M,
        e=0.162,
        inclination_deg=55.0,
        reference="Delva et al. (2018, p. 2)",
    ),
    OrbitPreset(
        name="Galileo (nominal)",
        regime="MEO",
        a_m=29600.0e3,
        e=0.0,
        inclination_deg=56.0,
        reference="Ashby (2003, p. 16)",
    ),
    OrbitPreset(
        name="Geostationary (GEO)",
        regime="GEO",
        a_m=42164.0e3,
        e=0.0,
        inclination_deg=0.0,
        reference="Ashby (2003, pp. 16, 37)",
    ),
    OrbitPreset(
        name="QZSS (elliptical GEO)",
        regime="GEO/HEO",
        a_m=42164.0e3,
        e=0.10,
        inclination_deg=43.0,
        reference="Ashby (2003, p. 37)",
    ),
    OrbitPreset(
        name="Molniya (HEO)",
        regime="HEO",
        a_m=26600.0e3,
        e=0.72,
        inclination_deg=63.4,
        reference="Standard 12-h Molniya orbit",
    ),
)
