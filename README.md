# Keplerian Clock Relativity

**Semi-Major Axis, Eccentricity, and $J_2$ Oblateness Effects on Relativistic Satellite Clock Offsets: Analytical Scaling and GNSS Cross-Checks**

**Author:** Aditya Mittal (`School: GIIS Abu Dhabi | Grade: 11`)

## Overview

Atomic clocks aboard Earth-orbiting satellites tick at a different rate from identical reference clocks on Earth's rotating geoid due to competing **General Relativistic (GR)** gravitational blueshift and **Special Relativistic (SR)** velocity time dilation.

This repository contains the analytical model, Keplerian numerical verification pipeline, unit tests, and figure generators investigating one central question across orbits with perigee altitude $h_p \ge 300\ \mathrm{km}$:

> How does the average daily relativistic clock offset, and its variation within one orbit, depend on semi-major axis $a$ and eccentricity $e$?

### Key Verified Results
- **GPS circular benchmark ($a = 26,561.75\ \mathrm{km}$):** $+38.575\ \mu\mathrm{s/day}$ net offset ($+45.788\ \mu\mathrm{s/day}$ GR blueshift, $-7.213\ \mu\mathrm{s/day}$ SR velocity slowing; fractional rate $+4.46471 \times 10^{-10}$, matching Ashby 2003).
- **Circular zero-offset radius:** $a_0 = 9,545.52\ \mathrm{km}$ ($h_0 = 3,167.38\ \mathrm{km}$), matching Ashby (2003, p. 16, Fig. 2).
- **Eccentricity invariance of the daily mean:** At $O(c^{-2})$, eccentricity $e$ does not alter the orbit-averaged daily offset, which depends solely on semi-major axis $a$.
- **Within-orbit periodic swing:** Scales as $e\sqrt{a}$, split 50/50 between gravitational and velocity terms via the vis-viva equation, reaching **$761.39\ \mathrm{ns}$** total (**$380.70\ \mathrm{ns}$** gravitational-only) for eccentric Galileo ($a_{\mathrm{BK}} = 27,977.6\ \mathrm{km}, e = 0.162, T = 12.94\ \mathrm{h}$) and **$3,299.60\ \mathrm{ns}$** peak-to-peak for Molniya ($e = 0.720$).
- **Numerical verification & $J_2$ bounds:** Composite Simpson quadrature ($N = 4,096$) matches analytical weak-field predictions to $1.42 \times 10^{-8}\ \mathrm{ps/day}$ (daily rate) and $8.0 \times 10^{-4}\ \mathrm{ps}$ (waveform), and matches stabilized Schwarzschild integration to $\le 0.058\ \mathrm{ps/day}$. Across $h_p \ge 300\ \mathrm{km}$, Earth's $J_2$ secular shift spans roughly $-198.3$ to $+99.2\ \mathrm{ns/day}$ (Eq. 11, $a_{\mathrm{BK}}$ convention).

---

## Visual Overview

### 1. Conceptual Geometry & Altitude Tug-of-War
![Conceptual diagram of orbital geometry and relativistic tug-of-war by altitude](Results/figures/fig0_grade11_time_dilation_concept.png)

### 2. Literature Benchmarks & Numerical Quadrature Convergence
![Stage C validation against Ashby 2003 and composite Simpson convergence](Results/figures/fig1_validation_benchmarks.png)

### 3. $(a, e)$ Design Space ($h_p \ge 300\ \mathrm{km}$)
![Daily clock offset and peak-to-peak periodic swing across the (a, e) design space](Results/figures/fig2_ae_design_space.png)

### 4. Within-Orbit Waveforms & Eccentricity Skew
![Normalized and physical within-orbit relativistic clock waveforms across regimes](Results/figures/fig3_within_orbit_waveforms.png)

### 5. Gravitational vs. Velocity Decomposition (Galileo & Molniya)
![Instantaneous rate deviation and 50/50 vis-viva decomposition for Galileo and Molniya](Results/figures/fig4_galileo_molniya_decomposition.png)

### 6. $J_2$ Oblateness Perturbations & Operational Uncertainty
![Secular J2 shift and operational orbital uncertainty budget](Results/figures/fig5_stage_e_perturbations_uncertainty.png)

---

## Repository Structure

```text
.
├── Code/
│   ├── constants.py                # WGS-84, Ashby (2003), and orbital catalog constants
│   ├── relativity_clock.py         # Analytical formulas, Kepler solver, quadrature checks, J2 & errors
│   ├── run_pipeline.py             # Generates Data/*.csv, Results/summary_metrics.json, provenance.json
│   ├── make_grade11_diagram.py     # Generates Results/figures/fig0_grade11_time_dilation_concept.png
│   ├── make_figures.py             # Generates Results/figures/fig1..fig5
│   ├── rebuild_all.py              # Single-command full rebuild (tests -> pipeline -> validation -> figures)
│   └── tests/
│       └── test_relativity_clock.py # Unit validation and physics checks
├── Data/                           # Generated CSV datasets (optional / reproducible)
├── Results/figures/                # Generated PNG figures
├── requirements.txt
└── .gitignore
```

---

## Setup & Usage

### 1. Create a virtual environment and install dependencies
```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the test suite
```zsh
pytest -v Code/tests/test_relativity_clock.py
```

### 3. Run the numerical pipeline and generate figures
```zsh
python Code/run_pipeline.py
python Code/make_grade11_diagram.py
python Code/make_figures.py
```

### 4. Full rebuild
```zsh
python Code/rebuild_all.py
```
