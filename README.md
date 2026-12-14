# Tokamak & Compact D–T Fusion Transmutation Neutronics

Reproducible 3D Monte Carlo neutronics, coupled burnup/depletion, criticality, and photon-shielding suite built on the open-source fusion neutronics stack (`Paramak` + `cad-to-dagmc` + `openmc-plasma-source` + `OpenMC 0.16.0` DAGMC/Embree) in a native `linux/arm64` / `linux/amd64` container.

Reproduces and extends Marathon Fusion's 2025–2026 isotope-production lineage (`arXiv:2507.13461`, `2512.09242`, `2605.20260`, `2608.12963`, `2609.19166`, `2610.11080`) with **six verified tracks**:

1. **Multi-Library Nuclear Data UQ** (`JENDL-5`, `ENDF/B-VIII.0`, `FENDL-3.2/JENDL-5` hybrid on identical watertight conformal Gmsh DAGMC meshes).
2. **3D Engineering Heterogeneity + Structural Radiation Damage + Coupled $n$–$\gamma$ Dose** (replacing idealized 100%-coverage shells with upper/lower W–CuCrZr–Eurofer97 divertor cassettes and an open outboard equatorial diagnostic/RF port duct, scoring NRT DPA/FPY, He/H appm/FPY, prompt ICRP-116 photon dose, and 2D $(R,Z)$ cylindrical mesh maps).
3. **Spin-Polarized Anisotropic D–T Neutron Sources** (local toroidal-$\mathbf{B}$-aligned $\sin^2\theta$ and $\cos^2\theta$ angular emission distributions testing divertor unloading and TBR/yield recovery).
4. **Coupled `CF4` Burnup + Continuous Online Extraction (`TransferRates`) + Actinide Isomer Patch** (1-yr chrysopoeia + 30-yr cooldown, 5-yr $^{148}\text{Nd} \to {}^{147}\text{Pm}$ with online Pm+Sm extraction, and 5-yr $\text{NpO}_2$ with an evaluated $^{237}\text{Np}(n,2n)^{236\text{m}}\text{Np}$ chain patch).
5. **Actinide Subcriticality ($k_{\text{eff}}$) & Nuclear-Battery Shielding** ($^{237}\text{Np}$ metal vs. $\text{NpO}_2$ criticality curves and 1 kWth ICRP-116 photon/bremsstrahlung DU shielding).
6. **Compact Medical D–T Beam-Target & Stage-2 Thermal Research-Reactor Pin Depletion** (`arXiv:2609.19166` $^{212}\text{Pb}$ / $^{225}\text{Ac}$ generator routes).

---

## Headline Findings

![Nuclear Data UQ vs. 3D Port Penalty & Spin Focus](docs/figures/sota_tbr_au_comparison.png)

![2D (R,Z) Heating, Damage, and Fast Flux Maps with Divertor & Equatorial Port](docs/figures/rz_maps_realistic_ports.png)

### 1. Idealized Coverage vs. 3D Ports, Spin Polarization & Nuclear Data UQ (`1500 MWth`, 210 mm 85 at% Hg)

| Case | Nuclear Data | Global TBR | $^{197}\text{Au}$ Yield | First-Wall W / V-4Cr-4Ti Damage | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Ideal 100% shell (`2507.13461` benchmark) | `JENDL-5` | **`1.2040 ± 0.0021`** | **`2,898 ± 6 kg/yr`** | `13.3` / `15.2` DPA/FPY; `5.9` / `34.7` He appm/FPY | Paper: TBR `1.19`, `2,953 kg/yr`, `3.22 t` $^6\text{Li}$ (`0.0%` diff) |
| Ideal 100% shell (identical DAGMC mesh) | `ENDF/B-VIII.0` | **`1.2202 ± 0.0017`** | **`2,982 ± 6 kg/yr`** | — | `+2.9%` Au, `+1.3%` TBR spread vs. JENDL-5 |
| Ideal 100% shell (identical DAGMC mesh) | `FENDL-3.2/J5` | **`1.1930 ± 0.0015`** | **`2,883 ± 6 kg/yr`** | — | Fusion-library structural/FLiBe + JENDL-5 Hg |
| **3D Divertor + Equatorial Port** (isotropic) | `JENDL-5` | **`0.7994 ± 0.0015`** | **`2,180 ± 4 kg/yr`** | `13.1` / `16.0` DPA/FPY; `40.3` He appm/FPY (`V`); div `0.97` DPA | **−0.405 TBR cliff** (below self-sufficiency); `14.8 kSv/hr` prompt tank $\gamma$ dose |
| **3D Ports + Spin $\parallel$** ($\sin^2\theta \perp \mathbf{B}$) | `JENDL-5` | **`0.8011 ± 0.0012`** | **`2,181 ± 5 kg/yr`** | div `0.97` DPA/FPY | Poloidal beaming hits top/bottom divertors & port equally |
| **3D Ports + Spin $m=0$** ($\cos^2\theta \parallel \mathbf{B}$) | `JENDL-5` | **`0.8489 ± 0.0020`** | **`2,321 ± 6 kg/yr`** | div **`0.71` DPA/FPY** (`−27%`), **`10.8` He appm** (`−37%`) | Toroidal focusing recovers **`+0.050` TBR** and **`+141 kg/yr` Au** |

### 2. Coupled `CF4` Depletion, Continuous Online Extraction & the Stock-Chain $^{236\text{m}}\text{Np}$ Bug

![5 mm NpO2 Depletion with Isomer Patch](docs/figures/depletion_npo2_5yr_isomer_patched.png)

- **Nuclear-Data Finding (Stock OpenMC Fast Chains):** Official `chain_endfb80_fast.xml`, `chain_endfb81_fast.xml`, `chain_jendl5_fast.xml`, and `chain_jeff40_fast.xml` omit `branching` on `Np237(n,2n)`, routing **100%** to the 154-kyr ground state `Np236` and **0%** to the 22.5-hr isomer `Np236_m1` (52.5% $\beta^- \to {}^{236}\text{Pu}$). Unpatched, a 5-yr $\text{NpO}_2$ run yields only `0.10 kg` $^{236}\text{Pu}$ (`55 ppm`, falsely failing the `>100 ppm` self-protecting safeguards threshold).
- **With `patch_chain_for_actinide_isomers()`** (`0.74 -> Np236_m1`, `0.26 -> Np236`, matching `arXiv:2608.12963` Table VI):
  - **5 mm $\text{NpO}_2$ (5 yr + online Pu/U extraction):** **`58.3 kg` $^{236}\text{Pu}$** (`2.97%` of bred Pu $\gg 100\text{ ppm}$ self-protecting), `1,897 kg` $^{238}\text{Pu}$, `3.91 kg` $^{239}\text{Pu}$, and **`44.7 kg` $^{232}\text{U}$** (`23.5%` of bred U, self-protecting; paper benchmark: `~2.3%` Pu-236 and `29%` U-232).
- **Chrysopoeia 1-yr `CF4` + 30-yr cooldown (`arXiv:2507.13461`):** **`2,828 kg`** $^{197}\text{Au}$ (including back-burnup), **`282.0 g`** $^{195}\text{Au}$ (paper Table 2: `289 g`), `92.0 g` $^{204}\text{Tl}$ (chemically separated), gold hands-on cooldown **`13.7 / 15.4 / 17.1 yr`** to `100 / 10 / 1 Bq/g` (paper: `~17.7 yr`).
- **$^{148}\text{Nd} \to {}^{147}\text{Pm}$ 5-yr Online Pm+Sm Extraction (`arXiv:2605.20260`):** **`3,934 kg`** $^{147}\text{Pm}$ (`3.65 billion Ci`: `3,749 kg` extracted stream + `185 kg` blanket) and `42.7 kg` $^{151}\text{Sm}$.

### 3. Actinide Subcriticality ($k_{\text{eff}}$) & ICRP-116 Battery Shielding (`arXiv:2608.12963`)

![Np-237 Metal vs NpO2 Subcriticality Curve](docs/figures/criticality_np237_vs_npo2.png)

- **$^{237}\text{Np}$ metal criticality scan (`ENDF/B-VIII.0`):** `5 mm: 0.3825 ± 0.0008`, `15 mm: 0.7688 ± 0.0017`, `25 mm: 0.9886 ± 0.0018`, `30 mm: 1.0655 ± 0.0025` (crosses $k_{\text{eff}} = 1$ at `~25.7 mm`; paper: `0.38 / 0.76 / 0.98 / 1.05`, critical at `~26.5 mm`).
- **$\text{NpO}_2$ oxide scan:** `5 mm: 0.2049 ± 0.0005`, `25 mm: 0.6285 ± 0.0016`, `50 mm: 0.8855 ± 0.0015` (paper: `0.21 / 0.62 / 0.87`, subcritical past `50 mm`).
- **1 kWth battery @ 1 m (DU shield, OpenMC photon transport + ICRP-116 AP):** $^{236}\text{Pu}$ (`6 cm` DU: `57.8 mSv/hr`, `10 cm` DU: `2.66 mSv/hr`); $^{210}\text{Pb}$ bremsstrahlung (`6 cm` DU: fully attenuated below MC floor at 1.2M histories); $^{238}\text{Pu}$ reference (`1 cm` DU: `8.04 µSv/hr`).

### 4. Compact D–T Medical Generators & Stage-2 Thermal Reactor Pins (`arXiv:2609.19166`)

- **Compact `10 cm²` D–T TiT disc (`S = 2×10¹⁴ n/s`):**
  - `20 cm` $^{232}\text{Th}$ (`662.8 kg`): **`1.11 kg` $^{231}\text{Pa}$ / MW·yr DT** (`0.259` atoms/n).
  - `20 cm` `27 at%` $^{230}\text{Th}$ mill residue: **`348 Ci` $^{229}\text{Th}$** in 6 mo @ 10 MW DT (`8.36M` $^{225}\text{Ac}$ ref. doses/yr).
  - `1 kg` $^{237}\text{Np}$ metal: `0.0229` $(n,2n)$/n, `21.9 MW/m³` heating (within `100 MW/m³` limit at $2\times 10^{14}$ n/s).
- **Stage-2 thermal research-reactor cermet pin (`10 wt%` in Al, $\phi_{\text{th}} = 10^{14}\text{ n cm}^{-2}\text{ s}^{-1}$):**
  - $^{231}\text{Pa} \to {}^{232}\text{U}$: peaks at **`0.415 g/g` at `2.1 yr`** (paper: **`0.41 g/g` at `2.0 yr`**).
  - $^{228}\text{Th} \to {}^{229}\text{Th}$: peaks at **`0.248 g/g` at `2.1 yr`** (paper: **`0.244 g/g` at `1.8 yr`**).

Full machine-readable benchmark outputs live in [docs/sota_benchmark_report.json](docs/sota_benchmark_report.json) with additional depletion figures in [docs/figures/](docs/figures/).

---

## Architecture

```text
tokamak_transmutation/
├── presets.py          # 12 published & SOTA tokamak blanket configs (Hg, Nd, Th, Np, NpO2, Pa, U)
├── materials.py        # Temperature-dependent LiHg/NdLi alloys, actinides, W, V-4Cr-4Ti, FLiBe, divertor
├── geometry.py         # Paramak 0.12 + CadQuery 3D divertor/port cutouts + conformal Gmsh DAGMC export
├── source.py           # openmc-plasma-source + local-B-aligned spin-polarized anisotropic D-T sources
├── simulation.py       # Multi-library transport, NRT DPA & He/H appm, 2D (R,Z) mesh tallies, keff mode
├── depletion.py        # CoupledOperator + CF4Integrator + TransferRates online extraction + isomer patch
├── dose.py             # Coupled photon/bremsstrahlung shielding + ICRP-116 effective dose calculator
├── compact_target.py   # arXiv:2609.19166 compact D-T disc targets + thermal research-reactor cermet pin
├── plotting.py         # Matplotlib figure generators for all 6 tracks
└── cli.py              # Unified CLI across transport, keff, deplete, shield, compact, reactor-pin
```

---

## Quick Start

```bash
# 1. Build native arm64/amd64 OpenMC (DAGMC + Embree) + Paramak + cad-to-dagmc container
docker build -t marathon-neutronics:latest .

# 2. Download official JENDL-5, ENDF/B-VIII.0, FENDL-3.2 HDF5 libraries + fast depletion chains
./scripts/fetch_nuclear_data.sh

# 3. Run unit tests (8 tests covering presets, enrichment, spin PDFs, isomer patching, cooldown)
./run_in_docker.sh python -m pytest -v tests/

# 4. List all 12 published & SOTA presets
./run_in_docker.sh python -m tokamak_transmutation.cli --list-presets

# 5. Run realistic 3D divertor + equatorial port + coupled photon + 2D (R,Z) mesh simulation
./run_in_docker.sh python -m tokamak_transmutation.cli --preset chrysopoeia_realistic_ports

# 6. Run coupled depletion with continuous online extraction (Pm + Sm)
./run_in_docker.sh python -m tokamak_transmutation.cli \
  --mode deplete --preset pm147_beta_battery --irrad-years 5 --extract-elements Pm Sm

# 7. Run actinide subcriticality (keff) scan or compact D-T medical target
./run_in_docker.sh python -m tokamak_transmutation.cli --mode keff --preset alpha_battery_np237 --channel-cm 2.5
./run_in_docker.sh python -m tokamak_transmutation.cli --mode compact --compact-target th230_27pct_20cm

# 8. Reproduce the entire 6-track SOTA benchmark report + all figures
./run_in_docker.sh python -u scripts/run_sota_suite.py
```

---

## Engineering & Numerical Notes

- **Conformal vs. Non-Conformal DAGMC Meshing:** `cad-to-dagmc`'s `cadquery` backend triangulates adjacent concentric curved shells independently, creating chordal slivers where rays enter the implicit complement void and tunnel across the FLiBe blanket (`~25%` artificial leakage). Switching to imprinted conformal `gmsh` (`min_mesh_size=0.5 cm`) with a `2°` sector overhang clipped by analytic OpenMC reflective planes drops non-port leakage to `0.08–0.18%`.
- **Single-Temperature FENDL-3.2 Fallback:** `FENDL-3.2` distributes cross sections at `294 K` only, so `settings.temperature` uses `method="interpolation"` with `tolerance=700 K` to allow hybrid `FENDL-3.2` (structural/FLiBe) + `JENDL-5` (Hg/actinides at `900 K`) transport.
- **Gas-Production Score Aliases in OpenMC 0.16:** `He4-production` and `H1-production` are serialized as `(n,Xa)` and `(n,Xp)` in `StatePoint` dataframes; `simulation.py` handles both aliases so structural He/H appm/FPY tallies are always populated.
