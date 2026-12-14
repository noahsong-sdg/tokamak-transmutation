"""Publication-grade plotting utilities for the SOTA tokamak transmutation suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.5,
        }
    )


def plot_sota_tbr_au_comparison(report: Dict[str, Any], out_path: Path) -> Path:
    """Bar chart comparing TBR and Au-197 yield across nuclear libraries, 3D ports, and spin states."""
    _apply_style()
    t1 = report["track1_multilibrary_uq"]
    t23 = report["track2_3_ports_and_spin"]

    labels = [
        "Ideal 100%\nJENDL-5",
        "Ideal 100%\nENDF/B-VIII.0",
        "Ideal 100%\nFENDL-3.2/J5",
        "3D Ports+Div\nIsotropic",
        "3D Ports+Div\nSpin ||\n(sin²θ)",
        "3D Ports+Div\nSpin m=0\n(cos²θ)",
    ]
    tbr_vals = [
        t1["chrysopoeia_jendl5"]["tbr"]["mean"],
        t1["chrysopoeia_endfb80"]["tbr"]["mean"],
        t1["chrysopoeia_fendl32_jendl5"]["tbr"]["mean"],
        t23["realistic_ports_iso"]["tbr"]["mean"],
        t23["realistic_ports_spin_parallel"]["tbr"]["mean"],
        t23["realistic_ports_spin_longitudinal"]["tbr"]["mean"],
    ]
    au_vals = [
        t1["chrysopoeia_jendl5"]["au197_kg_yr"]["mean"],
        t1["chrysopoeia_endfb80"]["au197_kg_yr"]["mean"],
        t1["chrysopoeia_fendl32_jendl5"]["au197_kg_yr"]["mean"],
        t23["realistic_ports_iso"]["au197_kg_yr"]["mean"],
        t23["realistic_ports_spin_parallel"]["au197_kg_yr"]["mean"],
        t23["realistic_ports_spin_longitudinal"]["au197_kg_yr"]["mean"],
    ]

    x = np.arange(len(labels))
    colors = ["#2b6cb0", "#3182ce", "#4299e1", "#c53030", "#dd6b20", "#2f855a"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax1.bar(x, tbr_vals, color=colors, width=0.58)
    ax1.axhline(1.05, color="#111111", linestyle="--", lw=1.2, label="Self-sufficiency margin (~1.05)")
    ax1.axhline(1.00, color="#9b2c2c", linestyle=":", lw=1.2, label="TBR = 1.00 cliff")
    ax1.set_xticks(x, labels, fontsize=8)
    ax1.set_ylabel("Global Tritium Breeding Ratio (TBR)")
    ax1.set_ylim(0.60, 1.32)
    ax1.set_title("Nuclear Data UQ vs. 3D Port Penalty & Spin Focus")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    for xi, v in zip(x, tbr_vals):
        ax1.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)

    ax2.bar(x, au_vals, color=colors, width=0.58)
    ax2.set_xticks(x, labels, fontsize=8)
    ax2.set_ylabel("Annual $^{197}$Au Production (kg / yr at 1.5 GWth)")
    ax2.set_ylim(1800, 3200)
    ax2.set_title("$^{197}$Au Yield Sensitivity (1500 MWth, 210 mm LiHg)")
    for xi, v in zip(x, au_vals):
        ax2.text(xi, v + 28, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rz_maps(npz_path: Path, title: str, out_path: Path) -> Path:
    """Four-panel 2D (R,Z) maps of nuclear heating, NRT DPA/FPY, fast flux, and 14 MeV flux."""
    _apply_style()
    data = np.load(npz_path)
    r_m = data["r_grid"] / 100.0
    z_m = data["z_grid"] / 100.0

    panels = [
        ("heating_mw_m3", "Volumetric Heating (MW / m³)", "inferno", True),
        ("dpa_fpy", "Reference Damage (NRT DPA / FPY)", "magma", True),
        ("flux_fast_n_cm2_s", "Fast Flux >0.1 MeV (n cm⁻² s⁻¹)", "viridis", True),
        ("flux_14mev_n_cm2_s", "14 MeV Flux >10 MeV (n cm⁻² s⁻¹)", "plasma", True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.4), sharey=True)
    for ax, (key, label, cmap, use_log) in zip(axes, panels):
        arr = np.maximum(data[key], 0.0)
        if use_log:
            pos = arr[arr > 0]
            vmin = np.percentile(pos, 15) if len(pos) else 1e-6
            vmax = float(np.max(pos)) if len(pos) else 1.0
            im = ax.pcolormesh(
                r_m, z_m, np.clip(arr, vmin * 0.5, vmax),
                norm=matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax),
                cmap=cmap, shading="auto",
            )
        else:
            im = ax.pcolormesh(r_m, z_m, arr, cmap=cmap, shading="auto")
        ax.set_xlabel("R (m)")
        ax.set_title(label, fontsize=8.5)
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    axes[0].set_ylabel("Z (m)")
    fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_criticality_curve(keff_scan: List[Dict[str, Any]], out_path: Path) -> Path:
    """Plot keff vs actinide channel thickness for 237Np metal vs NpO2 (arXiv:2608.12963)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for kind, label, color, marker in [
        ("np237_metal", "$^{237}$Np metal (20.45 g/cm³)", "#c53030", "o"),
        ("npo2", "NpO$_2$ oxide (11.11 g/cm³)", "#2b6cb0", "s"),
    ]:
        pts = sorted([p for p in keff_scan if p["channel_kind"] == kind], key=lambda d: d["thickness_mm"])
        if not pts:
            continue
        x = [p["thickness_mm"] for p in pts]
        y = [p["keff_mean"] for p in pts]
        e = [p["keff_std_dev"] for p in pts]
        ax.errorbar(x, y, yerr=e, marker=marker, color=color, lw=2.0, capsize=3, label=label)

    ax.axhline(1.0, color="#111111", linestyle="--", lw=1.3, label="Criticality limit ($k_{\\mathrm{eff}} = 1$)")
    ax.axhspan(1.0, 1.15, color="#fed7d7", alpha=0.35)
    ax.set_xlabel("Actinide Channel Thickness (mm)")
    ax.set_ylabel("Effective Multiplication Factor ($k_{\\mathrm{eff}}$)")
    ax.set_ylim(0.1, 1.15)
    ax.set_title("Subcriticality Scan: $^{237}$Np Metal vs. NpO$_2$ in ARC-Class Blanket")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_depletion_summary(summary: Dict[str, Any], out_path: Path) -> Path:
    """Plot nuclide inventory trajectories across irradiation and post-irradiation cooling."""
    _apply_style()
    t = np.asarray(summary["times_years"], dtype=float)
    eoi_t = float(summary["eoi_years"])
    trajs = summary["trajectories"]
    kind = summary["channel_kind"]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.axvspan(0.0, eoi_t, color="#ebf8ff", alpha=0.6, label=f"1.5 GWth irradiation ({eoi_t:.1f} yr)")

    if kind == "lihg":
        ax.plot(t, trajs["Au197"]["total_kg"], lw=2.2, color="#d69e2e", label="$^{197}$Au (kg)")
        ax.plot(t, np.asarray(trajs["Au195"]["total_kg"]) * 1e3, lw=1.8, color="#c53030", label="$^{195}$Au (g)")
        ax.plot(t, np.asarray(trajs["Tl204"]["total_kg"]) * 1e3, lw=1.8, color="#805ad5", label="$^{204}$Tl (g)")
        ax.set_yscale("log")
        ax.set_ylabel("Inventory (Au-197 in kg; impurities in g)")
        ax.set_title("Chrysopoeia Coupled CF4 Depletion & Cooldown (1 yr + 30 yr decay)")
    elif kind == "ndli":
        ax.plot(t, trajs["Pm147"]["blanket_kg"], lw=2.0, color="#2b6cb0", label="$^{147}$Pm in blanket (kg)")
        ax.plot(t, trajs["Pm147"]["extracted_kg"], lw=2.2, ls="--", color="#2f855a", label="$^{147}$Pm extracted stream (kg)")
        ax.plot(t, trajs["Sm151"]["total_kg"], lw=1.8, color="#c53030", label="$^{151}$Sm impurity (kg)")
        ax.set_ylabel("Mass (kg)")
        ax.set_title("$^{148}$Nd Blanket Depletion with Continuous Online Pm+Sm Extraction")
    else:
        ax.plot(t, trajs["Pu238"]["total_kg"], lw=2.2, color="#2b6cb0", label="$^{238}$Pu (kg)")
        ax.plot(t, trajs["Pu236"]["total_kg"], lw=2.2, color="#dd6b20", label="$^{236}$Pu (kg, patched $^{236m}$Np)")
        ax.plot(t, trajs["Pu239"]["total_kg"], lw=1.8, ls="--", color="#c53030", label="$^{239}$Pu (kg)")
        ax.plot(t, trajs["U232"]["total_kg"], lw=1.8, color="#2f855a", label="$^{232}$U (kg)")
        ax.set_yscale("log")
        ax.set_ylabel("Total Bred Inventory (kg)")
        ax.set_title("5 mm NpO$_2$ Channel: 5-yr Irradiation + 50-yr Cooling (Isomer-Patched)")

    ax.set_xlabel("Time (years)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
