#!/usr/bin/env python3
"""Generate the closed-loop summary figure (Figure 4 of the camera-ready paper)."""

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent

TEXT = "#20262E"
MUTED = "#5D6872"
BORDER = "#C8D0D8"
PANEL = "#F7F9FA"
RHO = "#2A6FBB"  # same rho/D/H colors as Figures 1-2: rho blue
DM = "#2E8B57"  # D green
HAM = "#DD7A08"  # H orange
ORACLE = "#5F6670"
GOOD = "#FFFFFF"  # only the slower-than-SAD region is shaded
BAD = "#F1F3F4"
ARROW = "#65717C"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.0,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.6,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Export editable vectors and review rasters from the same Python figure."""
    for suffix in ("pdf", "svg"):
        fig.savefig(HERE / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        HERE / f"{stem}.tiff",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str = PANEL,
    edgecolor: str = BORDER,
    linewidth: float = 0.8,
    radius: float = 0.012,
    zorder: int = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def stage_header(ax: plt.Axes, x: float, number: str, label: str) -> None:
    ax.add_patch(
        Circle(
            (x, 0.90),
            0.020,
            transform=ax.transAxes,
            facecolor=TEXT,
            edgecolor="none",
            zorder=5,
        )
    )
    ax.text(
        x,
        0.90,
        number,
        transform=ax.transAxes,
        color="white",
        fontsize=6.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        x + 0.030,
        0.90,
        label,
        transform=ax.transAxes,
        color=MUTED,
        fontsize=6.5,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=6,
    )


def connector(ax: plt.Axes, x0: float, x1: float, y: float = 0.48) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=1.0,
            color=ARROW,
            shrinkA=0,
            shrinkB=0,
            zorder=8,
        )
    )


def make_overview() -> None:
    """Create a four-stage overview of the paper's closed-loop benchmark."""
    fig, ax = plt.subplots(figsize=(7.0, 2.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        (0.015, 0.12, 0.205, 0.70),
        (0.255, 0.12, 0.285, 0.70),
        (0.575, 0.12, 0.225, 0.70),
        (0.835, 0.12, 0.150, 0.70),
    ]
    for x, y, w, h in boxes:
        rounded_box(ax, (x, y), w, h)

    stage_header(ax, 0.035, "1", "BUILD")
    stage_header(ax, 0.275, "2", "LEARN")
    stage_header(ax, 0.595, "3", "INJECT")
    stage_header(ax, 0.855, "4", "MEASURE")

    # Stage 1: periodic materials and the frozen train/validation/test split.
    atom_xy = np.array(
        [
            [0.052, 0.61],
            [0.090, 0.70],
            [0.130, 0.61],
            [0.170, 0.70],
            [0.090, 0.52],
            [0.130, 0.43],
            [0.170, 0.52],
        ]
    )
    bonds = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (2, 4), (2, 6)]
    for i, j in bonds:
        ax.plot(
            atom_xy[[i, j], 0],
            atom_xy[[i, j], 1],
            transform=ax.transAxes,
            color="#9AA5AE",
            linewidth=1.0,
            zorder=3,
        )
    atom_colors = [RHO, DM, HAM, RHO, HAM, DM, RHO]
    for (x, y), color in zip(atom_xy, atom_colors):
        ax.add_patch(
            Circle(
                (x, y),
                0.012,
                transform=ax.transAxes,
                facecolor=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )
        )
    ax.text(0.117, 0.745, r"Alexandria to $\rho$HD-43K", transform=ax.transAxes, ha="center", va="center", fontsize=7.6, fontweight="bold", color=TEXT)
    ax.text(0.117, 0.335, r"43,851 ABACUS $\rho/D/H$ records", transform=ax.transAxes, ha="center", va="center", fontsize=5.9, color=MUTED)
    ax.plot([0.038, 0.197], [0.285, 0.285], transform=ax.transAxes, color=BORDER, linewidth=0.7)
    ax.text(0.117, 0.232, "39,749 train  /  2,000 val", transform=ax.transAxes, ha="center", va="center", fontsize=6.3, color=TEXT)
    ax.text(0.117, 0.175, "1,999 frozen test crystals", transform=ax.transAxes, ha="center", va="center", fontsize=5.9, fontweight="bold", color=TEXT)

    # Stage 2: three target representations and eight learned initializers.
    ax.text(0.3975, 0.755, "Electronic-state models", transform=ax.transAxes, ha="center", va="center", fontsize=7.6, fontweight="bold", color=TEXT)
    rows = [
        (0.625, RHO, r"$\rho$", "Charge density", "4 initializers  |  direct + residual"),
        (0.455, DM, r"$D$", "Density matrix", "2 initializers  |  direct + residual"),
        (0.285, HAM, r"$H$", "Hamiltonian", "2 initializers  |  direct + residual"),
    ]
    for y, color, symbol, target, detail in rows:
        rounded_box(ax, (0.275, y - 0.060), 0.245, 0.120, facecolor="white", edgecolor=color, linewidth=0.9, radius=0.008, zorder=2)
        ax.add_patch(Circle((0.299, y), 0.018, transform=ax.transAxes, facecolor=color, edgecolor="none", zorder=4))
        ax.text(0.299, y, symbol, transform=ax.transAxes, ha="center", va="center", color="white", fontsize=7.0, fontweight="bold", zorder=5)
        ax.text(0.326, y + 0.020, target, transform=ax.transAxes, ha="left", va="center", fontsize=6.5, fontweight="bold", color=TEXT)
        ax.text(0.326, y - 0.028, detail, transform=ax.transAxes, ha="left", va="center", fontsize=4.9, color=color, fontweight="bold")
    ax.text(0.3975, 0.170, "3 targets  |  8 initializers", transform=ax.transAxes, ha="center", va="center", fontsize=5.9, fontweight="bold", color=TEXT)

    # Stage 3: matched SAD/AI inputs enter the same ABACUS SCF loop.
    ax.text(0.6875, 0.755, "ABACUS SCF", transform=ax.transAxes, ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEXT)
    rounded_box(ax, (0.595, 0.535), 0.070, 0.105, facecolor="white", edgecolor=ORACLE, radius=0.008)
    rounded_box(ax, (0.595, 0.360), 0.070, 0.105, facecolor="white", edgecolor=RHO, radius=0.008)
    ax.text(0.630, 0.587, "SAD", transform=ax.transAxes, ha="center", va="center", fontsize=6.7, fontweight="bold", color=ORACLE)
    ax.text(0.630, 0.412, "AI state", transform=ax.transAxes, ha="center", va="center", fontsize=6.7, fontweight="bold", color=RHO)
    rounded_box(ax, (0.700, 0.400), 0.076, 0.190, facecolor="#EEF1F3", edgecolor="#7C8791", linewidth=1.0, radius=0.010, zorder=2)
    ax.text(0.738, 0.527, "SCF", transform=ax.transAxes, ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT)
    ax.text(0.738, 0.463, r"$s_{t+1}=F(s_t)$", transform=ax.transAxes, ha="center", va="center", fontsize=6.2, color=MUTED)
    ax.text(0.738, 0.425, "to convergence", transform=ax.transAxes, ha="center", va="center", fontsize=5.7, color=MUTED)
    for y in (0.587, 0.412):
        ax.add_patch(FancyArrowPatch((0.665, y), (0.700, 0.495), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color=ARROW, zorder=6))
    ax.text(0.6875, 0.295, "matched SAD / AI runs", transform=ax.transAxes, ha="center", va="center", fontsize=6.0, color=TEXT)
    ax.text(0.6875, 0.230, "fixed solver settings", transform=ax.transAxes, ha="center", va="center", fontsize=6.0, fontweight="bold", color=MUTED)
    ax.text(0.6875, 0.170, r"oracle controls  |  $\rho$ / $D$ / $H$", transform=ax.transAxes, ha="center", va="center", fontsize=5.7, color=MUTED)

    # Stage 4: the shared downstream metrics answer the paper's question.
    ax.text(0.910, 0.755, "Paired outcomes", transform=ax.transAxes, ha="center", va="center", fontsize=6.4, fontweight="bold", color=TEXT)
    metrics = [
        (0.620, "Convergence", "all attempts"),
        (0.490, r"$R_I=I_{AI}/I_{SAD}$", "iterations"),
        (0.360, r"$S_T=T_{SAD}/T_{AI}$", "loop time"),
    ]
    for y, metric, detail in metrics:
        ax.add_patch(Circle((0.858, y), 0.012, transform=ax.transAxes, facecolor="#FFFFFF", edgecolor=TEXT, linewidth=0.8))
        ax.text(0.880, y + 0.015, metric, transform=ax.transAxes, ha="left", va="center", fontsize=6.2, fontweight="bold", color=TEXT)
        ax.text(0.880, y - 0.025, detail, transform=ax.transAxes, ha="left", va="center", fontsize=5.5, color=MUTED)
    rounded_box(ax, (0.853, 0.165), 0.114, 0.105, facecolor=GOOD, edgecolor="#77A985", radius=0.008, zorder=2)
    ax.text(0.910, 0.218, "SCF utility", transform=ax.transAxes, ha="center", va="center", fontsize=6.3, fontweight="bold", color="#2E6F43")
    ax.text(0.910, 0.184, "not error alone", transform=ax.transAxes, ha="center", va="center", fontsize=5.7, color="#2E6F43")

    connector(ax, 0.222, 0.252)
    connector(ax, 0.542, 0.572)
    connector(ax, 0.802, 0.832)

    save_figure(fig, "fig_paper_overview")
    plt.close(fig)


def make_hcd_coverage() -> None:
    """Show rhoHD-43K cell-size, composition, and element coverage."""
    data = pd.read_csv(HERE / "data" / "hcd_structure_distribution.csv")
    test_ids = set((HERE / "data" / "test1999.ids").read_text().split())
    test = data[data["material_id"].isin(test_ids)].copy()

    fig = plt.figure(figsize=(7.0, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.82, 1.56], wspace=0.30)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    corpus_color = "#B8C2CC"
    test_color = "#355F7D"

    # Panel a: explicit atom-count intervals make the long tail auditable.
    atom_bins = [0, 4, 8, 16, 32, 64, 96, 160, np.inf]
    atom_labels = ["1-4", "5-8", "9-16", "17-32", "33-64", "65-96", "97-160", ">160"]
    full_bins = pd.cut(data["natoms"], bins=atom_bins, labels=atom_labels).value_counts(normalize=True, sort=False) * 100
    test_bins = pd.cut(test["natoms"], bins=atom_bins, labels=atom_labels).value_counts(normalize=True, sort=False) * 100
    xpos = np.arange(len(atom_labels))
    ax0.bar(xpos, full_bins, width=0.72, color=corpus_color, edgecolor="white",
            linewidth=0.45, label="Full", zorder=1)
    ax0.plot(xpos, test_bins, color=test_color, marker="o", markersize=2.7,
             markerfacecolor="white", markeredgewidth=0.8, linewidth=1.25,
             label="Frozen test set", zorder=3)
    ax0.set_xticks(xpos)
    ax0.set_xticklabels(atom_labels, rotation=28, ha="right", rotation_mode="anchor", fontsize=5.2)
    ax0.set_ylabel("Structures (%)")
    ax0.set_ylim(0, max(full_bins.max(), test_bins.max()) * 1.23)
    ax0.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=corpus_color, edgecolor="none", label="Full"),
            Line2D(
                [0],
                [0],
                color=test_color,
                marker="o",
                markersize=3.0,
                markerfacecolor="white",
                markeredgewidth=0.8,
                linewidth=1.25,
                label="Test",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        handlelength=1.2,
        handletextpad=0.45,
        labelspacing=0.22,
        borderaxespad=0,
        fontsize=5.8,
    )

    # Panel b: chemical complexity in the full and frozen subsets.
    species = np.arange(1, 8)
    full_pct = data["n_elements"].value_counts(normalize=True).reindex(species, fill_value=0) * 100
    test_pct = test["n_elements"].value_counts(normalize=True).reindex(species, fill_value=0) * 100
    width = 0.34
    ax1.bar(species - width / 2, full_pct, width=width, color=corpus_color,
            edgecolor="white", linewidth=0.45, label="Full", zorder=2)
    ax1.bar(species + width / 2, test_pct, width=width, color=test_color,
            edgecolor="white", linewidth=0.45, label="Frozen test set", zorder=3)
    ax1.set_xticks(species)
    ax1.set_ylabel("Structures (%)")
    ax1.set_ylim(0, max(full_pct.max(), test_pct.max()) * 1.18)

    # Panel c: compact main-group periodic table, colored by structure count.
    element_position = {
        "H": (1, 1), "He": (1, 18),
        "Li": (2, 1), "Be": (2, 2), "B": (2, 13), "C": (2, 14), "N": (2, 15), "O": (2, 16), "F": (2, 17), "Ne": (2, 18),
        "Na": (3, 1), "Mg": (3, 2), "Al": (3, 13), "Si": (3, 14), "P": (3, 15), "S": (3, 16), "Cl": (3, 17), "Ar": (3, 18),
        "K": (4, 1), "Ca": (4, 2), "Sc": (4, 3), "Ti": (4, 4), "V": (4, 5), "Cr": (4, 6), "Mn": (4, 7), "Fe": (4, 8), "Co": (4, 9), "Ni": (4, 10), "Cu": (4, 11), "Zn": (4, 12), "Ga": (4, 13), "Ge": (4, 14), "As": (4, 15), "Se": (4, 16), "Br": (4, 17), "Kr": (4, 18),
        "Rb": (5, 1), "Sr": (5, 2), "Y": (5, 3), "Zr": (5, 4), "Nb": (5, 5), "Mo": (5, 6), "Tc": (5, 7), "Ru": (5, 8), "Rh": (5, 9), "Pd": (5, 10), "Ag": (5, 11), "Cd": (5, 12), "In": (5, 13), "Sn": (5, 14), "Sb": (5, 15), "Te": (5, 16), "I": (5, 17), "Xe": (5, 18),
        "Cs": (6, 1), "Ba": (6, 2), "Hf": (6, 4), "Ta": (6, 5), "W": (6, 6), "Re": (6, 7), "Os": (6, 8), "Ir": (6, 9), "Pt": (6, 10), "Au": (6, 11), "Hg": (6, 12), "Tl": (6, 13), "Pb": (6, 14), "Bi": (6, 15), "Po": (6, 16), "At": (6, 17), "Rn": (6, 18),
    }
    counts = {}
    for composition in data["composition_counts"]:
        for item in str(composition).split():
            element, count = item.split(":")
            counts[element] = counts.get(element, 0) + int(count)
    norm = LogNorm(vmin=1, vmax=max(counts.values()))
    cmap = mpl.colormaps["turbo"]
    for element, (period, group) in element_position.items():
        count = counts.get(element, 0)
        face = cmap(norm(count)) if count else "#F0F2F3"
        edge = "#FFFFFF" if count else "#CCD3D8"
        ax2.add_patch(Rectangle((group - 1, 6 - period), 0.92, 0.86, facecolor=face, edgecolor=edge, linewidth=0.45))
        rgb = mpl.colors.to_rgb(face)
        luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        ax2.text(
            group - 0.54,
            6.43 - period,
            element,
            ha="center",
            va="center",
            fontsize=4.7,
            fontweight="bold" if count else "normal",
            color="white" if luminance < 0.56 else TEXT,
        )
    ax2.add_patch(Rectangle((2, 0), 0.92, 0.86, facecolor="#F0F2F3", edgecolor="#CCD3D8", linewidth=0.45))
    ax2.text(2.46, 0.43, "La-Lu", ha="center", va="center", fontsize=3.9, color=MUTED)
    ax2.set_xlim(0, 18)
    ax2.set_ylim(0, 6)
    # A slightly taller cell aspect makes the periodic-table panel occupy the
    # same visual band as the two quantitative panels at final page width.
    ax2.set_aspect(1.25)
    ax2.set_anchor("N")
    ax2.axis("off")
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = ax2.inset_axes([0.12, -0.17, 0.76, 0.075])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(r"Atomic occurrences in $\rho$HD-43K", labelpad=2)
    cbar.set_ticks([1, 10, 100, 1000, 10000, 100000])
    cbar.set_ticklabels(["1", "10", "100", "1k", "10k", "100k"])
    cbar.ax.tick_params(length=2, pad=1, labelsize=5.5)
    cbar.outline.set_linewidth(0.5)

    for label, ax in zip(("a", "b", "c"), (ax0, ax1, ax2)):
        ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    for ax in (ax0, ax1):
        ax.tick_params(direction="out", length=2.8, width=0.65, colors=TEXT)
        ax.spines["left"].set_color(TEXT)
        ax.spines["bottom"].set_color(TEXT)

    ax1.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=corpus_color, edgecolor="none", label="Full"),
            Rectangle((0, 0), 1, 1, facecolor=test_color, edgecolor="none", label="Test"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        ncol=1,
        handlelength=1.2,
        handletextpad=0.45,
        labelspacing=0.22,
        borderaxespad=0,
        fontsize=5.8,
    )
    fig.subplots_adjust(left=0.070, right=0.995, bottom=0.24, top=0.79)
    fig.canvas.draw()
    for ax, xlabel in ((ax0, "Atoms per cell (interval)"), (ax1, "Elements per crystal")):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.055, xlabel, ha="center", va="center", fontsize=7.2, color=TEXT)
    save_figure(fig, "fig_hcd_coverage")
    plt.close(fig)


def make_compact_results() -> None:
    """Summarize interface headroom and the offline/closed-loop mismatch."""
    data = pd.read_csv(HERE / "fig_scf_summary_data.csv")
    data["relative_native_error"] = data["native_error"] / data["reference_error"]

    fig, (ax0, ax1) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.45),
        gridspec_kw={"width_ratios": [0.84, 1.16], "wspace": 0.34},
    )

    # Panel a: per-interface oracle ceiling versus the strongest learned median.
    targets = [r"Charge density $\rho$", r"Density matrix $D$", r"Hamiltonian $H$"]
    y = np.arange(3)[::-1]
    oracle_delta = np.array([15.0, 15.0, 15.0])  # camera-ready: rho oracle via real-space cube (was +13 via binary restart)
    learned_delta = np.array([3.0, 0.0, -1.0])
    learned_name = [r"Charge3Net-$\Delta\rho$", r"HamGNN-$\Delta D$", r"NextHAM-$\Delta H$"]  # camera-ready: cube re-runs
    colors = [RHO, DM, HAM]

    ax0.axvspan(-2.0, 0.0, color=BAD, zorder=0)
    ax0.axvspan(0.0, 16.5, color=GOOD, zorder=0)
    ax0.axvline(0.0, color="#30343B", linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
    for yi, oracle, learned, color, name in zip(y, oracle_delta, learned_delta, colors, learned_name):
        ax0.plot([oracle, learned], [yi, yi], color="#A7AFB8", linewidth=1.6, zorder=2)
        ax0.scatter(oracle, yi, marker="D", s=30, facecolor="white", edgecolor=ORACLE, linewidth=1.0, zorder=4)
        ax0.scatter(learned, yi, marker="o", s=35, facecolor=color, edgecolor="white", linewidth=0.7, zorder=5)
        ax0.annotate(f"+{oracle:.0f}", (oracle, yi), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=5.8, color=ORACLE)
        learned_text = f"{learned:+.0f}" if learned != 0 else "0"
        label_dy = 8 if learned < 0 else -8
        label_va = "bottom" if learned < 0 else "top"
        ax0.annotate(f"{name}\n{learned_text}", (learned, yi), xytext=(4, label_dy), textcoords="offset points", ha="left", va=label_va, fontsize=5.6, color=color, fontweight="bold", linespacing=0.95)
    ax0.set_xlim(-2.0, 16.5)
    ax0.set_ylim(-0.52, 2.52)
    ax0.set_xticks([0, 5, 10, 15])
    ax0.set_yticks(y)
    ax0.set_yticklabels(targets)
    ax0.set_xlabel(r"Median $\Delta I=I_{SAD}-I_{init}$  (higher is better)")
    ax0.text(7.5, 0.97, "faster", transform=ax0.get_xaxis_transform(), ha="center", va="top", fontsize=6.0, color=MUTED)
    ax0.text(-1.0, 0.97, "slower", transform=ax0.get_xaxis_transform(), ha="center", va="top", fontsize=6.0, color=MUTED)
    ax0.legend(
        handles=[
            Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=ORACLE, markersize=4.5, label="oracle"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#7E858E", markeredgecolor="white", markersize=5.0, label="best learned"),
        ],
        loc="lower right",
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.2,
        fontsize=5.8,
    )
    ax0.text(-0.14, 1.03, "a", transform=ax0.transAxes, fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    # Panel b: same-target native accuracy versus downstream SCF behavior.
    ax1.axhspan(-7.0, 0.0, color=BAD, zorder=0)
    ax1.axhspan(0.0, 4.2, color=GOOD, zorder=0)
    ax1.axhline(0.0, color="#30343B", linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
    ax1.axvline(1.0, color="#30343B", linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)

    target_color = {"rho": RHO, "D": DM, "H": HAM}
    marker = {"direct": "o", "residual": "^"}
    label_offset = {
        "ELECTRAFI": (5, -4),
        "Charge3Net": (6, -2),
        "Charge3Net-Drho": (-5, -4),
        "EdenGNN-Drho": (6, -3),
        "HamGNN-D": (-5, -9),
        "HamGNN-DD": (-5, 6),
        "HamGNN-H": (-5, 5),
        "DeepH-E3-H": (-5, -6),
        "NextHAM-DH": (5, 3),
    }
    display_name = {
        "ELECTRAFI": "ELECTRAFI",
        "Charge3Net": "Charge3Net",
        "Charge3Net-Drho": r"Charge3Net-$\Delta\rho$",
        "EdenGNN-Drho": r"EdenGNN-$\Delta\rho$",
        "HamGNN-D": r"HamGNN-$D$",
        "HamGNN-DD": r"HamGNN-$\Delta D$",
        "HamGNN-H": r"HamGNN-$H$",
        "DeepH-E3-H": r"DeepH-E3-$H$",
        "NextHAM-DH": r"NextHAM-$\Delta H$",
    }
    for row in data.itertuples(index=False):
        x = row.relative_native_error
        yy = row.median_delta_i
        color = target_color[row.target]
        ax1.scatter(x, yy, marker=marker[row.formulation], s=38, facecolor=color, edgecolor="white", linewidth=0.7, zorder=4)
        dx, dy = label_offset[row.model]
        ax1.annotate(
            display_name[row.model],
            (x, yy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="bottom" if dy > 0 else "top",
            fontsize=5.6,
            color=color,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.014, 15.5)
    ax1.set_ylim(-7.5, 4.0)
    ax1.set_xticks([0.1, 0.3, 1, 3, 10])
    ax1.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax1.set_yticks([-6, -5, -3, -1, 0, 1, 2, 3])
    ax1.set_xlabel(r"Relative native error $\epsilon_{model}/\epsilon_{reference}$")
    ax1.set_ylabel(r"Median paired $\Delta I$  (higher is better)")
    ax1.text(0.42, 3.62, "native error lower", fontsize=5.7, color=MUTED, ha="center", va="center")
    ax1.text(4.7, 3.62, "native error higher", fontsize=5.7, color=MUTED, ha="center", va="center")
    ax1.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#7E858E", markeredgecolor="white", markersize=5.0, label="direct"),
            Line2D([], [], marker="^", linestyle="none", markerfacecolor="#7E858E", markeredgecolor="white", markersize=5.0, label="residual"),
        ],
        loc="lower left",
        ncol=2,
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.25,
        fontsize=5.8,
    )
    ax1.text(-0.12, 1.03, "b", transform=ax1.transAxes, fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    for ax in (ax0, ax1):
        ax.tick_params(direction="out", length=3.0, width=0.7, colors=TEXT)
        ax.spines["left"].set_color(TEXT)
        ax.spines["bottom"].set_color(TEXT)

    fig.subplots_adjust(left=0.105, right=0.992, bottom=0.24, top=0.91)
    save_figure(fig, "fig_scf_closed_loop_compact")
    plt.close(fig)


if __name__ == "__main__":
    # Figure 4 (closed-loop summary). Figure 3 (coverage) is make_fig_hcd_coverage.py;
    # make_overview() and make_hcd_coverage() are the superseded submission-version drafts.
    make_compact_results()
