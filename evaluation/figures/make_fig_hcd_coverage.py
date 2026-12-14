#!/usr/bin/env python3
"""Dataset-coverage figure (Figure 3 of the camera-ready paper).

Inputs: data/hcd_structure_distribution.csv (one row per rhoHD-43K structure) and
data/test1999.ids (the frozen closed-loop test set). The default palette,
blue_dusty_red, is the one used in the paper; the others are alternatives.
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
# Shared with fig_scf_four_views_v3 / fig_framework_v3.
DARK = "#30343B"
MUTED = "#68717C"
LINE = "#A7AFB8"
SOFT = "#F2F4F6"
BLUE = "#2E70B8"
BLUE_LIGHT = "#B8D2EC"
PURPLE = "#7551B3"
PURPLE_DARK = "#43286F"
PURPLE_LIGHT = "#F1ECF9"

PALETTES = {
    # Current paper version, retained as the default for reproducibility.
    "blue_purple": {
        "full": BLUE_LIGHT,
        "test": PURPLE,
        "heat": [PURPLE_LIGHT, "#D8C9EA", "#AF94D0", PURPLE, PURPLE_DARK],
    },
    # Neutral context + a purple accent: smallest perceived color jump.
    "grey_purple": {
        "full": "#CDD2D8",
        "test": PURPLE,
        "heat": [PURPLE_LIGHT, "#D8C9EA", "#AF94D0", PURPLE, PURPLE_DARK],
    },
    # One hue family, with luminance carrying the Full/Test distinction.
    "purple_mono": {
        "full": "#D9CFE8",
        "test": PURPLE,
        "heat": [PURPLE_LIGHT, "#D8C9EA", "#AF94D0", PURPLE, PURPLE_DARK],
    },
    # A calmer, data-centric alternative using the blue family of Figures 1--2.
    "blue_mono": {
        "full": "#C6D9EC",
        "test": BLUE,
        "heat": ["#EDF4FB", "#C8DCF0", "#8DB5DD", BLUE, "#174875"],
    },
    # Blue analytical marks plus a restrained warm endpoint for high counts.
    "blue_dusty_red": {
        "full": "#C6D9EC",
        "test": BLUE,
        "heat": ["#EEF3F6", "#CBD8DE", "#B8BFC1", "#B48783", "#835653"],
    },
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Liberation Sans",
            "Arial",
            "Helvetica",
            "DejaVu Sans",
            "sans-serif",
        ],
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


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{suffix}"),
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
        )
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--palette", choices=PALETTES, default="blue_dusty_red")
    parser.add_argument("--stem", default="fig_hcd_coverage")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    palette = PALETTES[args.palette]
    full_color = palette["full"]
    test_color = palette["test"]
    stem = HERE / args.stem

    data = pd.read_csv(HERE / "data/hcd_structure_distribution.csv")
    test_ids = set((HERE / "data/test1999.ids").read_text().split())
    test = data[data["material_id"].isin(test_ids)].copy()
    if data.empty or test.empty:
        raise RuntimeError("coverage inputs are empty")

    fig = plt.figure(figsize=(7.0, 2.15))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.82, 1.56], wspace=0.30)
    ax0 = fig.add_subplot(grid[0, 0])
    ax1 = fig.add_subplot(grid[0, 1])
    ax2 = fig.add_subplot(grid[0, 2])

    # (a) Cell-size coverage. Bins and values are unchanged from the source.
    atom_bins = [0, 4, 8, 16, 32, 64, 96, 160, np.inf]
    atom_labels = ["1-4", "5-8", "9-16", "17-32", "33-64", "65-96", "97-160", ">160"]
    full_bins = (
        pd.cut(data["natoms"], bins=atom_bins, labels=atom_labels)
        .value_counts(normalize=True, sort=False)
        * 100
    )
    test_bins = (
        pd.cut(test["natoms"], bins=atom_bins, labels=atom_labels)
        .value_counts(normalize=True, sort=False)
        * 100
    )
    xpos = np.arange(len(atom_labels))
    ax0.bar(
        xpos,
        full_bins,
        width=0.72,
        color=full_color,
        edgecolor="white",
        linewidth=0.45,
        zorder=1,
    )
    ax0.plot(
        xpos,
        test_bins,
        color=test_color,
        marker="o",
        markersize=2.8,
        markerfacecolor="white",
        markeredgecolor=test_color,
        markeredgewidth=0.8,
        linewidth=1.3,
        zorder=3,
    )
    ax0.set_xticks(xpos)
    ax0.set_xticklabels(
        atom_labels,
        rotation=28,
        ha="right",
        rotation_mode="anchor",
        fontsize=5.2,
    )
    ax0.set_ylabel("Structures (%)")
    ax0.set_ylim(0, max(full_bins.max(), test_bins.max()) * 1.23)
    ax0.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=full_color, edgecolor="none", label="Full"),
            Line2D(
                [0],
                [0],
                color=test_color,
                marker="o",
                markersize=3.0,
                markerfacecolor="white",
                markeredgecolor=test_color,
                markeredgewidth=0.8,
                linewidth=1.3,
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

    # (b) Chemical-complexity coverage. Values are unchanged from the source.
    species = np.arange(1, 8)
    full_pct = data["n_elements"].value_counts(normalize=True).reindex(species, fill_value=0) * 100
    test_pct = test["n_elements"].value_counts(normalize=True).reindex(species, fill_value=0) * 100
    width = 0.34
    ax1.bar(
        species - width / 2,
        full_pct,
        width=width,
        color=full_color,
        edgecolor="white",
        linewidth=0.45,
        zorder=2,
    )
    ax1.bar(
        species + width / 2,
        test_pct,
        width=width,
        color=test_color,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    ax1.set_xticks(species)
    ax1.set_ylabel("Structures (%)")
    ax1.set_ylim(0, max(full_pct.max(), test_pct.max()) * 1.18)
    ax1.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=full_color, edgecolor="none", label="Full"),
            Rectangle((0, 0), 1, 1, facecolor=test_color, edgecolor="none", label="Test"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        handlelength=1.2,
        handletextpad=0.45,
        labelspacing=0.22,
        borderaxespad=0,
        fontsize=5.8,
    )

    # (c) The source periodic-table geometry with a paper-matched log palette.
    element_position = {
        "H": (1, 1), "He": (1, 18),
        "Li": (2, 1), "Be": (2, 2), "B": (2, 13), "C": (2, 14), "N": (2, 15), "O": (2, 16), "F": (2, 17), "Ne": (2, 18),
        "Na": (3, 1), "Mg": (3, 2), "Al": (3, 13), "Si": (3, 14), "P": (3, 15), "S": (3, 16), "Cl": (3, 17), "Ar": (3, 18),
        "K": (4, 1), "Ca": (4, 2), "Sc": (4, 3), "Ti": (4, 4), "V": (4, 5), "Cr": (4, 6), "Mn": (4, 7), "Fe": (4, 8), "Co": (4, 9), "Ni": (4, 10), "Cu": (4, 11), "Zn": (4, 12), "Ga": (4, 13), "Ge": (4, 14), "As": (4, 15), "Se": (4, 16), "Br": (4, 17), "Kr": (4, 18),
        "Rb": (5, 1), "Sr": (5, 2), "Y": (5, 3), "Zr": (5, 4), "Nb": (5, 5), "Mo": (5, 6), "Tc": (5, 7), "Ru": (5, 8), "Rh": (5, 9), "Pd": (5, 10), "Ag": (5, 11), "Cd": (5, 12), "In": (5, 13), "Sn": (5, 14), "Sb": (5, 15), "Te": (5, 16), "I": (5, 17), "Xe": (5, 18),
        "Cs": (6, 1), "Ba": (6, 2), "Hf": (6, 4), "Ta": (6, 5), "W": (6, 6), "Re": (6, 7), "Os": (6, 8), "Ir": (6, 9), "Pt": (6, 10), "Au": (6, 11), "Hg": (6, 12), "Tl": (6, 13), "Pb": (6, 14), "Bi": (6, 15), "Po": (6, 16), "At": (6, 17), "Rn": (6, 18),
    }
    counts: dict[str, int] = {}
    for composition in data["composition_counts"]:
        for item in str(composition).split():
            element, count = item.split(":")
            counts[element] = counts.get(element, 0) + int(count)
    norm = LogNorm(vmin=1, vmax=max(counts.values()))
    cmap = LinearSegmentedColormap.from_list(
        "coverage_heat",
        palette["heat"],
    )
    for element, (period, group) in element_position.items():
        count = counts.get(element, 0)
        face = cmap(norm(count)) if count else SOFT
        edge = "#FFFFFF" if count else LINE
        ax2.add_patch(
            Rectangle(
                (group - 1, 6 - period),
                0.92,
                0.86,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.45,
            )
        )
        red, green, blue = mpl.colors.to_rgb(face)
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ax2.text(
            group - 0.54,
            6.43 - period,
            element,
            ha="center",
            va="center",
            fontsize=4.7,
            fontweight="bold" if count else "normal",
            color="white" if luminance < 0.53 else DARK,
        )
    ax2.add_patch(
        Rectangle((2, 0), 0.92, 0.86, facecolor=SOFT, edgecolor=LINE, linewidth=0.45)
    )
    ax2.text(2.46, 0.43, "La-Lu", ha="center", va="center", fontsize=3.9, color=MUTED)
    ax2.set_xlim(0, 18)
    ax2.set_ylim(0, 6)
    ax2.set_aspect(1.25)
    ax2.set_anchor("N")
    ax2.axis("off")

    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    color_ax = ax2.inset_axes([0.12, -0.17, 0.76, 0.075])
    colorbar = fig.colorbar(scalar, cax=color_ax, orientation="horizontal")
    colorbar.set_label(r"Atomic occurrences in $\rho$HD-43K", labelpad=2)
    colorbar.set_ticks([1, 10, 100, 1000, 10000, 100000])
    colorbar.set_ticklabels(["1", "10", "100", "1k", "10k", "100k"])
    colorbar.ax.tick_params(length=2, pad=1, labelsize=5.5, colors=DARK)
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor(LINE)

    for label, axis in zip(("a", "b", "c"), (ax0, ax1, ax2)):
        axis.text(
            -0.12,
            1.04,
            label,
            transform=axis.transAxes,
            fontsize=8.5,
            fontweight="bold",
            color=DARK,
            ha="left",
            va="bottom",
        )
    for axis in (ax0, ax1):
        axis.tick_params(direction="out", length=2.8, width=0.65, colors=DARK)
        axis.spines["left"].set_color(DARK)
        axis.spines["bottom"].set_color(DARK)

    fig.subplots_adjust(left=0.070, right=0.995, bottom=0.24, top=0.79)
    fig.canvas.draw()
    for axis, xlabel in (
        (ax0, "Atoms per cell (interval)"),
        (ax1, "Elements per crystal"),
    ):
        box = axis.get_position()
        fig.text(
            (box.x0 + box.x1) / 2,
            0.055,
            xlabel,
            ha="center",
            va="center",
            fontsize=7.2,
            color=DARK,
        )

    save_figure(fig, stem)
    plt.close(fig)
    print(
        f"full={len(data)} test={len(test)} palette={args.palette} "
        f"output={stem.with_suffix('.pdf')}"
    )


if __name__ == "__main__":
    main()
