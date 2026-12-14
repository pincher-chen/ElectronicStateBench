#!/usr/bin/env python3
"""Figure 1 of the camera-ready paper: one ground state, three views (rho, D, H) and where a learned initial state enters the SCF loop.

Drawn at printed size (one AAAI column, 237.6 x 210.2 pt), so font sizes are the sizes the reader sees.
Colors match Figures 2-4: rho blue, D green, H orange.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
BLUE, BLUE_BG = "#2A6FBB", "#EAF2FB"
GREEN, GREEN_BG = "#2E8B57", "#EAF6EF"
ORANGE, ORANGE_BG = "#DD7A08", "#FFF1E2"
DARK, MID, GREY = "#30343B", "#5F6670", "#8A929B"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

W, H = 237.6 / 72, 210.24 / 72
BW, BH = 1.30, 0.54          # node box
RHO = (W / 2, 2.17)
DM = (0.70, 0.80)
HAM = (W - 0.70, 0.80)


def density_icon(ax, cx, cy, c):
    for dx, dy, r, a in ((-0.03, -0.02, 0.105, 0.13), (-0.03, -0.02, 0.07, 0.26), (-0.03, -0.02, 0.038, 0.55),
                         (0.065, 0.06, 0.055, 0.20), (0.065, 0.06, 0.028, 0.45)):
        ax.add_patch(Circle((cx + dx, cy + dy), r, facecolor=mpl.colors.to_rgba(c, a), edgecolor="none", zorder=6))


def matrix_icon(ax, cx, cy, c, sparse):
    cell = 0.052
    x0, y0 = cx - 2 * cell, cy - 2 * cell
    for i in range(4):
        for j in range(4):
            on = not sparse or abs(i - j) <= 1
            a = 0.85 if on and (i + j) % 3 == 0 else (0.35 if on else 0.06)
            ax.add_patch(Rectangle((x0 + cell * j, y0 + cell * (3 - i)), cell * 0.84, cell * 0.84,
                                   facecolor=mpl.colors.to_rgba(c, a), edgecolor="white", linewidth=0.3, zorder=7))


def node(ax, xy, c, bg, sym, name, rule, icon):
    cx, cy = xy
    ax.add_patch(FancyBboxPatch((cx - BW / 2, cy - BH / 2), BW, BH,
                                boxstyle="round,pad=0.0,rounding_size=0.09",
                                linewidth=1.2, edgecolor=c, facecolor=bg, zorder=4))
    ax.text(cx - BW / 2 + 0.19, cy, sym, color=c, fontsize=17, fontweight="bold", ha="center", va="center", zorder=8)
    ax.text(cx - BW / 2 + 0.40, cy + 0.10, name, color=c, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=8)
    ax.text(cx - BW / 2 + 0.40, cy - 0.12, rule, color=DARK, fontsize=6.6, ha="left", va="center", zorder=8)


def arrow(ax, p0, p1, c, rad=0.0, dashed=False, lw=1.4, ms=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=c,
                                 linestyle=(0, (2.2, 1.6)) if dashed else "solid",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=3))


def badge(ax, xy, n, c):
    ax.add_patch(Circle(xy, 0.085, facecolor=c, edgecolor="white", linewidth=0.8, zorder=9))
    ax.text(*xy, str(n), color="white", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=10)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

    node(ax, RHO, BLUE, BLUE_BG, r"$\rho$", "Charge density", r"$\int\!\rho\,d\mathbf{r}=N_e,\ \ \rho\geq 0$",
         lambda a, x, y: density_icon(a, x, y, BLUE))
    node(ax, DM, GREEN, GREEN_BG, r"$D$", "Density matrix", r"$\mathrm{Tr}(DS)=N_e$",
         lambda a, x, y: matrix_icon(a, x, y, GREEN, sparse=False))
    node(ax, HAM, ORANGE, ORANGE_BG, r"$H$", "Hamiltonian", r"$HC=SC\varepsilon$",
         lambda a, x, y: matrix_icon(a, x, y, ORANGE, sparse=True))

    # SCF loop: rho -> H -> D -> rho
    arrow(ax, (RHO[0] + 0.48, RHO[1] - BH / 2), (HAM[0] - 0.02, HAM[1] + BH / 2), BLUE, rad=-0.32)
    arrow(ax, (HAM[0] - 0.30, HAM[1] - BH / 2), (DM[0] + 0.30, DM[1] - BH / 2), ORANGE, rad=-0.42)
    arrow(ax, (DM[0] + 0.02, DM[1] + BH / 2), (RHO[0] - 0.48, RHO[1] - BH / 2), GREEN, rad=-0.32)
    badge(ax, (3.10, 1.66), 1, BLUE)
    ax.text(3.22, 1.50, r"build $H[\rho]$", color=BLUE, fontsize=7.0, ha="right", va="top")
    badge(ax, (W / 2, 0.235), 2, ORANGE)
    ax.text(W / 2, 0.11, "diagonalize", color=ORANGE, fontsize=7.0, ha="center", va="top")
    badge(ax, (0.20, 1.66), 3, GREEN)
    ax.text(0.06, 1.50, r"$\rho(\mathbf{r})=$" "\n" r"$\sum D_{\mu\nu}\phi_\mu\phi_\nu$", color=GREEN, fontsize=7.0, ha="left", va="top", linespacing=1.25)

    # centre
    cx, cy = W / 2, 1.62
    ax.add_patch(Arc((cx, cy + 0.02), 0.26, 0.26, theta1=40, theta2=330, color=GREY, linewidth=1.6, zorder=5))
    t = np.deg2rad(40)
    ax.add_patch(FancyArrowPatch((cx + 0.13 * np.cos(t) - 0.03, cy + 0.02 + 0.13 * np.sin(t) + 0.03),
                                 (cx + 0.13 * np.cos(t), cy + 0.02 + 0.13 * np.sin(t)),
                                 arrowstyle="-|>", mutation_scale=7, color=GREY, linewidth=1.6, zorder=5))
    ax.text(cx, cy - 0.24, "SCF loop", color=DARK, fontsize=10, fontweight="bold", ha="center", va="center")
    ax.text(cx, cy - 0.42, "iterate to self-consistency", color=MID, fontsize=6.8, ha="center", va="center")

    # learned initial states: one style for all three entry points
    arrow(ax, (RHO[0], H - 0.12), (RHO[0], RHO[1] + BH / 2), BLUE, dashed=True, lw=1.2, ms=7)
    ax.text(RHO[0] + 0.07, H - 0.19, r"$\rho^{0}$", color=BLUE, fontsize=8.0, ha="left", va="center")
    arrow(ax, (DM[0] - 0.40, 0.10), (DM[0] - 0.40, DM[1] - BH / 2), GREEN, dashed=True, lw=1.2, ms=7)
    ax.text(DM[0] - 0.33, 0.20, r"$D^{0}$", color=GREEN, fontsize=8.0, ha="left", va="center")
    arrow(ax, (HAM[0] + 0.40, 0.10), (HAM[0] + 0.40, HAM[1] - BH / 2), ORANGE, dashed=True, lw=1.2, ms=7)
    ax.text(HAM[0] + 0.33, 0.20, r"$H^{0}$", color=ORANGE, fontsize=8.0, ha="right", va="center")
    # key
    arrow(ax, (0.06, H - 0.14), (0.30, H - 0.14), MID, dashed=True, lw=1.0, ms=6)
    ax.text(0.35, H - 0.14, "learned\ninitial state", color=MID, fontsize=6.6, ha="left", va="center", linespacing=0.95)

    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig1_ground_state_views.{ext}", dpi=300)


if __name__ == "__main__":
    main()
