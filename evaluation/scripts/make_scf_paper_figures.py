#!/usr/bin/env python3
"""Generate publication figures for the closed-loop SCF benchmark."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import NullFormatter
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
DETAILS = ROOT / "paper/artifacts/table4_details_remote_20260717_rerun.csv"
FIGURE_DIR = ROOT / "paper/latex_aaai_2026/AnonymousSubmission/LaTeX/figures"
ARTIFACT_DIR = ROOT / "paper/artifacts"

COLORS = {
    "oracle": "#6B6B6B",
    "direct_primary": "#0F4D92",
    "direct_secondary": "#42949E",
    "residual_primary": "#B64342",
    "residual_secondary": "#D98C86",
    "reference": "#303030",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.0,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.6,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 5.8,
        "legend.frameon": False,
        "lines.linewidth": 1.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.02)


def strict_pairs(details: pd.DataFrame, case: str) -> pd.DataFrame:
    rows = details.loc[
        (details["case"] == case)
        & details["model_converged"]
        & details["reference_converged"]
        & details["model_loops"].notna()
        & details["reference_loops"].notna()
        & (details["reference_loops"] > 0)
    ].copy()
    rows["achieved_ratio"] = rows["model_loops"] / rows["reference_loops"]
    return rows


def add_panel_label(
    ax: mpl.axes.Axes, label: str, x: float = -0.16, y: float = 1.05
) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
    )


def make_figure2(details: pd.DataFrame) -> pd.DataFrame:
    panels = [
        (
            r"Charge density $\rho$",
            [
                ("oracle_density", "Oracle", COLORS["oracle"], ":"),
                ("electrafi_rho_direct", "ELECTRAFI", COLORS["direct_secondary"], "-"),
                ("charge3net_tcd", "Charge3Net", COLORS["direct_primary"], "-"),
                ("charge3net_dcd", r"Charge3Net-$\Delta\rho$", COLORS["residual_primary"], "--"),
                ("edengnn_dcd", r"EdenGNN-$\Delta\rho$", COLORS["residual_secondary"], "--"),
            ],
        ),
        (
            r"Density matrix $D$",
            [
                ("oracle_dm", "Oracle", COLORS["oracle"], ":"),
                ("hamgnn_dm_direct", "HamGNN", COLORS["direct_primary"], "-"),
                ("hamgnn_dm_delta_updated", r"HamGNN-$\Delta D$", COLORS["residual_primary"], "--"),
            ],
        ),
        (
            r"Hamiltonian $H$",
            [
                ("oracle_h", "Oracle", COLORS["oracle"], ":"),
                ("hamgnn_h_direct", "HamGNN", COLORS["direct_primary"], "-"),
                ("nextham_h_delta", r"NextHAM-$\Delta H$", COLORS["residual_primary"], "--"),
            ],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.72), sharex=True, sharey=True)
    source_rows = []
    x_ticks = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
    x_labels = ["1/16", "1/8", "1/4", "1/2", "1", "2", "4"]

    for panel_index, (title, series) in enumerate(panels):
        ax = axes[panel_index]
        ax.axvspan(1 / 32, 1, color="#EAF4EB", alpha=0.75, zorder=0)
        ax.axvspan(1, 4.2, color="#FAECEB", alpha=0.70, zorder=0)
        ax.axvline(1.0, color=COLORS["reference"], linestyle=(0, (2, 2)), linewidth=0.85, zorder=2)

        for case, label, color, linestyle in series:
            rows = strict_pairs(details, case)
            values = np.sort(rows["achieved_ratio"].to_numpy(float))
            cumulative = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, cumulative, where="post", label=label, color=color,
                    linestyle=linestyle, linewidth=1.45, solid_capstyle="round")
            source_rows.extend(
                {
                    "panel": title,
                    "case": case,
                    "material_id": material_id,
                    "achieved_ratio": ratio,
                }
                for material_id, ratio in zip(rows["material_id"], rows["achieved_ratio"])
            )

        ax.set_xscale("log", base=2)
        ax.set_xlim(1 / 32, 4.2)
        ax.set_ylim(0, 1.005)
        ax.set_xticks(x_ticks, labels=x_labels)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, pad=5.0, fontweight="bold")
        ax.text(0.02, 0.88, rf"$n={len(strict_pairs(details, series[0][0])):,}$ pairs",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color="#4A4F55")
        ax.set_xlabel(r"Achieved ratio $I_{\mathrm{init}}/I_{\mathrm{SAD}}$")
        legend_columns = 3 if panel_index == 0 else len(series)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.27),
            ncol=legend_columns,
            handlelength=2.5,
            columnspacing=0.9,
            handletextpad=0.45,
            borderaxespad=0,
            labelspacing=0.25,
        )
        ax.tick_params(direction="out")
        add_panel_label(ax, chr(ord("a") + panel_index), x=-0.01, y=1.13)

    axes[0].set_ylabel("Empirical cumulative probability")
    axes[0].text(0.16, 0.965, "faster", transform=axes[0].transAxes, color="#367348", va="top")
    axes[0].text(0.80, 0.965, "slower", transform=axes[0].transAxes, color="#9B3B3B", va="top")
    fig.subplots_adjust(left=0.072, right=0.995, bottom=0.31, top=0.84, wspace=0.12)
    save_figure(fig, FIGURE_DIR / "fig_scf_achieved_ratio_ecdf_nature")
    plt.close(fig)
    return pd.DataFrame(source_rows)


def parse_electrafi_errors() -> pd.DataFrame:
    directory = (
        ROOT
        / "runs/eval/electrafi_hcd_full_epoch028_pred_chgcar_test1999_1gpu/pred_dens/test"
    )
    pattern = re.compile(r"^(agm\d+)_.*_([0-9]+(?:\.[0-9]+)?)_test_\d+\.CHGCAR$")
    rows = []
    for path in directory.glob("*.CHGCAR"):
        match = pattern.match(path.name)
        if match:
            rows.append({"material_id": match.group(1), "native_error": float(match.group(2))})
    if len(rows) != 1999:
        raise RuntimeError(f"Expected 1999 ELECTRAFI errors, parsed {len(rows)}")
    return pd.DataFrame(rows)


def load_error_csv(relative_path: str) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / relative_path)
    error_column = "nmae" if "nmae" in frame.columns else "mae"
    return frame[["material_id", error_column]].rename(columns={error_column: "native_error"})


def make_figure3(details: pd.DataFrame) -> pd.DataFrame:
    sad = load_error_csv("runs/eval/one_step_charge_test1999_native/per_sample_nmae.csv").rename(
        columns={"native_error": "sad_error"}
    )
    models = [
        ("electrafi_rho_direct", "ELECTRAFI", "direct", parse_electrafi_errors()),
        (
            "charge3net_tcd",
            "Charge3Net",
            "direct",
            load_error_csv("runs/eval/charge3net_tcd_direct_test1999_native/per_sample_nmae.csv"),
        ),
        (
            "charge3net_dcd",
            r"Charge3Net-$\Delta\rho$",
            "residual",
            load_error_csv("runs/eval/charge3net_dcd_test1999_native/per_sample_nmae.csv"),
        ),
        (
            "edengnn_dcd",
            r"EdenGNN-$\Delta\rho$",
            "residual",
            load_error_csv("runs/eval/edengnn_dcd_test1999_native/per_sample_nmae.csv"),
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.15), sharex=True, sharey=True)
    density_cmap = LinearSegmentedColormap.from_list(
        "paper_density", ["#EEF2F7", "#A9C2DD", "#3775BA", "#0A315C"]
    )
    source_frames = []
    last_hexbin = None

    for panel_index, (case, title, objective, errors) in enumerate(models):
        ax = axes.flat[panel_index]
        rows = strict_pairs(details, case)[["material_id", "achieved_ratio"]]
        rows = rows.merge(errors, on="material_id", validate="one_to_one").merge(
            sad, on="material_id", validate="one_to_one"
        )
        rows["relative_native_error"] = rows["native_error"] / rows["sad_error"]
        rows["case"] = case
        rows["objective"] = objective
        source_frames.append(rows)

        ax.axvspan(0.025, 1, color="#EAF4EB", alpha=0.55, zorder=0)
        ax.axhspan(1, 4.2, color="#FAECEB", alpha=0.45, zorder=0)
        last_hexbin = ax.hexbin(
            rows["relative_native_error"],
            rows["achieved_ratio"],
            xscale="log",
            yscale="log",
            gridsize=38,
            mincnt=1,
            cmap=density_cmap,
            norm=LogNorm(vmin=1, vmax=40),
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        ax.axvline(1, color=COLORS["reference"], linestyle=(0, (2, 2)), linewidth=0.8, zorder=3)
        ax.axhline(1, color=COLORS["reference"], linestyle=(0, (2, 2)), linewidth=0.8, zorder=3)
        ax.plot(
            np.median(rows["relative_native_error"]),
            np.median(rows["achieved_ratio"]),
            marker="D",
            markersize=4.2,
            markerfacecolor="#FFD166",
            markeredgecolor="#222222",
            markeredgewidth=0.6,
            zorder=4,
        )

        rho = spearmanr(rows["relative_native_error"], rows["achieved_ratio"]).statistic
        faster = 100 * (rows["achieved_ratio"] < 1).mean()
        ax.text(
            0.04,
            0.95,
            rf"$n={len(rows):,}$   $r_s={rho:.2f}$   faster={faster:.1f}%",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
            zorder=5,
        )
        ax.set_title(title, pad=4.5, fontweight="bold")
        ax.set_xlim(0.025, 5.0)
        ax.set_ylim(0.45, 4.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], labels=["0.03", "0.1", "0.3", "1", "3"])
        ax.set_yticks([0.5, 1, 2, 4], labels=["0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", length=0)
        add_panel_label(ax, chr(ord("a") + panel_index))

    for ax in axes[-1, :]:
        ax.set_xlabel(r"Relative native error $\epsilon_{\mathrm{model}}/\epsilon_{\mathrm{SAD}}$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Achieved ratio $I_{\mathrm{init}}/I_{\mathrm{SAD}}$")

    axes[0, 0].text(0.05, 0.08, "offline better / SCF faster", transform=axes[0, 0].transAxes, color="#367348")
    axes[0, 0].text(0.05, 0.78, "offline better / SCF slower", transform=axes[0, 0].transAxes, color="#9B3B3B")
    cbar_axis = fig.add_axes([0.24, 0.035, 0.52, 0.018])
    cbar = fig.colorbar(last_hexbin, cax=cbar_axis, orientation="horizontal")
    cbar.set_label("Samples per hexagon", fontsize=6.8, labelpad=2.0)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.0, width=0.6, length=2.5, pad=1.5)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.94, hspace=0.27, wspace=0.15)
    save_figure(fig, FIGURE_DIR / "fig_native_error_vs_scf")
    plt.close(fig)
    return pd.concat(source_frames, ignore_index=True)


def make_combined_figure(details: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ecdf_panels = [
        (
            r"Charge density $\rho$",
            [
                ("oracle_density", "Oracle", COLORS["oracle"], ":"),
                ("electrafi_rho_direct", "ELECTRAFI", COLORS["direct_secondary"], "-"),
                ("charge3net_tcd", "Charge3Net", COLORS["direct_primary"], "-"),
                ("charge3net_dcd", r"Charge3Net-$\Delta\rho$", COLORS["residual_primary"], "--"),
                ("edengnn_dcd", r"EdenGNN-$\Delta\rho$", COLORS["residual_secondary"], "--"),
            ],
        ),
        (
            r"Density matrix $D$",
            [
                ("oracle_dm", "Oracle", COLORS["oracle"], ":"),
                ("hamgnn_dm_direct", "HamGNN", COLORS["direct_primary"], "-"),
                ("hamgnn_dm_delta_updated", r"HamGNN-$\Delta D$", COLORS["residual_primary"], "--"),
            ],
        ),
        (
            r"Hamiltonian $H$",
            [
                ("oracle_h", "Oracle", COLORS["oracle"], ":"),
                ("hamgnn_h_direct", "HamGNN", COLORS["direct_primary"], "-"),
                ("nextham_h_delta", r"NextHAM-$\Delta H$", COLORS["residual_primary"], "--"),
            ],
        ),
    ]
    sad = load_error_csv("runs/eval/one_step_charge_test1999_native/per_sample_nmae.csv").rename(
        columns={"native_error": "sad_error"}
    )
    diagnostic_models = [
        ("electrafi_rho_direct", "ELECTRAFI", "direct", parse_electrafi_errors()),
        (
            "charge3net_tcd",
            "Charge3Net",
            "direct",
            load_error_csv("runs/eval/charge3net_tcd_direct_test1999_native/per_sample_nmae.csv"),
        ),
        (
            "charge3net_dcd",
            r"Charge3Net-$\Delta\rho$",
            "residual",
            load_error_csv("runs/eval/charge3net_dcd_test1999_native/per_sample_nmae.csv"),
        ),
    ]

    fig = plt.figure(figsize=(7.15, 5.85))
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=[1.55, 0.30, 1.95],
        left=0.073,
        right=0.995,
        bottom=0.18,
        top=0.955,
        hspace=0.28,
        wspace=0.13,
    )
    top_axes = []
    legend_axes = []
    bottom_axes = []
    for column in range(3):
        top_axes.append(
            fig.add_subplot(
                grid[0, column],
                sharex=top_axes[0] if top_axes else None,
                sharey=top_axes[0] if top_axes else None,
            )
        )
        legend_axes.append(fig.add_subplot(grid[1, column]))
        bottom_axes.append(
            fig.add_subplot(
                grid[2, column],
                sharex=bottom_axes[0] if bottom_axes else None,
                sharey=bottom_axes[0] if bottom_axes else None,
            )
        )

    ecdf_source = []
    x_ticks = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
    x_labels = ["1/16", "1/8", "1/4", "1/2", "1", "2", "4"]
    for panel_index, (title, series) in enumerate(ecdf_panels):
        ax = top_axes[panel_index]
        ax.axvspan(1 / 32, 1, color="#EAF4EB", alpha=0.75, zorder=0)
        ax.axvspan(1, 4.2, color="#FAECEB", alpha=0.70, zorder=0)
        ax.axvline(1, color=COLORS["reference"], linestyle=(0, (2, 2)), linewidth=0.8)
        for case, label, color, linestyle in series:
            rows = strict_pairs(details, case)
            values = np.sort(rows["achieved_ratio"].to_numpy(float))
            cumulative = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, cumulative, where="post", label=label, color=color, linestyle=linestyle)
            ecdf_source.extend(
                {
                    "panel": title,
                    "case": case,
                    "material_id": material_id,
                    "achieved_ratio": ratio,
                }
                for material_id, ratio in zip(rows["material_id"], rows["achieved_ratio"])
            )
        ax.set_xscale("log", base=2)
        ax.set_xlim(1 / 32, 4.2)
        ax.set_ylim(0, 1.005)
        ax.set_xticks(x_ticks, labels=x_labels)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(title, pad=4, fontweight="bold")
        ax.set_xlabel(r"Achieved ratio $I_{\mathrm{init}}/I_{\mathrm{SAD}}$", labelpad=2)
        ax.tick_params(direction="out")
        add_panel_label(ax, chr(ord("a") + panel_index), x=-0.015, y=1.13)
        if panel_index:
            ax.tick_params(labelleft=False)

        legend_ax = legend_axes[panel_index]
        handles, labels = ax.get_legend_handles_labels()
        legend_ax.set_axis_off()
        legend_ax.legend(
            handles,
            labels,
            loc="center",
            ncol=3 if panel_index == 0 else len(series),
            fontsize=5.3,
            handlelength=2.25,
            columnspacing=0.75,
            handletextpad=0.38,
            labelspacing=0.2,
        )

    top_axes[0].set_ylabel("Empirical cumulative probability")
    top_axes[0].text(0.15, 0.96, "faster", transform=top_axes[0].transAxes, color="#367348", va="top")
    top_axes[0].text(0.80, 0.96, "slower", transform=top_axes[0].transAxes, color="#9B3B3B", va="top")

    density_cmap = LinearSegmentedColormap.from_list(
        "paper_density", ["#EEF2F7", "#A9C2DD", "#3775BA", "#0A315C"]
    )
    diagnostic_source = []
    last_hexbin = None
    for panel_index, (case, title, objective, errors) in enumerate(diagnostic_models):
        ax = bottom_axes[panel_index]
        rows = strict_pairs(details, case)[["material_id", "achieved_ratio"]]
        rows = rows.merge(errors, on="material_id", validate="one_to_one").merge(
            sad, on="material_id", validate="one_to_one"
        )
        rows["relative_native_error"] = rows["native_error"] / rows["sad_error"]
        rows["case"] = case
        rows["objective"] = objective
        diagnostic_source.append(rows)

        ax.axvspan(0.025, 1, color="#EAF4EB", alpha=0.55, zorder=0)
        ax.axhspan(1, 4.2, color="#FAECEB", alpha=0.45, zorder=0)
        last_hexbin = ax.hexbin(
            rows["relative_native_error"],
            rows["achieved_ratio"],
            xscale="log",
            yscale="log",
            gridsize=30,
            mincnt=1,
            cmap=density_cmap,
            norm=LogNorm(vmin=1, vmax=40),
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        ax.axvline(1, color=COLORS["reference"], linestyle=(0, (2, 2)), linewidth=0.8, zorder=3)
        ax.axhline(1, color=COLORS["reference"], linestyle=(0, (2, 2)), linewidth=0.8, zorder=3)
        ax.plot(
            np.median(rows["relative_native_error"]),
            np.median(rows["achieved_ratio"]),
            marker="D",
            markersize=3.8,
            markerfacecolor="#FFD166",
            markeredgecolor="#222222",
            markeredgewidth=0.55,
            zorder=4,
        )
        rho = spearmanr(rows["relative_native_error"], rows["achieved_ratio"]).statistic
        faster = 100 * (rows["achieved_ratio"] < 1).mean()
        ax.text(
            0.04,
            0.95,
            rf"$n={len(rows):,}$  $r_s={rho:.2f}$  faster={faster:.1f}%",
            transform=ax.transAxes,
            va="top",
            fontsize=5.4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2},
            zorder=5,
        )
        ax.set_title(title, pad=4, fontweight="bold")
        ax.set_xlim(0.025, 5)
        ax.set_ylim(0.45, 4.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], labels=["0.03", "0.1", "0.3", "1", "3"])
        ax.set_yticks([0.5, 1, 2, 4], labels=["0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel(r"Relative native error $\epsilon_{\mathrm{model}}/\epsilon_{\mathrm{SAD}}$")
        add_panel_label(ax, chr(ord("d") + panel_index), x=-0.015, y=1.10)
        if panel_index:
            ax.tick_params(labelleft=False)

    bottom_axes[0].set_ylabel(r"Achieved ratio $I_{\mathrm{init}}/I_{\mathrm{SAD}}$")
    bottom_axes[0].text(0.05, 0.08, "offline better / SCF faster", transform=bottom_axes[0].transAxes, color="#367348", fontsize=5.5)
    bottom_axes[0].text(0.05, 0.78, "offline better / SCF slower", transform=bottom_axes[0].transAxes, color="#9B3B3B", fontsize=5.5)

    cbar_axis = fig.add_axes([0.24, 0.045, 0.52, 0.014])
    cbar = fig.colorbar(last_hexbin, cax=cbar_axis, orientation="horizontal")
    cbar.set_label("Samples per hexagon", fontsize=6.5, labelpad=1.5)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=5.8, width=0.6, length=2.3, pad=1.2)

    save_figure(fig, FIGURE_DIR / "fig_scf_closed_loop_summary")
    plt.close(fig)
    return pd.DataFrame(ecdf_source), pd.concat(diagnostic_source, ignore_index=True)


def main() -> int:
    details = pd.read_csv(DETAILS)
    for column in ("model_converged", "reference_converged"):
        if details[column].dtype != bool:
            details[column] = details[column].astype(str).str.lower().eq("true")

    # Figure 2 is the compact three-interface ECDF; keep its source rows
    # synchronized with the same strict-pair filtering used by the summary.
    figure2_ecdf_source = make_figure2(details)
    figure2_ecdf_source.to_csv(ARTIFACT_DIR / "figure2_source_data.csv", index=False)
    figure2_source, figure3_source = make_combined_figure(details)
    figure3_source.to_csv(ARTIFACT_DIR / "figure3_source_data.csv", index=False)
    print(f"ECDF source rows: {len(figure2_ecdf_source):,}")
    print(f"Diagnostic source rows: {len(figure3_source):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
