"""Plot molecular sampling variances and the corresponding absolute SRDD bias."""
import math
from pathlib import Path
from typing import Any

from matplotlib.ticker import FuncFormatter, FixedLocator, LogFormatterSciNotation
import plotting_backend as base
from tables import METHODS, MOLS

plt = base.plt
np = base.np


def render(output_dir: Path, molecular_rows: list[dict[str, Any]],
           bias_rows: list[dict[str, Any]]) -> None:
    """Draw one variance and bias panel for each fixed molecular geometry."""
    output_dir.mkdir(parents=True, exist_ok=True)
    titles = {"H4": r"H$_4$", "H6": r"H$_6$", "BeH2": r"BeH$_2$", "N2": r"N$_2$"}
    fig = plt.figure(figsize=(7.25, 6.35))
    grid = fig.add_gridspec(
        2, 2, left=0.12, right=0.985, bottom=0.09, top=0.90,
        wspace=0.45, hspace=0.45,
    )
    axes_by_panel = []
    for panel, target in enumerate(MOLS):
        inner = grid[panel].subgridspec(2, 1, height_ratios=(3.0, 1.0), hspace=0.0)
        ax = fig.add_subplot(inner[0])
        bias_ax = fig.add_subplot(inner[1], sharex=ax)
        axes_by_panel.append((ax, bias_ax))
        selected_bias = sorted((row for row in bias_rows if row["benchmark"] == target),
                               key=lambda row: int(row["measurements"]))
        budgets = [int(row["measurements"]) for row in selected_bias]
        bias = np.array([float(row["absolute_bias"]) for row in selected_bias])
        if not budgets or not np.all(np.isfinite(bias) & (bias >= 0)):
            raise RuntimeError(f"Invalid absolute-bias data for {target}")
        for method in METHODS:
            if target in ("H4", "H6") and method == "FC-IMA":
                continue
            selected = sorted(
                (row for row in molecular_rows if row["molecule"] == target and row["method"] == method),
                key=lambda row: int(row["T_total_shots"]),
            )
            if [int(row["T_total_shots"]) for row in selected] != budgets:
                raise RuntimeError(f"Incomplete SI variance grid for {target}/{method}")
            values = [float(row["estimator_variance_hartree2"]) for row in selected]
            base.line(ax, budgets, values, method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(titles[target])
        if target == "BeH2":
            # Leave space for the zero label below the shared variance/bias border.
            ax.yaxis.set_minor_locator(FixedLocator([4e-4, 6e-4, 2e-3, 3e-3]))
            ax.yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(10, 10)))
        ax.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.35)
        ax.tick_params(which="both", direction="in", top=True, right=True, labelbottom=False)
        base.panel_label(ax, f"({chr(ord('a') + panel)})")
        if panel % 2 == 0:
            ax.set_ylabel(r"$\operatorname{Var}_{\rho}(\widehat E_T)$")

        # Place nonnegative bias magnitudes beneath the variance panel.
        shared_xlim = ax.get_xlim()
        log_x = np.log10(budgets)
        width = min(0.6 * np.min(np.diff(log_x)), 0.08 * np.ptp(log_x))
        left = 10.0 ** (log_x - width / 2)
        right = 10.0 ** (log_x + width / 2)
        bias_ax.bar(left, -bias, width=right - left, align="edge",
                    color=base.COLORS["SRDD"], linewidth=0.55, alpha=0.90, zorder=3)
        ax.set_xlim(shared_xlim)
        bias_ax.set_yscale("linear")
        # Reserve space below the longest bar for the scientific-scale label.
        requested_top = max(bias) * 1.4 if max(bias) > 0.0 else 1.0
        exponent = math.floor(math.log10(requested_top))
        scale = 10.0**exponent
        mantissa = requested_top / scale
        nice_top = next(value for value in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if value >= mantissa)
        top = nice_top * scale
        bias_ax.set_ylim(-top, 0.0)
        bias_ax.yaxis.set_major_locator(FixedLocator([-top, -top / 2, 0.0]))
        bias_ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _position, unit=scale: f"{abs(value) / unit:g}")
        )
        if exponent != 0:
            bias_ax.text(
                0.97, 0.02, rf"$\times 10^{{{exponent}}}$", transform=bias_ax.transAxes,
                ha="right", va="bottom", fontsize=8.0,
            )
        bias_ax.yaxis.tick_left()
        bias_ax.yaxis.set_label_position("left")
        bias_ax.set_ylabel("Absolute bias", fontsize=8.0, labelpad=4)
        bias_ax.tick_params(axis="y", direction="in", left=True, right=False, labelsize=8.0)
        bias_ax.tick_params(axis="x", which="both", direction="in", top=True, labelsize=8.5)
        bias_ax.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.35)
        bias_ax.set_xlabel("The number of measurements", fontsize=8.5)
    handles = [
        plt.Line2D(
            [0],
            [0],
            color=base.COLORS[method],
            marker=base.MARKERS[method],
            linestyle=base.LINESTYLES[method],
            label=method,
        )
        for method in METHODS
    ]
    fig.legend(
        handles=handles,
        ncol=len(METHODS),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.5,
        handlelength=2.0,
        handletextpad=0.35,
        fontsize=8.5,
        frameon=False,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for upper, lower in axes_by_panel:
        # The touching frames share a border. Keep the bias zero label below
        # that border and any nearby variance label above it.
        lower.yaxis.get_major_ticks()[-1].label1.set_verticalalignment("top")
        for tick in upper.yaxis.get_major_ticks() + upper.yaxis.get_minor_ticks():
            tick_y = upper.transData.transform((0.0, tick.get_loc()))[1]
            if 0.0 <= tick_y - upper.bbox.y0 < 10.0 * fig.dpi / 72.0:
                tick.label1.set_verticalalignment("bottom")
        tick_width = max(
            (label.get_window_extent(renderer).width for label in upper.get_yticklabels() if label.get_visible()),
            default=0.0,
        )
        upper.texts[0].set_position((-(tick_width * 72.0 / fig.dpi + 8.0), 0))
    base.save(fig, output_dir, "supp_state_dependent_variance_vs_budget")
    # Each panel PNG includes its aligned variance and bias axes.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_dir = output_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    from matplotlib.transforms import Bbox
    for panel, pair in enumerate(axes_by_panel):
        bounds = Bbox.union([axis.get_tightbbox(renderer) for axis in pair])
        bounds = bounds.transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
        panel_path = panel_dir / f"supp_variance_bias_panel_{chr(ord('a') + panel)}.png"
        fig.savefig(panel_path, dpi=320, bbox_inches=bounds)
    plt.close(fig)
