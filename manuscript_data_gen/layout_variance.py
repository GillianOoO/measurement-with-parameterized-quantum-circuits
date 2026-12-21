"""Supplementary plot layout for the paired benchmarks."""
import math
from pathlib import Path
from typing import Any

from matplotlib.ticker import FuncFormatter, FixedLocator
import plotting_backend as base

plt = base.plt
np = base.np
RANDOM_BENCHMARKS = ("sparse", "dense")


def render(output_dir: Path, random_rows: list[dict[str, Any]],
           molecular_data: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Render the two-row layout. Return the exact values used for the bias bars."""
    output_dir.mkdir(parents=True, exist_ok=True)
    molecular_rows: list[dict[str, Any]] = [
        dict(row)
        for row in molecular_data
        if row["method"] not in {"AGPD", "GPD"}
    ]
    molecules = ("H4", "H6", "BeH2", "N2")
    methods = {
        "H4": ("SRDD", "OGM", "SG", "Derand"),
        "H6": ("SRDD", "OGM", "SG", "Derand"),
        "BeH2": ("SRDD", "FC-IMA", "OGM", "SG", "Derand"),
        "N2": ("SRDD", "FC-IMA", "OGM", "SG", "Derand"),
    }
    budgets = {
        molecule: sorted(
            {
                int(row["T_total_shots"])
                for row in molecular_rows
                if row["molecule"] == molecule
            }
        )
        for molecule in molecules
    }
    for molecule in molecules:
        for method in methods[molecule]:
            observed = sorted(
                int(row["T_total_shots"])
                for row in molecular_rows
                if row["molecule"] == molecule and row["method"] == method
            )
            if observed != budgets[molecule]:
                raise RuntimeError(f"Incomplete SI variance grid for {molecule}/{method}")
    molecular_rows.sort(
        key=lambda row: (
            molecules.index(str(row["molecule"])),
            int(row["T_total_shots"]),
            methods[str(row["molecule"])].index(str(row["method"])),
        )
    )
    # Use one common budget domain for all upper curves and lower bars.
    # Zero GPD variance cannot be shown on a logarithmic variance axis.
    random_plot_budgets = {
        benchmark: {
            int(row["shots"]) for row in random_rows
            if row["benchmark"] == benchmark and row["method"] == "GPD"
            and int(row["shots"]) >= 45
            and float(row["mean_instance_state_dependent_variance_hartree2"]) > 0.0
        }
        for benchmark in RANDOM_BENCHMARKS
    }
    if any(counts != {45, 160, 572, 2038, 7259, 25848} for counts in random_plot_budgets.values()):
        raise ValueError("Display grid must be reviewed for a zero-variance GPD point")
    panels = (
        ("molecule", "H4", r"H$_4$"),
        ("molecule", "H6", r"H$_6$"),
        ("molecule", "BeH2", r"BeH$_2$"),
        ("molecule", "N2", r"N$_2$"),
        ("ensemble", "sparse", "Sparse"),
        ("ensemble", "dense", "Dense"),
    )
    fig = plt.figure(figsize=(7.25, 6.35))
    grid = fig.add_gridspec(
        2, 3, left=0.115, right=0.985, bottom=0.09, top=0.895,
        wspace=0.57, hspace=0.45,
    )
    bias_rows: list[dict[str, Any]] = []
    axes_by_panel = []
    for panel, (kind, target, title) in enumerate(panels):
        inner = grid[panel // 3, panel % 3].subgridspec(
            2, 1, height_ratios=(3.0, 1.0), hspace=0.0
        )
        ax = fig.add_subplot(inner[0])
        bias_ax = fig.add_subplot(inner[1], sharex=ax)
        axes_by_panel.append((ax, bias_ax))
        random_methods = ("GPD", "SRDD", "OGM", "SG", "Derand", "LCS", "AP")
        panel_methods = methods[target] if kind == "molecule" else random_methods
        for method in panel_methods:
            if kind == "molecule":
                selected = sorted(
                    (
                        row
                        for row in molecular_rows
                        if row["molecule"] == target and row["method"] == method
                    ),
                    key=lambda row: int(row["T_total_shots"]),
                )
                x_values = [int(row["T_total_shots"]) for row in selected]
                y_values = [float(row["estimator_variance_hartree2"]) for row in selected]
            else:
                selected = sorted(
                    (
                        row
                        for row in random_rows
                        if row["benchmark"] == target and row["method"] == method
                        and int(row["shots"]) in random_plot_budgets[target]
                    ),
                    key=lambda row: int(row["shots"]),
                )
                positive = [
                    row
                    for row in selected
                    if float(row["mean_instance_state_dependent_variance_hartree2"]) > 0.0
                ]
                x_values = [int(row["shots"]) for row in positive]
                y_values = [
                    float(row["mean_instance_state_dependent_variance_hartree2"])
                    for row in positive
                ]
            base.line(
                ax,
                x_values,
                y_values,
                method,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.35)
        ax.tick_params(which="both", direction="in", top=True, right=True, labelbottom=False)
        base.panel_label(ax, f"({chr(ord('a') + panel)})")
        if panel in (0, 3):
            ax.set_ylabel(r"$\operatorname{Var}_{\rho}(\widehat E_T)$")
        if kind == "molecule":
            selected_bias = sorted(
                (row for row in molecular_rows if row["molecule"] == target and row["method"] == "SRDD"),
                key=lambda row: int(row["T_total_shots"]),
            )
            bias_method = "SRDD"
            bias_x = [int(row["T_total_shots"]) for row in selected_bias]
            bias_y = [abs(float(row["signed_approximation_bias_hartree"])) for row in selected_bias]
            for row, absolute_bias in zip(selected_bias, bias_y):
                variance = float(row["estimator_variance_hartree2"])
                mse = float(row["analytic_MSE_hartree2"])
                if not math.isclose(mse, variance + absolute_bias**2, rel_tol=1.0e-10, abs_tol=1.0e-14):
                    raise RuntimeError(f"Molecular bias/MSE mismatch for {target}/T={row['T_total_shots']}")
            bias_series = [(bias_method, bias_x, bias_y)]
        else:
            bias_series = []
            for bias_method in ("GPD", "SRDD"):
                selected_bias = sorted(
                    (row for row in random_rows if row["benchmark"] == target and row["method"] == bias_method
                     and int(row["shots"]) in random_plot_budgets[target]),
                    key=lambda row: int(row["shots"]),
                )
                bias_series.append((
                    bias_method,
                    [int(row["shots"]) for row in selected_bias],
                    [float(row["mean_instance_absolute_approximation_bias"]) for row in selected_bias],
                ))
        all_bias_values = [v for _, _, values in bias_series for v in values]
        if not all_bias_values or any(not math.isfinite(v) or v < 0.0 for v in all_bias_values):
            raise RuntimeError(f"Invalid absolute-bias data for {target}")
        # One group per T; multiple methods have adjacent bars on the log axis.
        # Negative plotting coordinates place absolute-bias magnitudes below zero.
        # The underlying bias table and the displayed tick magnitudes stay nonnegative.
        shared_xlim = ax.get_xlim()
        for series_index, (bias_method, bias_x, bias_y) in enumerate(bias_series):
            log_x = np.log10(np.asarray(bias_x, dtype=float))
            log_width = min(0.6 * float(np.min(np.diff(log_x))), 0.08 * float(np.ptp(log_x)))
            n_series = len(bias_series)
            if n_series == 1:
                bar_left = 10.0 ** (log_x - log_width / 2)
                bar_right = 10.0 ** (log_x + log_width / 2)
            else:
                slot = log_width / n_series
                center = log_x + (series_index - (n_series - 1) / 2) * slot
                bar_left = 10.0 ** (center - 0.45 * slot)
                bar_right = 10.0 ** (center + 0.45 * slot)
            bias_ax.bar(
                bar_left, -np.asarray(bias_y), width=bar_right - bar_left,
                align="edge", bottom=0.0, color=base.COLORS[bias_method],
                edgecolor=base.COLORS[bias_method], linewidth=0.55, alpha=0.90,
                label=bias_method, zorder=3,
            )
            for total, value in zip(bias_x, bias_y):
                bias_rows.append({
                    "panel": chr(ord("a") + panel),
                    "benchmark": target,
                    "method": bias_method,
                    "measurements": total,
                    "absolute_bias": value,
                    "instances": 1 if kind == "molecule" else 50,
                    "aggregation": "absolute expectation difference" if kind == "molecule" else "mean of instance-level absolute expectation differences",
                })
        ax.set_xlim(shared_xlim)
        bias_ax.set_yscale("linear")
        # Reserve space below the longest bar for the scientific-scale label.
        requested_top = max(all_bias_values) * 1.4 if max(all_bias_values) > 0.0 else 1.0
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
    legend_order = ("GPD", "SRDD", "FC-IMA", "OGM", "SG", "Derand", "LCS", "AP")
    handles = [
        plt.Line2D(
            [0],
            [0],
            color=base.COLORS[method],
            marker=base.MARKERS[method],
            linestyle=base.LINESTYLES[method],
            label=method,
        )
        for method in legend_order
    ]
    fig.legend(
        handles=handles,
        ncol=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=0.62,
        handlelength=2.0,
        handletextpad=0.35,
        fontsize=7.4,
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
    return bias_rows
