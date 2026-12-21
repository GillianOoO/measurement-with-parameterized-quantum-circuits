"""Main manuscript layouts, adapted to accept explicit, versioned tables."""
from matplotlib.ticker import NullFormatter
import numpy as np
import plotting_backend as base
style=base
plt=base.plt
METHODS = ("SRDD", "FC-IMA", "OGM", "SG", "Derand")
line=base.line
method_name=lambda x: x


def fig2(out,x,values,budgets,fixed):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.65))
    ax = axes[0]
    for method in ("SRDD", "OGM", "SG", "Derand"):
        base.line(ax, x, values[method], method)
    ax.set_xlabel(r"Bond length $R$ ($\AA$)")
    ax.set_ylabel("Error (Ha)")
    ax.set_yscale("log")
    ax.set_title(r"H$_4$, $T=2038$")
    base.panel_label(ax, "(a)")

    ax = axes[1]
    for method in ("SRDD","OGM","SG","Derand"):
        base.line(ax, range(len(budgets)), fixed["H4",method], method)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(value) for value in budgets], rotation=28, ha="right")
    ax.set_xlabel("The number of measurements")
    ax.set_ylabel("Error (Ha)")
    ax.set_yscale("log")
    ax.set_title(r"H$_4$, $R=1.20\,\AA$")
    base.panel_label(ax, "(b)")

    ax = axes[2]
    shots=budgets
    positions_h6=range(len(shots))
    for method in ("SRDD","SG"):
        base.line(ax,positions_h6,fixed["H6",method],method)
    ax.set_xticks(positions_h6)
    ax.set_xticklabels([str(value) for value in shots], rotation=28, ha="right")
    ax.set_xlabel("The number of measurements")
    ax.set_ylabel("Error (Ha)")
    ax.set_yscale("log")
    ax.set_title(r"H$_6$, $R=3.40\,\AA$")
    base.panel_label(ax, "(c)")

    for ax in axes:
        ax.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.38)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=0.9,
        frameon=False,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.23, top=0.78, wspace=0.48)
    base.save(fig, out, "molecular_hamiltonian_errors")
    plt.close(fig)



def fig3(out,empirical,extended):
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.65))

    for row_index, molecule in enumerate(("BeH2", "N2")):
        ax = axes[row_index, 0]
        for method in METHODS:
            group = sorted(
                (row for row in empirical
                 if row["molecule"] == molecule
                 and row["curve"] == "error_vs_measurements"
                 and row["method"] == method),
                key=lambda row: float(row["x"]),
            )
            x = [float(row["x"]) for row in group]
            y = [float(row["y"]) for row in group]
            if not group:
                raise RuntimeError(f"Missing error curve for {molecule}/{method}")
            line(ax, x, y, method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("The number of measurements")
        ax.set_ylabel("Error")

        ax = axes[row_index, 1]
        inverse = [
            row
            for row in extended
            if row["molecule"] == molecule
            and row["curve"] == "estimated_measurements_vs_error"
        ]
        for method in METHODS:
            group = sorted(
                (row for row in inverse if method_name(row["method"]) == method),
                key=lambda row: float(row["x"]),
            )
            if not group:
                raise RuntimeError(f"Missing inverse curve for {molecule}/{method}")
            indices = np.linspace(0, len(group) - 1, 10, dtype=int)
            shown = [group[index] for index in indices]
            line(
                ax,
                [float(row["x"]) for row in shown],
                [float(row["y"]) for row in shown],
                method,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.01, 0.5)
        ax.set_ylim(top={"BeH2": 2.0e5, "N2": 2.0e7}[molecule])
        ax.set_xticks((0.01, 0.03, 0.1, 0.3, 0.5), labels=("0.01", "0.03", "0.1", "0.3", "0.5"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Target error")
        ax.set_ylabel("Required samples")

        ax = axes[row_index, 2]
        noisy = [
            row
            for row in empirical
            if row["molecule"] == molecule
            and row["curve"] == "error_vs_depolarizing_rate"
        ]
        for method in METHODS:
            group = sorted(
                (row for row in noisy if method_name(row["method"]) == method),
                key=lambda row: float(row["x"]),
            )
            if not group:
                raise RuntimeError(f"Missing noise curve for {molecule}/{method}")
            line(
                ax,
                [float(row["x"]) for row in group],
                [float(row["y"]) for row in group],
                method,
                markevery=1,
            )
        ax.set_yscale("log")
        ax.set_xlim(0.0, 0.003)
        ax.set_xticks((0.0, 0.001, 0.002, 0.003))
        ax.set_xlabel("Depolarizing error rate $p$")
        ax.set_ylabel("Error")

        title = r"BeH$_2$" if molecule == "BeH2" else r"N$_2$"
        for column_index in range(3):
            current = axes[row_index, column_index]
            if out.name != "original_rebuilt" and column_index != 1:
                # Compact numeric labels avoid collisions with panel letters.
                ticks = (((.02,.03,.04,.06),(.02,.04,.06,.1,.2)),
                         ((.04,.06,.1,.2,.4,.6),(.04,.1,.2,.5,1,1.5)))[row_index][column_index//2]
                limits = current.get_ylim()
                current.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
                current.set_ylim(*limits)
                current.yaxis.set_minor_formatter(NullFormatter())
                if column_index==0:
                    current.set_xticks([1300,1600,2000,2400,3000],labels=['1300','1600','2000','2400','3000'])
                    current.xaxis.set_minor_formatter(NullFormatter())
                    current.tick_params(axis='x',labelsize=8)
            current.set_title(title, pad=5)
            current.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.38)
            current.tick_params(direction="in", top=True, right=True)
            style.panel_label(current, f"({chr(ord('a') + 3 * row_index + column_index)})")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        columnspacing=0.95,
        handlelength=2.5,
        frameon=False,
    )
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.105, top=0.895, hspace=0.50, wspace=0.54)
    style.save(fig,out,"additional_molecular_hamiltonian_errors")
    plt.close(fig)


def fig4(out,rows):
    labels = ("H4", "H6", "BeH2", "N2")
    order = ("SRDD", "FC-IMA", "OGM", "SG", "Derand")
    colors = {method: base.COLORS[method] for method in order}

    def slots(label: str) -> tuple[str, ...]:
        if label in {"H4", "H6"}:
            return tuple(method for method in order if method != "FC-IMA")
        return order

    lookup = {(str(row["plot_label"]), str(row["method"])): row for row in rows}
    for label in labels:
        missing = [method for method in slots(label) if (label, method) not in lookup]
        if missing:
            raise RuntimeError(f"Missing Fig. 4 entries for {label}: {missing}")

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.72))
    metrics = (
        ("sampling_variance", "Exact variance"),
        ("decomposition_items", "Distinct measurement settings"),
        ("shots_to_error_0p01", "Required samples"),
    )
    x = np.arange(len(labels), dtype=float)
    width = 0.13
    for panel, (ax, (field, ylabel)) in enumerate(zip(axes, metrics)):
        positive: list[float] = []
        for label_index, label in enumerate(labels):
            slot_methods = slots(label)
            for method_index, method in enumerate(slot_methods):
                row = lookup[(label, method)]
                try:
                    numeric = float(row[field])
                except (TypeError, ValueError):
                    continue
                if numeric <= 0.0 or not np.isfinite(numeric):
                    continue
                offset = (method_index - (len(slot_methods) - 1) / 2) * width
                ax.bar(
                    x[label_index] + offset,
                    numeric,
                    width=width * 0.92,
                    color=colors[method],
                    edgecolor="black",
                    linewidth=0.45,
                    zorder=3,
                )
                positive.append(numeric)
        ax.set_yscale("log")
        if field == "sampling_variance":
            ax.set_ylim(min(positive) / 2.5, max(positive) * 3.5)
        else:
            ax.set_ylim(bottom=0.8, top=max(positive) * 7.5)
        ax.set_xticks(x)
        ax.set_xticklabels((r"H$_4$", r"H$_6$", r"BeH$_2$", r"N$_2$"))
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", which="major", linestyle=":", linewidth=0.55, alpha=0.55, zorder=0)
        ax.tick_params(direction="in", top=True, right=True, labelsize=9)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        ax.annotate(
            f"({chr(ord('a') + panel)})",
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(-34.0, 0.0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10,
            clip_on=False,
            annotation_clip=False,
        )
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[method], edgecolor="black", linewidth=0.45)
        for method in order
    ]
    fig.legend(handles, order, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.995), frameon=False)
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.19, top=0.79, wspace=0.62)
    base.save(fig, out, "molecular_resource_summary")
    plt.close(fig)
