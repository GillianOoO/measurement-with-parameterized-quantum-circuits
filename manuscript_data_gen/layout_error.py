"""Plot the supplementary H4 energy estimation errors."""
import plotting_backend as base

METHODS = ("SRDD", "OGM", "Derand", "SG")
BUDGETS = [500, 965, 1864, 3598, 6947, 13413, 25897, 50000]


def render(output, rows):
    fig, ax = base.plt.subplots(figsize=(4.4, 3.5))
    for method in METHODS:
        selected = sorted((r for r in rows if r["benchmark"] == "H4" and r["method"] == method),
                          key=lambda r: int(r["measurements"]))
        if [int(r["measurements"]) for r in selected] != BUDGETS:
            raise ValueError(f"Incomplete H4 measurement grid for {method}")
        base.line(ax, BUDGETS, [float(r["error"]) for r in selected], method)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(BUDGETS, labels=[f"{t:,}" for t in BUDGETS], rotation=45, ha="right")
    ax.set_xlim(BUDGETS[0] / 1.2, BUDGETS[-1] * 1.2)
    ax.set_title(r"H$_4$, $R=1.20\,\AA$")
    ax.set_xlabel("The number of measurements")
    ax.set_ylabel("Error (Ha)")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.grid(True, which="major", linestyle="--", linewidth=.45, alpha=.35)
    fig.legend(ncol=len(METHODS), loc="upper center", frameon=False,
               columnspacing=1.2, handletextpad=.4)
    fig.subplots_adjust(left=.17, right=.99, bottom=.25, top=.82)
    base.save(fig, output, "si_error_h4")
    base.plt.close(fig)
