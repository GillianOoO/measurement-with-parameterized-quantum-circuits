"""Two separate interfaces. Run from a checkout after installing the package."""
from pathlib import Path
from mpqc_measurement import run_srdd, run_gpd, GPDConfig

if __name__ == "__main__":
    result = run_srdd("H4", 3000, output=Path("build/example-H4"))
    print(result.design, result.allocation)
    # Explicit two-qubit Pauli input for the independent GPD control (optional JAX).
    print(run_gpd(Path(__file__).with_name("h2_pauli.json"), 100,
                  config=GPDConfig(steps=20, starts=1, max_terms=10)).error)
