"""Build a certified H4 measurement design from an installed checkout."""
from pathlib import Path

from mpqc_measurement import run_srdd

if __name__ == "__main__":
    result = run_srdd("H4", 3000, output=Path("build/example-H4"))
    print(result.design, result.allocation)
