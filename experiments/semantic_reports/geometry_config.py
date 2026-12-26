"""Configurable input, output and weights directories for the geometry study."""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _root(variable, default):
    return Path(os.environ.get(variable) or (ROOT / default)).expanduser().resolve()


D = _root("DENTAL_DATA_ROOT", "data")
L = _root("DENTAL_RUNS_ROOT", "runs")
M = _root("DENTAL_MODELS_ROOT", "models")


def initialize():
    for path in (D, M, L / "metadata", L / "results" / "geometry",
                 L / "results" / "semantic_reports", L / "results" / "inventory",
                 L / "results" / "omission_review", D / "hitl598" / "source"):
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    initialize()
