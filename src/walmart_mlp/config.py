"""Load the pipeline configuration from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import SEED
from .model import ExperimentConfig

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.toml"


@dataclass(frozen=True)
class Paths:
    raw_csv: Path
    processed_csv: Path
    reports_dir: Path
    models_dir: Path
    site_dir: Path

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def results_json(self) -> Path:
        return self.reports_dir / "results.json"

    @property
    def eda_json(self) -> Path:
        return self.reports_dir / "eda.json"


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    paths: Paths
    experiments: list[ExperimentConfig]


def load_config(path: Path | str = DEFAULT_CONFIG, root: Path = ROOT) -> PipelineConfig:
    raw = tomllib.loads(Path(path).read_text())
    seed = raw.get("seed", SEED)
    paths = Paths(**{k: root / v for k, v in raw["paths"].items()})
    experiments = [ExperimentConfig(seed=seed, **exp) for exp in raw["experiments"]]
    slugs = [e.slug for e in experiments]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"Experiment slugs must be unique, got {slugs}")
    return PipelineConfig(seed=seed, paths=paths, experiments=experiments)
