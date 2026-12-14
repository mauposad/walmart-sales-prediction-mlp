"""The study as a sequence of stages, each reading the previous stage's artifacts.

ingest  -> data/processed/walmart_clean.csv
eda     -> reports/eda.json, reports/figures/eda/*.png
train   -> reports/results.json, reports/figures/*.png, models/*
report  -> docs/index.html
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ..config import PipelineConfig
from . import eda, ingest, report, train

log = logging.getLogger("walmart_mlp")

STAGES: dict[str, Callable[..., object]] = {
    "ingest": ingest.run,
    "eda": eda.run,
    "train": train.run,
    "report": report.run,
}


def run(cfg: PipelineConfig, stages: list[str] | None = None, **train_opts) -> None:
    for name in stages or list(STAGES):
        log.info("── stage: %s", name)
        start = time.perf_counter()
        if name == "train":
            STAGES[name](cfg, **train_opts)
        else:
            STAGES[name](cfg)
        log.info("   done in %.1fs", time.perf_counter() - start)
