"""Command-line entry point.

walmart-mlp                      # run every stage
walmart-mlp ingest eda           # run selected stages
walmart-mlp train --group notebook
walmart-mlp all --quick          # 2-epoch smoke run of the whole pipeline
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config
from .pipeline import STAGES, run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="walmart-mlp", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "stages",
        nargs="*",
        metavar="STAGE",
        help=f"stages to run, in order: all, {', '.join(STAGES)} (default: all)",
    )
    p.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--group", action="append", help="only train experiments in this group")
    p.add_argument("--quick", action="store_true", help="cap training at 2 epochs (smoke test)")
    args = p.parse_args(argv)
    unknown = set(args.stages) - {"all", *STAGES}
    if unknown:
        p.error(f"unknown stage(s): {', '.join(sorted(unknown))}")

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("walmart_mlp").setLevel(logging.INFO)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    stages = list(STAGES) if not args.stages or "all" in args.stages else args.stages
    run(
        load_config(args.config),
        stages,
        groups=args.group,
        max_epochs=2 if args.quick else None,
    )


if __name__ == "__main__":
    main()
