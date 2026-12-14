.PHONY: install pipeline ingest eda train report quick test lint format clean

install:          ## create .venv and install the package with dev extras
	uv venv --python 3.12
	uv pip install -e ".[dev]"

pipeline:         ## run every stage: ingest -> eda -> train -> report
	uv run --no-sync walmart-mlp all

ingest eda train report:
	uv run --no-sync walmart-mlp $@

quick:            ## 2-epoch smoke run of the whole pipeline
	uv run --no-sync walmart-mlp all --quick

test:
	uv run --no-sync pytest -q

lint:
	uv run --no-sync ruff check src tests
	uv run --no-sync ruff format --check src tests

format:
	uv run --no-sync ruff format src tests
	uv run --no-sync ruff check --fix src tests

clean:            ## remove generated data and models (keeps committed reports)
	rm -rf data/processed models .pytest_cache .ruff_cache
