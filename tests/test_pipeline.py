"""End-to-end smoke test of every pipeline stage on synthetic data."""

import json
import shutil

from walmart_mlp import pipeline
from walmart_mlp.config import DEFAULT_CONFIG, load_config


def test_full_pipeline_quick(raw_df, tmp_path):
    cfg = load_config(DEFAULT_CONFIG, root=tmp_path)
    cfg.paths.raw_csv.parent.mkdir(parents=True)
    raw_df.to_csv(cfg.paths.raw_csv, index=False)  # pre-seeded, so no download

    pipeline.run(cfg, max_epochs=2)

    assert cfg.paths.processed_csv.exists()
    eda = json.loads(cfg.paths.eda_json.read_text())
    assert eda["n_stores"] == 3 and eda["focus_store"] == 36

    results = json.loads(cfg.paths.results_json.read_text())
    assert [r["config"]["name"] for r in results] == [e.name for e in cfg.experiments]
    assert all(len(r["history"].get("loss", [])) <= 2 for r in results)

    figs = cfg.paths.figures_dir
    for rel in [
        "eda/sales_by_store.png",
        "notebook/loss_curves.png",
        "extended/predicted_vs_actual.png",
        "error_vs_baseline.png",
    ]:
        assert (figs / rel).exists(), rel
    assert any(cfg.paths.models_dir.glob("*.keras"))

    html = (cfg.paths.site_dir / "index.html").read_text()
    assert html.startswith("<!DOCTYPE html>")
    assert '<script id="report-data" type="application/json">' in html
    assert "Run 4 · Store 36, standardized" in html
    shutil.rmtree(tmp_path)


def test_cli_rejects_unknown_stage(capsys):
    import pytest

    from walmart_mlp.cli import main

    with pytest.raises(SystemExit):
        main(["bogus"])
    assert "unknown stage" in capsys.readouterr().err
