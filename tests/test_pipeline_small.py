from pathlib import Path

from src.pipeline import run_pipeline


def test_pipeline_runs_with_fallback_and_json_storage(tmp_path: Path):
    result = run_pipeline(source="fallback", storage="json", output_dir=tmp_path)
    assert result["classifier_variant"] == "Random Forest"
    assert result["documents_total"] > 30
    assert result["train_total"] > result["test_total"]
    assert (tmp_path / "metrics_report.json").exists()
    assert (tmp_path / "metrics_comparison.png").exists()
