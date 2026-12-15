"""Unit tests for Phase 8 reporting, figures, paper draft, and documentation."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import config
from src.phase8_report import (
    CANONICAL_ORDER,
    MASTER_COLUMNS,
    METRIC_COLUMNS,
    build_master_benchmark,
    generate_figure_list,
    generate_paper_results_discussion,
    generate_readme_and_reproduce,
    plot_accuracy_paradox,
    plot_benchmark_comparison,
    plot_sqhma_architecture,
)


def _metric_row(
    model: str,
    split: str,
    subset: str,
    n_samples: int,
    base: float,
    status: str | None = None,
) -> dict[str, object]:
    """Create a deterministic phase CSV row with distinct per-column values."""
    row: dict[str, object] = {
        "model": model,
        "split": split,
        "subset": subset,
        "n_samples": n_samples,
        "accuracy": round(base + 0.0123, 6),
        "precision_macro": round(base - 0.0111, 6),
        "recall_macro": round(base - 0.0222, 6),
        "f1_macro": round(base - 0.0155, 6),
        "roc_auc_macro_ovr": round(min(0.9999, base + 0.0411), 6),
        "confirmed_precision": round(base - 0.0834, 6),
        "confirmed_recall": round(base - 0.0456, 6),
        "confirmed_f1": round(base - 0.0645, 6),
    }
    if status is not None:
        row["status"] = status
    return row


@pytest.fixture()
def populated_tables_dir(tmp_path: Path) -> Path:
    """Create a temporary `tables_dir` populated with deterministic Phase 1-7 outputs."""
    tdir = tmp_path / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([
        _metric_row("RandomForest", "val", "full", 1400, 0.85),
        _metric_row("RandomForest", "test", "full", 1402, 0.84),
        _metric_row("XGBoost", "val", "full", 1400, 0.87),
        _metric_row("XGBoost", "test", "full", 1402, 0.86),
    ]).to_csv(tdir / "phase3_baselines.csv", index=False)

    pd.DataFrame([
        _metric_row("1D CNN", "test", "lightcurve_matched", 360, 0.79),
    ]).to_csv(tdir / "phase4_cnn.csv", index=False)

    pd.DataFrame([
        _metric_row("Baseline RF", "test", "lightcurve_matched", 360, 0.82),
        _metric_row("Baseline XGBoost", "test", "lightcurve_matched", 360, 0.83),
        _metric_row("Queue-RF", "test", "lightcurve_matched", 360, 0.845),
        _metric_row("Queue-XGB", "test", "lightcurve_matched", 360, 0.865),
    ]).to_csv(tdir / "phase5_queue.csv", index=False)

    pd.DataFrame([
        {
            "family": "RF",
            "split": "test",
            "n_samples": 360,
            "baseline_accuracy": 0.8323,
            "queue_accuracy": 0.8573,
            "delta_accuracy": 0.0250,
            "baseline_f1_macro": 0.8045,
            "queue_f1_macro": 0.8295,
            "delta_f1_macro": 0.0250,
            "baseline_confirmed_f1": 0.7555,
            "queue_confirmed_f1": 0.7805,
            "delta_confirmed_f1": 0.0250,
        }
    ]).to_csv(tdir / "phase5_queue_delta.csv", index=False)

    pd.DataFrame([
        _metric_row("CNN", "test", "lightcurve_matched", 360, 0.78),
        _metric_row("RF", "test", "lightcurve_matched", 360, 0.82),
        _metric_row("XGB", "test", "lightcurve_matched", 360, 0.83),
        _metric_row("Queue-RF", "test", "lightcurve_matched", 360, 0.84),
        _metric_row("Queue-XGB", "test", "lightcurve_matched", 360, 0.86),
        _metric_row("Plain Stack", "test", "lightcurve_matched", 360, 0.875),
        _metric_row("SQ-HMA", "test", "lightcurve_matched", 360, 0.895),
    ]).to_csv(tdir / "phase6_stack.csv", index=False)

    (tdir / "phase6_stack.json").write_text(
        json.dumps({
            "plain_stack": {"selected_name": "LogisticRegression"},
            "sq_hma": {"selected_name": "XGBoost"},
            "benchmarks": {
                "SQ-HMA": {
                    "bootstrap_ci_95": {
                        "f1_macro": {"mean": 0.8795, "ci_low": 0.8450, "ci_high": 0.9120},
                        "confirmed_f1": {"mean": 0.8305, "ci_low": 0.7900, "ci_high": 0.8690},
                    }
                }
            },
        }),
        encoding="utf-8",
    )

    (tdir / "phase1_summary.json").write_text(
        json.dumps({"n_rows_raw": 9564, "n_rows_clean": 9350, "n_features": 42}),
        encoding="utf-8",
    )
    (tdir / "phase2_summary.json").write_text(
        json.dumps({"n_train": 6545, "n_val": 1403, "n_test": 1402}),
        encoding="utf-8",
    )
    pd.DataFrame([
        {"column": "koi_score", "reason": "vetting score"},
        {"column": "koi_fpflag_nt", "reason": "false positive flag"},
    ]).to_csv(tdir / "leakage_audit.csv", index=False)

    pd.DataFrame([
        {
            "shap_rank": 1,
            "feature": "koi_model_snr",
            "mean_abs_shap": 0.42,
            "importance_share_pct": 28.5,
            "astrophysical_category": "Detection Significance",
            "expected_physical_role": "Transit SNR",
            "agrees_with_astrophysics": True,
        },
        {
            "shap_rank": 2,
            "feature": "koi_depth",
            "mean_abs_shap": 0.31,
            "importance_share_pct": 21.0,
            "astrophysical_category": "Transit Geometry",
            "expected_physical_role": "Flux drop",
            "agrees_with_astrophysics": True,
        },
    ]).to_csv(tdir / "xai_vs_astrophysics.csv", index=False)

    (tdir / "phase7_xai_summary.json").write_text(
        json.dumps({"cnn_embedding_share_pct": 14.37}),
        encoding="utf-8",
    )
    return tdir


def test_master_benchmark_csv_and_latex(populated_tables_dir: Path) -> None:
    """Verify master_benchmark.csv schema, ordering, values, and booktabs LaTeX output."""
    master_df = build_master_benchmark(populated_tables_dir)

    assert list(master_df.columns) == MASTER_COLUMNS
    assert master_df["model"].tolist() == CANONICAL_ORDER
    assert (populated_tables_dir / "master_benchmark.csv").exists()

    tex_path = populated_tables_dir / "master_benchmark.tex"
    assert tex_path.exists()
    tex = tex_path.read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"\label{tab:master_benchmark}" in tex
    for _, row in master_df.iterrows():
        for col in METRIC_COLUMNS:
            assert f"{float(row[col]):.4f}" in tex


def test_master_benchmark_handles_blocked_and_exploratory_rows(tmp_path: Path) -> None:
    """Blocked rows must be skipped (never fabricated) and exploratory flags preserved."""
    tdir = tmp_path / "tables"
    tdir.mkdir()
    pd.DataFrame([_metric_row("RF", "test", "full", 500, 0.80)]).to_csv(tdir / "phase3_baselines.csv", index=False)
    pd.DataFrame([_metric_row("1D CNN", "test", "lightcurve_matched", 80, 0.72, status="small-sample, exploratory")]).to_csv(
        tdir / "phase4_cnn.csv", index=False
    )
    pd.DataFrame([{"model": "SQ-HMA", "split": "test", "status": "blocked"}]).to_csv(
        tdir / "phase6_stack.csv", index=False
    )

    df = build_master_benchmark(tdir)
    assert df["model"].tolist() == ["RF", "1D CNN"]
    cnn_sub = df.loc[df["model"] == "1D CNN", "subset"].iloc[0]
    assert "exploratory" in cnn_sub


def test_paper_results_discussion_matches_master_benchmark_cells(
    populated_tables_dir: Path,
    tmp_path: Path,
) -> None:
    """Every numeric cell in the generated paper Markdown table must match master_benchmark.csv."""
    master_df = build_master_benchmark(populated_tables_dir)
    out_md = tmp_path / "paper" / "results_discussion.md"
    result_path = generate_paper_results_discussion(tables_dir=populated_tables_dir, output_path=out_md)
    assert result_path.exists()

    text = result_path.read_text(encoding="utf-8")
    table_rows = [
        line for line in text.splitlines()
        if line.startswith("| ") and not line.startswith("| Model ") and not line.startswith("|---")
    ]
    assert len(table_rows) == len(master_df)

    for line, (_, expected) in zip(table_rows, master_df.iterrows()):
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[0] == str(expected["model"])
        assert cells[1] == str(expected["subset"])
        assert cells[2] == str(int(expected["n_samples"]))
        for idx, col in enumerate(METRIC_COLUMNS, start=3):
            assert cells[idx] == f"{float(expected[col]):.4f}"

    assert "14.37%" in text
    assert "9,564" in text and "9,350" in text
    assert "0.8450" in text and "0.9120" in text


def test_phase8_figures_figure_list_and_docs(
    populated_tables_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify Phase 8 plots, FIGURE_LIST.md, README.md, and REPRODUCE.md creation."""
    master_df = build_master_benchmark(populated_tables_dir)
    fig_dir = tmp_path / "figures"

    arch_png, arch_pdf = plot_sqhma_architecture(out_dir=fig_dir)
    paradox_res = plot_accuracy_paradox(master_df, out_dir=fig_dir)
    bench_res = plot_benchmark_comparison(master_df, out_dir=fig_dir)

    assert arch_png.exists() and arch_png.stat().st_size > 0
    assert arch_pdf.exists() and arch_pdf.stat().st_size > 0
    assert paradox_res is not None and paradox_res[0].exists() and paradox_res[1].exists()
    assert bench_res is not None and bench_res[0].exists() and bench_res[1].exists()

    fig_list = generate_figure_list(fig_dir)
    fig_list_txt = fig_list.read_text(encoding="utf-8")
    assert "phase8_sq_hma_architecture.png" in fig_list_txt
    assert "phase8_accuracy_paradox.png" in fig_list_txt
    assert "phase8_benchmark_comparison.png" in fig_list_txt

    root_dir = tmp_path / "repo"
    root_dir.mkdir()
    (root_dir / "Master_Prompt.md").write_text(
        '**Title:** "Test Hybrid Exoplanet Framework"\n**Team:** Test Team, SRM\n',
        encoding="utf-8",
    )
    (root_dir / "requirements.txt").write_text("numpy==1.26.4\npandas==2.2.2\n", encoding="utf-8")

    readme_path, reproduce_path = generate_readme_and_reproduce(
        tables_dir=populated_tables_dir,
        root_dir=root_dir,
    )
    readme_txt = readme_path.read_text(encoding="utf-8")
    repro_txt = reproduce_path.read_text(encoding="utf-8")

    assert "Test Team, SRM" in readme_txt
    assert "SQ-HMA" in readme_txt
    assert f"SEED = {config.SEED}" in repro_txt
    assert "numpy==1.26.4" in repro_txt
