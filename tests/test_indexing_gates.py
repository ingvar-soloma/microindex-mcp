"""Quality-gate tests for MicroIndex AST extraction, retrieval, token savings, and latency."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from benchmarks.run_benchmark import run_benchmark
from src.indexer import get_file_chunks, update_index
from src.languages.registry import get_extractor

REPO_ROOT = Path(__file__).resolve().parent.parent
POLYGLOT_DIR = REPO_ROOT / "examples" / "polyglot-mini"
QUERIES_FILE = REPO_ROOT / "benchmarks" / "queries_polyglot.json"


@pytest.fixture(scope="module")
def polyglot_benchmark_report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the polyglot benchmark once per module for retrieval, token, and latency gates."""
    db_dir = tmp_path_factory.mktemp("polyglot_bench") / ".lancedb_data"
    return run_benchmark(
        project_dir=POLYGLOT_DIR,
        queries_path=QUERIES_FILE,
        db_dir=db_dir,
    )


def test_polyglot_language_coverage(tmp_path: Path) -> None:
    """Verify .php, .vue (two-stage with line_offset), and .py are extracted and indexed."""
    db_dir = tmp_path / ".lancedb_data"
    stats = update_index(POLYGLOT_DIR, db_dir=db_dir)

    assert stats.total_files == 4
    assert {".php", ".vue", ".py"}.issubset(stats.languages_indexed.keys())
    assert stats.total_chunks > 4

    vue_chunks = get_file_chunks(
        POLYGLOT_DIR,
        "frontend/src/components/TelemetryWidget.vue",
        db_dir=db_dir,
    )
    assert vue_chunks, "Expected AST chunks for TelemetryWidget.vue"

    script_chunks = [c for c in vue_chunks if c["node_type"].startswith("vue_script:")]
    assert script_chunks, "Expected two-stage vue_script:<ts_node> chunks for >1500 char <script>"

    vue_lines = (POLYGLOT_DIR / "frontend/src/components/TelemetryWidget.vue").read_text(
        encoding="utf-8"
    ).splitlines()
    for chunk in script_chunks:
        assert 1 <= chunk["start_line"] <= chunk["end_line"] <= len(vue_lines)
        first_chunk_line = chunk["content"].splitlines()[0].strip()
        assert first_chunk_line in vue_lines[chunk["start_line"] - 1], (
            f"Line offset mismatch: expected {first_chunk_line!r} on line {chunk['start_line']}, "
            f"found {vue_lines[chunk['start_line'] - 1]!r}"
        )


def test_retrieval_quality_gates(polyglot_benchmark_report: dict[str, Any]) -> None:
    """Ensure Hit@5 >= 0.80 and MRR >= 0.60 on polyglot-mini."""
    summary = polyglot_benchmark_report["summary"]
    assert summary["hit_at_5"] >= 0.80, f"Hit@5 below gate: {summary['hit_at_5']}"
    assert summary["mrr"] >= 0.60, f"MRR below gate: {summary['mrr']}"


def test_token_savings_gate(polyglot_benchmark_report: dict[str, Any]) -> None:
    """Ensure AST retrieval saves at least 50% tokens vs baseline grep + full-file read."""
    savings = polyglot_benchmark_report["summary"]["token_savings_pct"]
    assert savings >= 50.0, f"Token savings below gate: {savings}%"


def test_warm_search_latency_gate(polyglot_benchmark_report: dict[str, Any]) -> None:
    """Ensure warm semantic query latency averages under 250 ms."""
    avg_latency = polyglot_benchmark_report["summary"]["latency_avg_ms"]
    assert avg_latency < 250.0, f"Warm latency too high: {avg_latency} ms"


def test_incremental_sync_zero_reencode(tmp_path: Path) -> None:
    """Verify second indexing pass on unchanged files re-encodes 0 chunks."""
    db_dir = tmp_path / ".lancedb_data"
    first = update_index(POLYGLOT_DIR, db_dir=db_dir)
    assert first.encoded_chunks > 0

    second = update_index(POLYGLOT_DIR, db_dir=db_dir)
    assert second.encoded_chunks == 0
    assert second.deleted_chunks == 0
    assert second.unchanged_chunks == first.total_chunks
    assert get_extractor("app/example.py") is not None
