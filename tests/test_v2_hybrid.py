"""Tests for v2.0-hybrid: AST Scope, FTS hybrid search, config/.env redaction, v2 migration, and REPO_MAP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lancedb

from src import mcp_server
from src.config_indexer import REDACTED, extract_config_chunks, redact_config_content
from src.indexer import (
    STATE_VERSION,
    TABLE_NAME,
    search_index,
    tokenize_for_fts,
    update_index,
)
from src.languages.python_lang import PythonExtractor


class _StubEmbedder:
    """Deterministic lightweight embedder for fast isolated unit tests."""

    provider_name = "stub"
    model_name = "stub-8d"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 8
            for idx, ch in enumerate(text.encode("utf-8")):
                vec[idx % 8] += (ch % 31) / 31.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def test_python_ast_scope_and_clean_content() -> None:
    source = (
        "class AssessmentService:\n"
        "    def scoreUserProfile(self, user_id: int) -> float:\n"
        "        total = user_id * 1.5\n"
        "        return total\n"
    )
    extractor = PythonExtractor()
    chunks = extractor.extract(source, file_path="app/services.py", max_chars=1500)
    assert chunks
    assert any(c.scope == "AssessmentService" or "AssessmentService" in c.scope for c in chunks)
    # Content must remain pure source code (no synthetic prefix injected into content).
    assert chunks[0].content.startswith("class AssessmentService:")


def test_tokenize_for_fts_splits_camel_snake_and_dot_case() -> None:
    tokens = tokenize_for_fts("getUserCalibrationProfile chat.message.sent user_media_matches")
    for expected in ("getUserCalibrationProfile", "get", "user", "calibration", "profile", "chat", "message", "sent", "matches"):
        assert expected in tokens


def test_hybrid_search_ranks_exact_camel_case_and_hides_fts_text(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    (project / "alpha.py").write_text(
        "class AlphaService:\n"
        "    def computeBaselineScore(self, x: int) -> int:\n"
        "        return x + 1\n",
        encoding="utf-8",
    )
    (project / "beta.py").write_text(
        "class BetaService:\n"
        "    def getUserCalibrationProfile(self, user_id: int) -> dict:\n"
        "        return {'user_id': user_id, 'event': 'chat.message.sent'}\n",
        encoding="utf-8",
    )

    embedder = _StubEmbedder()
    db_dir = project / ".lancedb_data"
    stats = update_index(project, db_dir=db_dir, embedder=embedder, include_configs=False)
    assert stats.total_chunks >= 2

    hits = search_index(
        project_dir=project,
        query="getUserCalibrationProfile",
        top_k=2,
        db_dir=db_dir,
        embedder=embedder,
    )
    assert hits
    assert hits[0]["file_path"] == "beta.py"
    assert "fts_text" not in hits[0]
    assert "scope" in hits[0]


def test_config_and_env_zero_trust_redaction(tmp_path: Path) -> None:
    project = tmp_path / "cfg_repo"
    project.mkdir()
    (project / "app.py").write_text("def ping() -> str:\n    return 'ok'\n", encoding="utf-8")
    (project / ".env.example").write_text(
        "DB_HOST=postgres\n"
        "DB_PASSWORD=example_pass\n"
        "OPENAI_API_KEY=sk-proj-1234567890abcdef123456\n",
        encoding="utf-8",
    )
    (project / ".env").write_text(
        "DB_HOST=prod-db.internal\n"
        "CUSTOM_NON_STANDARD_VAR=SuperSecretValue999\n"
        "DB_PASSWORD=real_prod_password\n",
        encoding="utf-8",
    )

    embedder = _StubEmbedder()
    db_dir = project / ".lancedb_data"

    # Default: .env.example indexed with redaction, real .env skipped.
    update_index(project, db_dir=db_dir, embedder=embedder, include_configs=True, include_env=False)
    db = lancedb.connect(str(db_dir))
    rows = db.open_table(TABLE_NAME).to_arrow().to_pylist()
    files_indexed = {r["file_path"] for r in rows}
    assert ".env.example" in files_indexed
    assert ".env" not in files_indexed
    example_text = "\n".join(r["content"] for r in rows if r["file_path"] == ".env.example")
    assert "DB_HOST=postgres" in example_text
    assert "example_pass" not in example_text
    assert "sk-proj-" not in example_text
    assert REDACTED in example_text

    # Explicit include_env=True: real .env indexed with ALL values redacted (zero-trust).
    update_index(project, db_dir=db_dir, embedder=embedder, include_configs=True, include_env=True)
    rows_with_env = lancedb.connect(str(db_dir)).open_table(TABLE_NAME).to_arrow().to_pylist()
    env_rows = [r for r in rows_with_env if r["file_path"] == ".env"]
    assert env_rows
    env_text = "\n".join(r["content"] for r in env_rows)
    assert "CUSTOM_NON_STANDARD_VAR=***REDACTED***" in env_text
    assert "SuperSecretValue999" not in env_text
    assert "prod-db.internal" not in env_text
    assert "real_prod_password" not in env_text


def test_redact_config_url_credentials_and_extract_chunks() -> None:
    raw = "DATABASE_URL=postgres://admin:TopSecret123@db.local:5432/app\nAPP_ENV=production\n"
    redacted = redact_config_content(raw, file_path="config/app.env", is_real_env=False)
    assert "TopSecret123" not in redacted
    assert REDACTED in redacted
    assert "APP_ENV=production" in redacted

    chunks = extract_config_chunks(raw, file_path="config/app.env", is_real_env=True)
    assert len(chunks) == 1
    assert chunks[0].node_type == "config:env"
    assert "production" not in chunks[0].content


def test_v1_state_triggers_clean_v2_rebuild(tmp_path: Path) -> None:
    project = tmp_path / "mig_repo"
    project.mkdir()
    (project / "main.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")

    db_dir = project / ".lancedb_data"
    db_dir.mkdir(parents=True)
    state_path = db_dir / "index_state.json"
    state_path.write_text(
        json.dumps({"version": 1, "provider": "stub", "model": "stub-8d", "chunks": {"old": {"hash": "abc"}}}),
        encoding="utf-8",
    )

    stats = update_index(project, db_dir=db_dir, embedder=_StubEmbedder(), include_configs=False)
    assert stats.encoded_chunks >= 1
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["version"] == STATE_VERSION == 2


def test_generate_repo_map_and_mcp_centralized_search(tmp_path: Path, monkeypatch: Any) -> None:
    project = tmp_path / "map_repo"
    (project / "services").mkdir(parents=True)
    (project / "services" / "billing.py").write_text(
        "class BillingService:\n"
        "    def chargeInvoice(self, amount: int) -> int:\n"
        "        return amount\n",
        encoding="utf-8",
    )
    (project / ".env.example").write_text("STRIPE_KEY=pk_test_123\n", encoding="utf-8")

    embedder = _StubEmbedder()
    update_index(project, embedder=embedder, include_configs=True, generate_map=True)

    map_file = project / ".microindex" / "REPO_MAP.md"
    assert map_file.is_file()
    map_text = map_file.read_text(encoding="utf-8")
    assert "## Modules" in map_text
    assert "services/" in map_text
    assert "BillingService" in map_text
    assert "STRIPE_KEY" in map_text

    # Centralized MCP mode: unindexed path gives setup hint, indexed path returns formatted hits.
    unindexed = tmp_path / "not_indexed"
    unindexed.mkdir()
    msg = mcp_server.search_code("chargeInvoice", project_dir=str(unindexed))
    assert "not initialized" in msg.lower()

    monkeypatch.setattr(mcp_server, "_ensure_embedder", lambda _db_dir: embedder)
    mcp_server._TABLE_CACHE.clear()
    mcp_server._FILE_CHUNK_COUNTS_CACHE.clear()
    out = mcp_server.search_code("chargeInvoice", top_k=3, project_dir=str(project))
    assert "services/billing.py" in out
    assert "fts_text" not in out
    assert "Tip:" in out
    assert "get_code_chunk" in out


def test_search_code_footer_counts_other_chunks_and_stays_under_30_tokens(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from src.repo_map import _estimate_tokens

    project = tmp_path / "footer_repo"
    project.mkdir()
    (project / "engine.py").write_text(
        "def alpha_task(x: int) -> int:\n"
        '    """Compute the alpha pipeline value with scaling and offset."""\n'
        "    scaled = x * 2 + 1\n"
        "    return scaled\n\n"
        "def beta_task(x: int) -> int:\n"
        '    """Compute the beta pipeline value with scaling and offset."""\n'
        "    scaled = x * 3 + 2\n"
        "    return scaled\n\n"
        "def gamma_task(x: int) -> int:\n"
        '    """Compute the gamma pipeline value with scaling and offset."""\n'
        "    scaled = x * 4 + 3\n"
        "    return scaled\n\n"
        "def delta_task(x: int) -> int:\n"
        '    """Compute the delta pipeline value with scaling and offset."""\n'
        "    scaled = x * 5 + 4\n"
        "    return scaled\n",
        encoding="utf-8",
    )

    embedder = _StubEmbedder()
    update_index(project, embedder=embedder, include_configs=False)
    monkeypatch.setattr(mcp_server, "_ensure_embedder", lambda _db_dir: embedder)
    mcp_server._TABLE_CACHE.clear()
    mcp_server._FILE_CHUNK_COUNTS_CACHE.clear()

    out = mcp_server.search_code("alpha_task", top_k=1, project_dir=str(project))
    footer = out.splitlines()[-1]
    assert footer.startswith("Tip:")
    assert 'get_code_chunk(file_path="engine.py", summary_only=True)' in footer
    assert "(+3 chunks)" in footer
    assert _estimate_tokens(footer) < 30


def test_get_code_chunk_summary_only_returns_compact_skeleton(tmp_path: Path) -> None:
    project = tmp_path / "skeleton_repo"
    project.mkdir()
    (project / "service.py").write_text(
        "def trace(fn):\n"
        "    return fn\n\n"
        "@trace\n"
        "def process_payment(order_id: str, amount: int) -> bool:\n"
        "    internal_body_marker = order_id + str(amount)\n"
        "    return bool(internal_body_marker)\n\n"
        "class OrderRepository:\n"
        "    def fetch_order(self, order_id: str) -> dict:\n"
        "        secret_repo_body = {'id': order_id}\n"
        "        return secret_repo_body\n",
        encoding="utf-8",
    )

    embedder = _StubEmbedder()
    update_index(project, embedder=embedder, include_configs=False)
    mcp_server._TABLE_CACHE.clear()

    full_out = mcp_server.get_code_chunk("service.py", project_dir=str(project))
    summary_out = mcp_server.get_code_chunk(
        "service.py",
        project_dir=str(project),
        summary_only=True,
    )

    assert summary_out.startswith("service.py (")
    assert "def process_payment(order_id: str, amount: int) -> bool:" in summary_out
    assert "class OrderRepository:" in summary_out
    assert "- L" in summary_out
    assert "internal_body_marker" not in summary_out
    assert "secret_repo_body" not in summary_out
    assert len(summary_out) < len(full_out)


def test_repo_map_skips_doc_breadcrumbs_so_code_modules_fit(tmp_path: Path) -> None:
    from src.repo_map import generate_repo_map

    long_doc_scope = "docs/guide.md > " + " > ".join(f"Section {i} Very Long Title" for i in range(10))
    records = [
        {"file_path": "docs/guide.md", "node_type": "doc:markdown", "scope": long_doc_scope, "content": "# Guide", "start_line": 1},
        {"file_path": "src/core.py", "node_type": "function_definition", "scope": "run_pipeline", "content": "def run_pipeline(): pass", "start_line": 1},
        {"file_path": "tools/cli.py", "node_type": "function_definition", "scope": "main", "content": "def main(): pass", "start_line": 1},
    ]
    map_path = generate_repo_map(tmp_path, records)
    text = map_path.read_text(encoding="utf-8")
    assert "**src/**" in text
    assert "run_pipeline" in text
    assert "**tools/**" in text
    assert "Section 0 Very Long Title" not in text


def test_repo_map_filters_array_slices_underscore_keys_and_package_manifests(tmp_path: Path) -> None:
    from src.repo_map import generate_repo_map

    records = [
        {
            "file_path": "benchmarks/queries_polyglot.json",
            "node_type": "json:array_slice",
            "scope": "benchmarks/queries_polyglot.json > [0..2]",
            "content": "[]",
            "start_line": 1,
        },
        {
            "file_path": "templates/ide-configs/cursor.json",
            "node_type": "json:object",
            "scope": "templates/ide-configs/cursor.json > _description",
            "content": "{}",
            "start_line": 1,
        },
        {
            "file_path": "templates/ide-configs/cursor.json",
            "node_type": "json:object",
            "scope": "templates/ide-configs/cursor.json > full-debug",
            "content": "{}",
            "start_line": 10,
        },
        {
            "file_path": "pyproject.toml",
            "node_type": "config:toml",
            "scope": "pyproject.toml",
            "content": 'name = "microindex-mcp"\nversion = "1.0.0"\nrequires = ["hatchling"]',
            "start_line": 1,
        },
        {
            "file_path": "package.json",
            "node_type": "config:json",
            "scope": "package.json",
            "content": "name=demo-app\nversion=0.1.0",
            "start_line": 1,
        },
        {
            "file_path": ".env.example",
            "node_type": "config:env",
            "scope": ".env.example",
            "content": "OPENAI_API_KEY=***REDACTED***\n_INTERNAL_FLAG=1",
            "start_line": 1,
        },
    ]
    map_path = generate_repo_map(tmp_path, records)
    text = map_path.read_text(encoding="utf-8")
    assert "[0..2]" not in text
    assert "_description" not in text
    assert "full-debug" in text
    assert "OPENAI_API_KEY" in text
    assert "_INTERNAL_FLAG" not in text
    assert "`name`" not in text
    assert "`version`" not in text
    assert "`requires`" not in text
