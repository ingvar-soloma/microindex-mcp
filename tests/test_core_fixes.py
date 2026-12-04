"""Unit tests covering indexer, AST extractors, MCP server, embeddings, and benchmarks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import lancedb
import tiktoken

from benchmarks.generate_queries import _parse_llm_json
from benchmarks.run_benchmark import _prepare_baseline_corpus
from benchmarks.share_card import render_anonymized_markdown, render_social_post
from src import mcp_server
from src.embeddings import EmbeddingProvider, GeminiEmbeddingProvider, _sanitize_url
from src.indexer import TABLE_NAME, _open_table_or_none, get_file_chunks, update_index
from src.languages.python_lang import PythonExtractor
from src.languages.vue_lang import VueExtractor


class _StubEmbedder(EmbeddingProvider):
    """Fast deterministic 8-dim embedder for offline unit tests."""

    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def model_name(self) -> str:
        return "stub-8d"

    @property
    def dimension(self) -> int:
        return 8

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            out.append([b / 255.0 for b in digest[:8]])
        return out


def test_gemini_provider_uses_header_and_default_model() -> None:
    provider = GeminiEmbeddingProvider(api_key="AIza-secret-test-key")
    assert provider.model_name == "gemini-embedding-2"
    assert _sanitize_url("https://example.com/v1?key=SECRET") == "https://example.com/v1"

    captured: dict[str, Any] = {}

    def _fake_post(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 60.0) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers or {}
        return {"embeddings": [{"values": [0.1, 0.2, 0.3]}]}

    with patch("src.embeddings._http_post_json", side_effect=_fake_post):
        vecs = provider.embed(["hello"])

    assert vecs == [[0.1, 0.2, 0.3]]
    assert "AIza-secret-test-key" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "AIza-secret-test-key"


def test_oversized_single_line_is_split_within_max_chars() -> None:
    extractor = PythonExtractor()
    long_line = 'DATA = "' + ("x" * 3500) + '"\n'
    chunks = extractor.extract(long_line, file_path="big_line.py", max_chars=1500)
    assert len(chunks) >= 3
    assert all(len(c.content) <= 1500 for c in chunks)
    assert all(c.start_line == 1 and c.end_line == 1 for c in chunks)


def test_vue_oversized_style_and_tsx_script() -> None:
    extractor = VueExtractor()
    style_body = "\n".join(f".cls-{i} {{ color: #112233; padding: {i}px; }}" for i in range(80))
    script_body = "\n".join(
        f"export function renderItem{i}(label: string) {{ return <div data-id={i}>{{label}}</div>; }}"
        for i in range(25)
    )
    vue_source = (
        "<template><div>Hello</div></template>\n"
        f'<script lang="tsx">\n{script_body}\n</script>\n'
        f"<style scoped>\n{style_body}\n</style>\n"
    )
    chunks = extractor.extract(vue_source, file_path="Comp.vue", max_chars=1500)
    assert any(c.node_type == "vue_style" for c in chunks), "Oversized <style> should be split, not dropped"
    assert any(c.node_type.startswith("vue_script:") for c in chunks)
    assert all(len(c.content) <= 1500 for c in chunks)


def test_incremental_line_shift_updates_lines_without_reencode(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    src_file = project / "service.py"
    src_file.write_text(
        "def alpha(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def beta_long_function_name(value: int) -> int:\n"
        "    total = value * 2\n"
        "    if total > 10:\n"
        "        return total - 1\n"
        "    return total + 5\n",
        encoding="utf-8",
    )

    embedder = _StubEmbedder()
    db_dir = tmp_path / ".lancedb_data"
    first = update_index(project, db_dir=db_dir, embedder=embedder)
    assert first.encoded_chunks >= 1

    before = [c for c in get_file_chunks(project, "service.py", db_dir=db_dir) if "beta_long_function_name" in c["content"]]
    assert len(before) == 1
    old_start = before[0]["start_line"]

    # Insert 5 comment lines above beta_long_function_name without changing beta's body.
    src_file.write_text(
        "# shift 1\n# shift 2\n# shift 3\n# shift 4\n# shift 5\n"
        + src_file.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    second = update_index(project, db_dir=db_dir, embedder=embedder)
    after = [c for c in get_file_chunks(project, "service.py", db_dir=db_dir) if "beta_long_function_name" in c["content"]]
    assert len(after) == 1
    assert after[0]["start_line"] == old_start + 5
    # beta_long_function_name itself did not need re-encoding (only the new header/alpha chunk changed).
    assert second.unchanged_chunks >= 1


def test_rebuild_empty_project_drops_stale_table(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    f = project / "app.py"
    f.write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")

    embedder = _StubEmbedder()
    db_dir = tmp_path / ".lancedb_data"
    update_index(project, db_dir=db_dir, embedder=embedder)
    assert _open_table_or_none(lancedb.connect(str(db_dir)), TABLE_NAME) is not None

    f.unlink()
    update_index(project, db_dir=db_dir, embedder=embedder, rebuild=True)
    assert _open_table_or_none(lancedb.connect(str(db_dir)), TABLE_NAME) is None


def test_storage_cache_dirs_and_path_normalization(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    (project / "src" / "storage").mkdir(parents=True)
    (project / "app" / "cache").mkdir(parents=True)
    (project / "src" / "storage" / "s3.py").write_text("def put_object(k: str) -> bool:\n    return bool(k)\n", encoding="utf-8")
    (project / "app" / "cache" / "redis.py").write_text("def get_key(k: str) -> str:\n    return k\n", encoding="utf-8")

    db_dir = tmp_path / ".lancedb_data"
    stats = update_index(project, db_dir=db_dir, embedder=_StubEmbedder())
    assert stats.total_files == 2

    chunks = get_file_chunks(project, "  ./src\\storage\\s3.py", db_dir=db_dir)
    assert len(chunks) == 1
    assert chunks[0]["file_path"] == "src/storage/s3.py"


def test_mcp_get_code_chunk_skips_embedder_and_refreshes_table(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    target_file = project / "mod.py"
    target_file.write_text("def v1_func() -> int:\n    return 1\n", encoding="utf-8")

    embedder = _StubEmbedder()
    update_index(project, embedder=embedder)

    mcp_server._TABLE_CACHE.clear()
    mcp_server._EMBEDDER_CACHE.clear()

    with patch("src.mcp_server.create_embedding_provider", side_effect=AssertionError("Embedder should not be created")):
        out1 = mcp_server.get_code_chunk("mod.py", project_dir=str(project))
    assert "v1_func" in out1

    # Re-index externally with updated code and verify MCP server refreshes cached table.
    target_file.write_text("def v2_func() -> int:\n    return 2\n", encoding="utf-8")
    update_index(project, embedder=embedder, rebuild=True)

    with patch("src.mcp_server.create_embedding_provider", side_effect=AssertionError("Embedder should not be created")):
        out2 = mcp_server.get_code_chunk("mod.py", project_dir=str(project))
    assert "v2_func" in out2


def test_benchmark_handles_tiktoken_special_tokens(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    special_file = project / "prompts.py"
    special_file.write_text('PROMPT = "Use <|endoftext|> and <|fim_prefix|> markers"\n', encoding="utf-8")

    encoding = tiktoken.get_encoding("o200k_base")
    corpus, total = _prepare_baseline_corpus(project, [special_file], encoding)
    assert len(corpus) == 1
    assert total > 0


def test_share_card_provider_and_top_k_labels() -> None:
    report = {
        "summary": {
            "microindex_version": "v1.0-lite",
            "provider": "gemini",
            "model": "gemini-embedding-2",
            "top_k": 10,
            "num_queries": 2,
            "total_files": 10,
            "total_chunks": 100,
            "hit_at_5": 0.9,
            "mrr": 0.85,
            "avg_chunk_precision": 0.4,
            "latency_avg_ms": 12.3,
            "latency_p50_ms": 11.0,
            "latency_p95_ms": 15.0,
            "avg_ast_tokens_per_query": 500.0,
            "avg_baseline_tokens_per_query": 5000.0,
            "token_savings_pct": 90.0,
        },
        "per_query": [],
    }
    post = render_social_post(report)
    md = render_anonymized_markdown(report)
    assert "Hit@10" in post
    assert "Hit@10" in md
    assert "gemini / gemini-embedding-2" in post
    assert "100% local" not in post


def test_mcp_env_provider_override_does_not_leak_state_model(tmp_path: Path, monkeypatch: Any) -> None:
    db_dir = tmp_path / ".lancedb_data"
    db_dir.mkdir()
    (db_dir / "index_state.json").write_text(
        '{"provider": "ollama", "model": "nomic-embed-text"}',
        encoding="utf-8",
    )
    mcp_server._EMBEDDER_CACHE.clear()
    monkeypatch.setenv("MICROINDEX_EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv("MICROINDEX_EMBEDDING_MODEL", raising=False)

    captured: dict[str, Any] = {}

    def _fake_create(provider: str | None = None, model: str | None = None) -> EmbeddingProvider:
        captured["provider"] = provider
        captured["model"] = model
        return _StubEmbedder()

    with patch("src.mcp_server.create_embedding_provider", side_effect=_fake_create):
        mcp_server._ensure_embedder(db_dir)

    assert captured["provider"] == "local"
    assert captured["model"] is None


def test_mcp_table_cache_ignores_missing_state_mtime(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    (project / "a.py").write_text("def a() -> int:\n    return 1\n", encoding="utf-8")
    update_index(project, embedder=_StubEmbedder())

    state_file = project / ".lancedb_data" / "index_state.json"
    state_file.unlink()
    mcp_server._TABLE_CACHE.clear()

    _, first_table = mcp_server._ensure_table(str(project))
    _, second_table = mcp_server._ensure_table(str(project))
    assert first_table is not second_table


def test_generate_queries_strips_markdown_json_fences() -> None:
    parsed = _parse_llm_json('```json\n{"query": "find auth", "expected_terms": ["login"]}\n```')
    assert parsed["query"] == "find auth"
    assert parsed["expected_terms"] == ["login"]
