"""Tests for sectional indexing of .md, .json, .yml/.yaml, and Makefile with zero-trust redaction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src import mcp_server
from src.config_indexer import (
    MAX_CONFIG_BYTES,
    REDACTED,
    extract_config_chunks,
    is_safe_config_file,
)
from src.indexer import (
    discover_source_files,
    get_file_chunks,
    search_index,
    update_index,
)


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


def _assert_exact_line_bounds(source: str, chunks: list[Any]) -> None:
    lines = source.splitlines()
    for chunk in chunks:
        s = chunk.start_line if hasattr(chunk, "start_line") else chunk["start_line"]
        e = chunk.end_line if hasattr(chunk, "end_line") else chunk["end_line"]
        content = chunk.content if hasattr(chunk, "content") else chunk["content"]
        assert 1 <= s <= e <= len(lines)
        expected = "\n".join(lines[s - 1 : e])
        assert content == expected


def test_markdown_heading_hierarchy_and_fenced_code_integrity() -> None:
    md = (
        "# MicroIndex Guide\n"
        "Intro overview.\n"
        "\n"
        "## Setup\n"
        "Install dependencies.\n"
        "\n"
        "### Quick Start\n"
        "Run the following snippet:\n"
        "\n"
        "```python\n"
        "# Not a markdown heading\n"
        "def run_setup():\n"
        "    return 'ready'\n"
        "```\n"
        "\n"
        "Another long paragraph describing configuration options and workflows in detail.\n"
        "\n"
        "## Troubleshooting\n"
        "Check logs if indexing fails.\n"
    )

    chunks = extract_config_chunks(md, file_path="README.md", max_chars=150)
    assert chunks
    assert all(c.node_type == "md_section" for c in chunks)
    _assert_exact_line_bounds(md, chunks)

    scopes = [c.scope for c in chunks]
    assert "README.md > MicroIndex Guide" in scopes
    assert "README.md > MicroIndex Guide > Setup" in scopes
    assert "README.md > MicroIndex Guide > Setup > Quick Start" in scopes
    assert "README.md > MicroIndex Guide > Troubleshooting" in scopes
    # Heading inside fenced code block must NOT create a bogus section.
    assert not any("Not a markdown heading" in sc for sc in scopes)

    # Fenced code block must remain intact inside a single chunk (never split mid-fence).
    fence_chunks = [c for c in chunks if "def run_setup():" in c.content]
    assert len(fence_chunks) == 1
    assert "```python" in fence_chunks[0].content
    assert fence_chunks[0].content.count("```") == 2


def test_json_object_and_array_sectional_chunking_with_redaction() -> None:
    package_json = (
        "{\n"
        '  "name": "demo-app",\n'
        '  "private": true,\n'
        '  "scripts": {\n'
        '    "dev": "vite",\n'
        '    "build": "vite build"\n'
        "  },\n"
        '  "secrets": {\n'
        '    "OPENAI_API_KEY": "sk-proj-supersecretvalue123456",\n'
        '    "authToken": "tok_live_987654321",\n'
        '    "sentry_dsn": "https://user:pass@sentry.io/42",\n'
        '    "db_password": "prod_db_password"\n'
        "  }\n"
        "}\n"
    )

    chunks = extract_config_chunks(package_json, file_path="package.json", max_chars=1500)
    assert all(c.node_type == "json_section" for c in chunks)
    scopes = {c.scope: c for c in chunks}
    assert "package.json > scripts" in scopes
    assert "package.json > secrets" in scopes

    scripts_chunk = scopes["package.json > scripts"]
    assert scripts_chunk.start_line == 4
    assert scripts_chunk.end_line == 7
    assert '"build": "vite build"' in scripts_chunk.content

    # Non-secret boolean literal should not be redacted.
    assert '"private": true' in scopes["package.json > private"].content

    # All secret values must be masked with ***REDACTED***.
    secrets_text = scopes["package.json > secrets"].content
    for leaked in ("sk-proj-supersecretvalue123456", "tok_live_987654321", "user:pass", "prod_db_password"):
        assert leaked not in secrets_text
    assert secrets_text.count(REDACTED) >= 4

    # Top-level JSON array batching.
    arr_json = json.dumps([{"id": i, "label": f"item-{i}"} for i in range(10)], indent=2) + "\n"
    arr_chunks = extract_config_chunks(arr_json, file_path="data/items.json", max_chars=180)
    assert len(arr_chunks) >= 2
    assert all(c.node_type == "json_section" for c in arr_chunks)
    _assert_exact_line_bounds(arr_json, arr_chunks)


def test_yaml_and_makefile_sectional_chunking_with_redaction() -> None:
    compose_yml = (
        "version: '3.9'\n"
        "\n"
        "services:\n"
        "  api:\n"
        "    image: python:3.12\n"
        "    environment:\n"
        "      - API_SECRET=my_super_secret\n"
        "      - DB_CREDENTIAL=cred_value_99\n"
        "      - PORT=8000\n"
        "\n"
        "volumes:\n"
        "  pgdata:\n"
    )

    yaml_chunks = extract_config_chunks(compose_yml, file_path="docker-compose.yml", max_chars=1500)
    assert all(c.node_type == "yaml_section" for c in yaml_chunks)
    yaml_by_scope = {c.scope: c for c in yaml_chunks}
    assert "docker-compose.yml > services" in yaml_by_scope
    assert "docker-compose.yml > volumes" in yaml_by_scope

    services_chunk = yaml_by_scope["docker-compose.yml > services"]
    assert services_chunk.start_line == 3
    assert services_chunk.end_line == 9
    assert "my_super_secret" not in services_chunk.content
    assert "cred_value_99" not in services_chunk.content
    assert f"API_SECRET={REDACTED}" in services_chunk.content
    assert f"DB_CREDENTIAL={REDACTED}" in services_chunk.content
    assert "PORT=8000" in services_chunk.content

    makefile = (
        "PYTHON := .venv/bin/python\n"
        ".PHONY: index test\n"
        "\n"
        "index:\n"
        "\t$(PYTHON) -m src.indexer\n"
        "\n"
        "test-unit:\n"
        "\t$(PYTHON) -m pytest -q\n"
    )

    mk_chunks = extract_config_chunks(makefile, file_path="Makefile", max_chars=1500)
    assert all(c.node_type == "make_target" for c in mk_chunks)
    _assert_exact_line_bounds(makefile, mk_chunks)
    mk_by_scope = {c.scope: c for c in mk_chunks}
    assert "Makefile > index" in mk_by_scope
    assert "Makefile > test-unit" in mk_by_scope
    assert "Makefile > PYTHON" not in mk_by_scope
    assert "Makefile > .PHONY" not in mk_by_scope
    assert mk_by_scope["Makefile > index"].start_line == 4
    assert mk_by_scope["Makefile > index"].end_line == 5
    assert mk_by_scope["Makefile > test-unit"].start_line == 7
    assert mk_by_scope["Makefile > test-unit"].end_line == 8


def test_discovery_allowlist_and_noise_filters(tmp_path: Path) -> None:
    project = tmp_path / "repo"
    project.mkdir()

    # Should be indexed
    (project / "README.md").write_text("# Demo\nHello\n", encoding="utf-8")
    (project / "docs").mkdir()
    (project / "docs" / "arch.md").write_text("## Architecture\nDetails\n", encoding="utf-8")
    (project / "package.json").write_text('{"name": "demo"}\n', encoding="utf-8")
    (project / "docker-compose.yml").write_text("services:\n  web:\n    image: nginx\n", encoding="utf-8")
    (project / "Makefile").write_text("build:\n\techo ok\n", encoding="utf-8")

    # Should be ignored: lockfiles, minified/audit JSON, ignored dirs, oversized dataset
    (project / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")
    (project / "composer.lock").write_text('{"packages": []}\n', encoding="utf-8")
    (project / "bundle.min.json").write_text('{"a":1}\n', encoding="utf-8")
    (project / "chats.audit.json").write_text('{"events": []}\n', encoding="utf-8")
    (project / "huge_dataset.json").write_text("[" + '"x",' * (MAX_CONFIG_BYTES // 3) + '"y"]', encoding="utf-8")
    (project / ".hidden.json").write_text('{"token": "secret"}\n', encoding="utf-8")

    for ignored_dir in ("node_modules", "dist", ".lancedb_data"):
        d = project / ignored_dir
        d.mkdir()
        (d / "ignored.json").write_text('{"ok": false}\n', encoding="utf-8")
        (d / "README.md").write_text("# Ignored\n", encoding="utf-8")

    assert not is_safe_config_file(project / "huge_dataset.json")
    assert not is_safe_config_file(project / "package-lock.json")
    assert not is_safe_config_file(project / "composer.lock")
    assert not is_safe_config_file(project / "bundle.min.json")
    assert not is_safe_config_file(project / "chats.audit.json")

    discovered = {p.relative_to(project).as_posix() for p in discover_source_files(project)}
    assert {"README.md", "docs/arch.md", "package.json", "docker-compose.yml", "Makefile"} <= discovered
    for excluded in (
        "package-lock.json",
        "composer.lock",
        "bundle.min.json",
        "chats.audit.json",
        "huge_dataset.json",
        ".hidden.json",
        "node_modules/ignored.json",
        "dist/README.md",
        ".lancedb_data/ignored.json",
    ):
        assert excluded not in discovered


def test_end_to_end_search_code_and_get_code_chunk_for_docs_and_configs(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    project = tmp_path / "full_repo"
    project.mkdir()

    (project / "README.md").write_text(
        "# Project Alpha\n"
        "Overview.\n"
        "\n"
        "## Deployment Pipeline\n"
        "Use blue-green rollout via deploy-prod target.\n",
        encoding="utf-8",
    )
    (project / "package.json").write_text(
        "{\n"
        '  "name": "alpha-ui",\n'
        '  "scripts": {\n'
        '    "typecheck": "tsc --noEmit"\n'
        "  },\n"
        '  "api_token": "ghp_1234567890abcdef1234567890"\n'
        "}\n",
        encoding="utf-8",
    )
    (project / "docker-compose.yml").write_text(
        "services:\n"
        "  worker:\n"
        "    image: alpha-worker:latest\n"
        "    environment:\n"
        "      REDIS_PASSWORD: top_secret_redis_pw\n",
        encoding="utf-8",
    )
    (project / "Makefile").write_text(
        "deploy-prod:\n"
        "\t./scripts/release.sh --env=production\n",
        encoding="utf-8",
    )
    (project / "package-lock.json").write_text('{"name": "alpha-ui"}\n', encoding="utf-8")

    embedder = _StubEmbedder()
    db_dir = project / ".lancedb_data"
    stats = update_index(project, db_dir=db_dir, embedder=embedder, include_configs=True)
    assert stats.total_files == 4
    assert stats.total_chunks >= 4

    # search_index finds exact sections across README.md, package.json, docker-compose.yml, Makefile.
    md_hits = search_index(project, "Deployment Pipeline rollout", top_k=3, db_dir=db_dir, embedder=embedder)
    assert any(h["file_path"] == "README.md" and h["node_type"] == "md_section" and h["start_line"] == 4 for h in md_hits)

    json_hits = search_index(project, "typecheck tsc noEmit", top_k=3, db_dir=db_dir, embedder=embedder)
    assert any(h["file_path"] == "package.json" and h["node_type"] == "json_section" and h["start_line"] == 3 for h in json_hits)

    yml_hits = search_index(project, "alpha-worker REDIS_PASSWORD", top_k=3, db_dir=db_dir, embedder=embedder)
    assert any(h["file_path"] == "docker-compose.yml" and h["node_type"] == "yaml_section" for h in yml_hits)

    mk_hits = search_index(project, "deploy-prod release.sh", top_k=3, db_dir=db_dir, embedder=embedder)
    assert any(h["file_path"] == "Makefile" and h["node_type"] == "make_target" and h["start_line"] == 1 for h in mk_hits)

    # get_file_chunks & MCP get_code_chunk return sections cleanly with redacted secrets.
    pkg_chunks = get_file_chunks(project, "package.json", node_type="", db_dir=db_dir)
    assert pkg_chunks
    pkg_combined = "\n".join(c["content"] for c in pkg_chunks)
    assert "ghp_1234567890abcdef1234567890" not in pkg_combined
    assert REDACTED in pkg_combined

    yml_chunks = get_file_chunks(project, "docker-compose.yml", node_type="", db_dir=db_dir)
    assert yml_chunks
    assert "top_secret_redis_pw" not in yml_chunks[0]["content"]
    assert REDACTED in yml_chunks[0]["content"]

    monkeypatch.setattr(mcp_server, "_ensure_embedder", lambda _db_dir: embedder)
    mcp_server._TABLE_CACHE.clear()
    for target_file, expected_type in (
        ("README.md", "md_section"),
        ("package.json", "json_section"),
        ("docker-compose.yml", "yaml_section"),
        ("Makefile", "make_target"),
    ):
        mcp_out = mcp_server.get_code_chunk(file_path=target_file, node_type="", project_dir=str(project))
        assert expected_type in mcp_out
        assert target_file in mcp_out
