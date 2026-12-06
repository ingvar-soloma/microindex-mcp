"""Minimalist FastMCP stdio server exposing search_code and get_code_chunk.

Supports both single-project mode (via INDEXER_DATA_DIR / --project) and centralized
multi-project mode (pass `project_dir` to search_code / get_code_chunk).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python /path/to/microindex-mcp/src/mcp_server.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import lancedb
from fastmcp import FastMCP

from src.embeddings import EmbeddingProvider, create_embedding_provider
from src.indexer import (
    TABLE_NAME,
    _load_state,
    _open_table_or_none,
    get_file_chunks,
    resolve_db_dir,
    resolve_project_dir,
    search_index,
)

mcp = FastMCP("microindex-mcp")

_DEFAULT_CONFIG: dict[str, Path | None] = {
    "project_dir": None,
    "db_dir": None,
}
_TABLE_CACHE: dict[Path, tuple[Any, int | None]] = {}
_FILE_CHUNK_COUNTS_CACHE: dict[Path, tuple[dict[str, int], int | None]] = {}
_EMBEDDER_CACHE: dict[tuple[str, str], EmbeddingProvider] = {}
AUDIT_LOG = Path.home() / ".gemini" / "antigravity" / "microindex_audit.jsonl"


def _log_mcp_call(tool: str, args: dict[str, Any], result: str) -> None:
    """Append a lightweight JSONL telemetry entry for an MCP tool call."""
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tool": tool,
            "args": args,
            "est_tokens": len(result) // 4,
        }
        with AUDIT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def configure_server(
    project_dir: str | Path | None = None,
    db_dir: str | Path | None = None,
) -> None:
    """Configure default target project and LanceDB directory and reset lazy caches."""
    resolved_project = resolve_project_dir(project_dir)
    resolved_db = resolve_db_dir(resolved_project, db_dir)
    _DEFAULT_CONFIG["project_dir"] = resolved_project
    _DEFAULT_CONFIG["db_dir"] = resolved_db
    _TABLE_CACHE.clear()
    _FILE_CHUNK_COUNTS_CACHE.clear()


def _resolve_target(project_dir: str = "") -> tuple[Path, Path]:
    if project_dir and project_dir.strip():
        resolved_project = Path(project_dir).expanduser().resolve()
        return resolved_project, resolved_project / ".lancedb_data"

    if _DEFAULT_CONFIG["db_dir"] is None or _DEFAULT_CONFIG["project_dir"] is None:
        configure_server()
    assert _DEFAULT_CONFIG["project_dir"] is not None
    assert _DEFAULT_CONFIG["db_dir"] is not None
    return _DEFAULT_CONFIG["project_dir"], _DEFAULT_CONFIG["db_dir"]


def _not_initialized_message(target_project: Path, db_dir: Path) -> str:
    return (
        f"MicroIndex is not initialized for '{target_project}' (missing {db_dir}).\n"
        "Ask the user if they want to index this repository with MicroIndex. "
        "If confirmed, have them run (or run once without polling):\n"
        f'  make -C "{_REPO_ROOT}" index TARGET="{target_project}"\n'
        f"and add `.lancedb_data/` to `{target_project}/.gitignore`."
    )


def _state_mtime_ns(db_dir: Path) -> int | None:
    state_path = db_dir / "index_state.json"
    try:
        return state_path.stat().st_mtime_ns
    except OSError:
        return None


def _ensure_table(project_dir: str = "") -> tuple[Path, Any]:
    target_project, db_dir = _resolve_target(project_dir)
    current_mtime = _state_mtime_ns(db_dir)

    cached = _TABLE_CACHE.get(db_dir)
    if cached is not None:
        cached_table, cached_mtime = cached
        if current_mtime is not None and cached_mtime == current_mtime:
            return db_dir, cached_table

    if not db_dir.is_dir():
        _TABLE_CACHE.pop(db_dir, None)
        raise FileNotFoundError(_not_initialized_message(target_project, db_dir))
    db = lancedb.connect(str(db_dir))
    table = _open_table_or_none(db, TABLE_NAME)
    if table is None:
        _TABLE_CACHE.pop(db_dir, None)
        raise FileNotFoundError(_not_initialized_message(target_project, db_dir))
    _TABLE_CACHE[db_dir] = (table, current_mtime)
    return db_dir, table


def _ensure_embedder(db_dir: Path) -> EmbeddingProvider:
    index_state = _load_state(db_dir / "index_state.json")
    env_provider = os.getenv("MICROINDEX_EMBEDDING_PROVIDER", "").strip().lower()
    state_provider = str(index_state.get("provider") or "").strip().lower()
    provider = env_provider or state_provider or "local"
    model = (
        os.getenv("MICROINDEX_EMBEDDING_MODEL", "").strip()
        or (index_state.get("model") if not env_provider or env_provider == state_provider else "")
        or ""
    )
    cache_key = (str(provider), str(model))
    embedder = _EMBEDDER_CACHE.get(cache_key)
    if embedder is None:
        embedder = create_embedding_provider(provider=provider, model=model or None)
        _EMBEDDER_CACHE[cache_key] = embedder
    return embedder


def _ensure_initialized(project_dir: str = "") -> tuple[Path, Any, EmbeddingProvider]:
    db_dir, table = _ensure_table(project_dir)
    embedder = _ensure_embedder(db_dir)
    return db_dir, table, embedder


_SIGNATURE_PREFIXES = (
    "def ",
    "async def ",
    "class ",
    "function ",
    "async function ",
    "export ",
    "public ",
    "private ",
    "protected ",
    "func ",
    "interface ",
    "type ",
    "const ",
    "let ",
    "var ",
    "struct ",
    "enum ",
    "trait ",
    "impl ",
)


def _get_file_chunk_counts(db_dir: Path) -> dict[str, int]:
    """Return cached per-file chunk counts from index_state.json."""
    current_mtime = _state_mtime_ns(db_dir)
    cached = _FILE_CHUNK_COUNTS_CACHE.get(db_dir)
    if cached is not None and current_mtime is not None and cached[1] == current_mtime:
        return cached[0]

    state = _load_state(db_dir / "index_state.json")
    chunks = state.get("chunks")
    counts: dict[str, int] = {}
    if isinstance(chunks, dict):
        for meta in chunks.values():
            if isinstance(meta, dict):
                fp = meta.get("file_path")
                if isinstance(fp, str) and fp:
                    counts[fp] = counts.get(fp, 0) + 1
    _FILE_CHUNK_COUNTS_CACHE[db_dir] = (counts, current_mtime)
    return counts


def _build_search_footer(hits: list[dict[str, Any]], db_dir: Path) -> str:
    """Build a compact 1-line (<30 tokens) tip pointing to get_code_chunk."""
    returned_per_file: dict[str, int] = {}
    for hit in hits:
        fp = str(hit.get("file_path") or "")
        if fp:
            returned_per_file[fp] = returned_per_file.get(fp, 0) + 1
    if not returned_per_file:
        return ""

    total_per_file = _get_file_chunk_counts(db_dir)
    with_more = [
        (fp, total_per_file[fp] - ret)
        for fp, ret in returned_per_file.items()
        if total_per_file.get(fp, 0) > ret
    ]

    if not with_more:
        first_fp = next(iter(returned_per_file))
        return (
            f'Tip: use get_code_chunk(file_path="{first_fp}", summary_only=True) '
            "instead of full read_file."
        )

    if len(with_more) == 1:
        fp, more = with_more[0]
        return (
            f'Tip: get_code_chunk(file_path="{fp}", summary_only=True) '
            f"(+{more} chunks) instead of full read_file."
        )

    prefix = "Tip: get_code_chunk(..., summary_only=True) for more: "
    parts: list[str] = []
    budget = 105 - len(prefix)
    used = 0
    for fp, more in with_more:
        item = f"{fp} (+{more})"
        sep = 2 if parts else 0
        if parts and used + sep + len(item) > budget:
            break
        parts.append(item)
        used += sep + len(item)
    return prefix + ", ".join(parts)


def _extract_chunk_signature(content: str, max_len: int = 100) -> str:
    """Return a compact single-line signature/header for summary_only output."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return ""
    chosen = lines[0]
    if chosen.startswith("@"):
        for candidate in lines[1:6]:
            if candidate.startswith(_SIGNATURE_PREFIXES):
                chosen = candidate
                break
    if len(chosen) > max_len:
        chosen = chosen[: max_len - 3].rstrip() + "..."
    return chosen


@mcp.tool()
def search_code(query: str, top_k: int = 5, project_dir: str = "") -> str:
    """Semantic AST code search. Pass project_dir when using a centralized MCP across repos."""
    if not query or not query.strip():
        return "Query must not be empty."

    try:
        db_dir, table, embedder = _ensure_initialized(project_dir)
        hits = search_index(
            query=query,
            top_k=max(1, min(int(top_k), 25)),
            db_dir=db_dir,
            embedder=embedder,
            table=table,
        )
    except FileNotFoundError as exc:
        return str(exc)
    except Exception as exc:
        return f"MicroIndex error: {exc}"

    if not hits:
        response = f"No code chunks matched query: {query}"
        _log_mcp_call(
            "search_code",
            {"query": query, "top_k": top_k, "project_dir": project_dir},
            response,
        )
        return response

    sections: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        scope_part = f"scope={hit['scope']}, " if hit.get("scope") else ""
        header = (
            f"[{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
            f"({scope_part}{hit['node_type']}, score={hit['score']})"
        )
        sections.append(f"{header}\n```\n{hit['content']}\n```")
    footer = _build_search_footer(hits, db_dir)
    if footer:
        sections.append(footer)
    response = "\n\n".join(sections)
    _log_mcp_call(
        "search_code",
        {"query": query, "top_k": top_k, "project_dir": project_dir},
        response,
    )
    return response


@mcp.tool()
def get_code_chunk(
    file_path: str,
    node_type: str = "",
    project_dir: str = "",
    summary_only: bool = False,
) -> str:
    """Retrieve indexed AST chunks for a known file path instead of reading the whole file.
    Pass summary_only=True to get a compact skeleton (signatures + line ranges) first.
    """
    if not file_path or not file_path.strip():
        return "file_path must not be empty."

    try:
        db_dir, table = _ensure_table(project_dir)
        chunks = get_file_chunks(
            file_path=file_path,
            node_type=node_type,
            db_dir=db_dir,
            table=table,
        )
    except FileNotFoundError as exc:
        return str(exc)
    except Exception as exc:
        return f"MicroIndex error: {exc}"

    if not chunks:
        filter_msg = f" with node_type containing '{node_type}'" if node_type.strip() else ""
        response = f"No indexed AST chunks found for '{file_path}'{filter_msg}."
        _log_mcp_call(
            "get_code_chunk",
            {
                "file_path": file_path,
                "node_type": node_type,
                "project_dir": project_dir,
                "summary_only": summary_only,
            },
            response,
        )
        return response

    if summary_only:
        lines = [f"{chunks[0]['file_path']} ({len(chunks)} chunks):"]
        for chunk in chunks:
            scope_tag = f" {chunk['scope']}" if chunk.get("scope") else ""
            sig = _extract_chunk_signature(chunk["content"])
            lines.append(
                f"- L{chunk['start_line']}-{chunk['end_line']} [{chunk['node_type']}]{scope_tag}: {sig}"
            )
        response = "\n".join(lines)
    else:
        sections: list[str] = []
        for chunk in chunks:
            scope_part = f"scope={chunk['scope']}, " if chunk.get("scope") else ""
            header = (
                f"{chunk['file_path']}:{chunk['start_line']}-{chunk['end_line']} "
                f"({scope_part}{chunk['node_type']})"
            )
            sections.append(f"{header}\n```\n{chunk['content']}\n```")
        response = "\n\n".join(sections)
    _log_mcp_call(
        "get_code_chunk",
        {
            "file_path": file_path,
            "node_type": node_type,
            "project_dir": project_dir,
            "summary_only": summary_only,
        },
        response,
    )
    return response


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MicroIndex FastMCP stdio server.")
    parser.add_argument(
        "--project",
        default=None,
        help="Default target project directory (default: MICROINDEX_PROJECT_DIR or cwd).",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="Default LanceDB directory (default: INDEXER_DATA_DIR or <project>/.lancedb_data).",
    )
    args, _unknown = parser.parse_known_args(argv)
    configure_server(project_dir=args.project, db_dir=args.db_dir)
    mcp.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
