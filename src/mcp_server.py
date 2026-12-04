"""Minimalist FastMCP stdio server exposing search_code and get_code_chunk."""

from __future__ import annotations

import argparse
import os
import sys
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

_STATE: dict[str, Any] = {
    "project_dir": None,
    "db_dir": None,
    "table": None,
    "embedder": None,
}


def configure_server(
    project_dir: str | Path | None = None,
    db_dir: str | Path | None = None,
) -> None:
    """Configure target project and LanceDB directory and reset lazy caches."""
    resolved_project = resolve_project_dir(project_dir)
    resolved_db = resolve_db_dir(resolved_project, db_dir)
    _STATE["project_dir"] = resolved_project
    _STATE["db_dir"] = resolved_db
    _STATE["table"] = None
    _STATE["embedder"] = None


def _ensure_initialized() -> tuple[Path, Any, EmbeddingProvider]:
    if _STATE["db_dir"] is None:
        configure_server()

    db_dir: Path = _STATE["db_dir"]
    if _STATE["table"] is None:
        if not db_dir.is_dir():
            raise FileNotFoundError(
                f"LanceDB directory not found at {db_dir}. "
                "Run `microindex-index --project <path>` or `make index TARGET=<path>` first."
            )
        db = lancedb.connect(str(db_dir))
        table = _open_table_or_none(db, TABLE_NAME)
        if table is None:
            raise FileNotFoundError(
                f"Table '{TABLE_NAME}' not found in {db_dir}. "
                "Run `microindex-index --project <path>` or `make index TARGET=<path>` first."
            )
        _STATE["table"] = table

    if _STATE["embedder"] is None:
        index_state = _load_state(db_dir / "index_state.json")
        provider = os.getenv("MICROINDEX_EMBEDDING_PROVIDER") or index_state.get("provider") or "local"
        model = os.getenv("MICROINDEX_EMBEDDING_MODEL") or index_state.get("model") or None
        _STATE["embedder"] = create_embedding_provider(provider=provider, model=model)

    return db_dir, _STATE["table"], _STATE["embedder"]


@mcp.tool()
def search_code(query: str, top_k: int = 5) -> str:
    """Semantic AST code search. Always call this before reading files or running grep."""
    if not query or not query.strip():
        return "Query must not be empty."

    try:
        db_dir, table, embedder = _ensure_initialized()
        hits = search_index(
            query=query,
            top_k=max(1, min(int(top_k), 25)),
            db_dir=db_dir,
            embedder=embedder,
            table=table,
        )
    except Exception as exc:
        return f"MicroIndex error: {exc}"

    if not hits:
        return f"No code chunks matched query: {query}"

    sections: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        header = (
            f"[{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
            f"({hit['node_type']}, score={hit['score']})"
        )
        sections.append(f"{header}\n```\n{hit['content']}\n```")
    return "\n\n".join(sections)


@mcp.tool()
def get_code_chunk(file_path: str, node_type: str = "") -> str:
    """Retrieve indexed AST chunks for a known file path instead of reading the whole file."""
    if not file_path or not file_path.strip():
        return "file_path must not be empty."

    try:
        db_dir, table, _ = _ensure_initialized()
        chunks = get_file_chunks(
            file_path=file_path,
            node_type=node_type,
            db_dir=db_dir,
            table=table,
        )
    except Exception as exc:
        return f"MicroIndex error: {exc}"

    if not chunks:
        filter_msg = f" with node_type containing '{node_type}'" if node_type.strip() else ""
        return f"No indexed AST chunks found for '{file_path}'{filter_msg}."

    sections: list[str] = []
    for chunk in chunks:
        header = (
            f"{chunk['file_path']}:{chunk['start_line']}-{chunk['end_line']} "
            f"({chunk['node_type']})"
        )
        sections.append(f"{header}\n```\n{chunk['content']}\n```")
    return "\n\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MicroIndex FastMCP stdio server.")
    parser.add_argument(
        "--project",
        default=None,
        help="Target project directory (default: MICROINDEX_PROJECT_DIR or cwd).",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="LanceDB directory (default: INDEXER_DATA_DIR or <project>/.lancedb_data).",
    )
    args, _unknown = parser.parse_known_args(argv)
    configure_server(project_dir=args.project, db_dir=args.db_dir)
    mcp.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
