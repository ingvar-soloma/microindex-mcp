"""Incremental AST-chunking indexer and LanceDB vector store for MicroIndex MCP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lancedb

from src.config_indexer import (
    MAX_CONFIG_BYTES,
    extract_config_chunks,
    is_env_file,
    is_safe_config_file,
)
from src.embeddings import EmbeddingProvider, create_embedding_provider
from src.languages.registry import get_extractor
from src.repo_map import generate_repo_map

TABLE_NAME = "code_chunks"
DEFAULT_MAX_CHARS = 1500
STATE_VERSION = 2

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "vendor",
        "dist",
        "build",
        ".venv",
        "venv",
        ".lancedb_data",
        "__pycache__",
    }
)


@dataclass(slots=True)
class IndexStats:
    """Summary metrics returned by an indexing run."""

    project_dir: str
    db_dir: str
    state_file: str
    provider: str
    model: str
    total_files: int
    total_chunks: int
    encoded_chunks: int
    deleted_chunks: int
    unchanged_chunks: int
    languages_indexed: dict[str, int]
    elapsed_ms: float


def resolve_project_dir(project_dir: str | Path | None = None) -> Path:
    """Resolve the target project root directory."""
    raw = project_dir or os.getenv("MICROINDEX_PROJECT_DIR") or os.getcwd()
    return Path(raw).expanduser().resolve()


def resolve_db_dir(
    project_dir: str | Path | None = None,
    db_dir: str | Path | None = None,
) -> Path:
    """Resolve LanceDB data directory: explicit db_dir > INDEXER_DATA_DIR > <project>/.lancedb_data."""
    if db_dir is not None and str(db_dir).strip():
        return Path(db_dir).expanduser().resolve()
    env_dir = os.getenv("INDEXER_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return resolve_project_dir(project_dir) / ".lancedb_data"


def resolve_state_file(db_dir: Path, state_file: str | Path | None = None) -> Path:
    """Resolve incremental index state path (defaults to <db_dir>/index_state.json)."""
    if state_file is not None and str(state_file).strip():
        return Path(state_file).expanduser().resolve()
    return db_dir / "index_state.json"


def _is_ignored_dir(dir_name: str) -> bool:
    return dir_name in IGNORED_DIRS or dir_name.startswith(".")


def _has_ignored_part(rel_path: Path, *, allow_dot_file: bool = False) -> bool:
    for part in rel_path.parts[:-1]:
        if _is_ignored_dir(part):
            return True
    if allow_dot_file:
        return False
    return rel_path.name.startswith(".")


def _is_indexable_file(
    full_path: Path,
    rel_path: Path,
    *,
    include_configs: bool,
    include_env: bool,
    max_config_bytes: int = MAX_CONFIG_BYTES,
) -> bool:
    if not full_path.is_file():
        return False
    if include_env and is_env_file(full_path):
        return True
    if include_configs and is_safe_config_file(full_path, rel_path, max_bytes=max_config_bytes):
        return True
    if rel_path.name.startswith("."):
        return False
    return get_extractor(full_path) is not None


def discover_source_files(
    project_dir: Path,
    *,
    include_configs: bool = True,
    include_env: bool = False,
    max_config_bytes: int = MAX_CONFIG_BYTES,
) -> list[Path]:
    """Walk project_dir returning sorted supported source & config files, respecting .gitignore."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(project_dir), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        proc = None

    if proc is not None and proc.returncode == 0:
        files: list[Path] = []
        for raw_rel in proc.stdout.split("\0"):
            if not raw_rel:
                continue
            rel = Path(raw_rel)
            if _has_ignored_part(rel, allow_dot_file=True):
                continue
            full_path = project_dir / rel
            if _is_indexable_file(
                full_path,
                rel,
                include_configs=include_configs,
                include_env=include_env,
                max_config_bytes=max_config_bytes,
            ):
                files.append(full_path)
        if include_env:
            for candidate in project_dir.iterdir():
                if candidate.is_file() and is_env_file(candidate):
                    files.append(candidate)
        return sorted(set(files))

    files = []
    for root, dirs, filenames in os.walk(project_dir):
        dirs[:] = sorted(d for d in dirs if not _is_ignored_dir(d))
        root_path = Path(root)
        for fname in sorted(filenames):
            full_path = root_path / fname
            rel = full_path.relative_to(project_dir)
            if _is_indexable_file(
                full_path,
                rel,
                include_configs=include_configs,
                include_env=include_env,
                max_config_bytes=max_config_bytes,
            ):
                files.append(full_path)
    return sorted(set(files))


def tokenize_for_fts(text: str) -> str:
    """Expand camelCase, snake_case, and dot.case identifiers for BM25 FTS matching."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        tokens.append(raw)
        camel_split = _CAMEL_BOUNDARY_RE.sub(
            lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}",
            raw,
        )
        parts = re.split(r"[_./:-]+|\s+", camel_split)
        for part in parts:
            lowered = part.strip().lower()
            if lowered and lowered != raw.lower():
                tokens.append(lowered)
    return " ".join(tokens)


def build_fts_text(
    file_path: str,
    content: str,
    scope: str = "",
    node_type: str = "",
) -> str:
    """Build normalized FTS text combining path, scope, node type, and split code tokens."""
    header = " ".join(part for part in (file_path, scope, node_type) if part)
    return tokenize_for_fts(f"{header}\n{content}")


def _ensure_fts_index(table: Any) -> None:
    """Create or refresh the native LanceDB FTS index on fts_text."""
    try:
        from lancedb.index import FTS

        table.create_index("fts_text", config=FTS(), replace=True)
    except Exception:
        try:
            table.create_fts_index("fts_text", use_tantivy=False, replace=True)
        except Exception:
            pass


def _compute_chunk_hash(rel_path: str, content: str, scope: str = "") -> str:
    payload = f"{rel_path}:{scope}:{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _open_table_or_none(db: lancedb.DBConnection, table_name: str = TABLE_NAME) -> Any | None:
    try:
        return db.open_table(table_name)
    except Exception:
        return None


def _load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    try:
        with state_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
    tmp_path.replace(state_path)


def _delete_ids(table: Any, chunk_ids: list[str]) -> None:
    batch_size = 200
    for idx in range(0, len(chunk_ids), batch_size):
        batch = chunk_ids[idx : idx + batch_size]
        escaped = ", ".join("'" + cid.replace("'", "''") + "'" for cid in batch)
        table.delete(f"id IN ({escaped})")


def _fetch_vectors_by_ids(table: Any, chunk_ids: list[str]) -> dict[str, list[float]]:
    vectors: dict[str, list[float]] = {}
    batch_size = 200
    for idx in range(0, len(chunk_ids), batch_size):
        batch = chunk_ids[idx : idx + batch_size]
        escaped = ", ".join("'" + cid.replace("'", "''") + "'" for cid in batch)
        rows = (
            table.search()
            .where(f"id IN ({escaped})", prefilter=True)
            .limit(len(batch))
            .to_list()
        )
        for row in rows:
            vec = row.get("vector")
            if vec is not None:
                vectors[str(row["id"])] = [float(x) for x in vec]
    return vectors


def update_index(
    project_dir: str | Path | None = None,
    *,
    db_dir: str | Path | None = None,
    state_file: str | Path | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    provider: str | None = None,
    model: str | None = None,
    embedder: EmbeddingProvider | None = None,
    rebuild: bool = False,
    include_configs: bool = True,
    include_env: bool = False,
    generate_map: bool = False,
) -> IndexStats:
    """Scan project_dir, extract AST & config chunks, and incrementally sync to LanceDB."""
    t0 = time.perf_counter()
    resolved_project = resolve_project_dir(project_dir)
    if not resolved_project.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {resolved_project}")

    resolved_db = resolve_db_dir(resolved_project, db_dir)
    resolved_db.mkdir(parents=True, exist_ok=True)
    resolved_state = resolve_state_file(resolved_db, state_file)

    active_embedder = embedder or create_embedding_provider(provider=provider, model=model)
    prev_state = {} if rebuild else _load_state(resolved_state)

    db = lancedb.connect(str(resolved_db))
    table = None if rebuild else _open_table_or_none(db, TABLE_NAME)

    # Force clean rebuild if schema version, provider, or model changed.
    if (
        table is not None
        and prev_state
        and (
            prev_state.get("version") != STATE_VERSION
            or prev_state.get("provider") != active_embedder.provider_name
            or prev_state.get("model") != active_embedder.model_name
        )
    ):
        table = None
        prev_state = {}

    prev_chunks: dict[str, dict[str, Any]] = (
        prev_state.get("chunks", {}) if table is not None else {}
    )

    source_files = discover_source_files(
        resolved_project,
        include_configs=include_configs,
        include_env=include_env,
    )
    languages_indexed: dict[str, int] = {}

    desired_records: dict[str, dict[str, Any]] = {}
    for file_path in source_files:
        rel_path = file_path.relative_to(resolved_project).as_posix()
        rel_obj = Path(rel_path)
        env_flag = include_env and is_env_file(file_path)
        config_flag = include_configs and is_safe_config_file(file_path, rel_obj)
        extractor = None if (env_flag or config_flag) else get_extractor(file_path)
        if not env_flag and not config_flag and extractor is None:
            continue

        ext = file_path.suffix.lower() or file_path.name.lower()
        languages_indexed[ext] = languages_indexed.get(ext, 0) + 1

        try:
            source = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        if env_flag or config_flag:
            extracted = extract_config_chunks(
                source,
                file_path=rel_path,
                max_chars=max_chars,
                is_real_env=env_flag,
            )
        else:
            assert extractor is not None
            extracted = extractor.extract(source, file_path=rel_path, max_chars=max_chars)

        seen_hashes_in_file: dict[str, int] = {}
        for chunk in extracted:
            scope = getattr(chunk, "scope", "") or ""
            chunk_hash = _compute_chunk_hash(rel_path, chunk.content, scope=scope)
            dup_idx = seen_hashes_in_file.get(chunk_hash, 0)
            seen_hashes_in_file[chunk_hash] = dup_idx + 1

            chunk_id = (
                f"{rel_path}::{chunk_hash[:16]}"
                if dup_idx == 0
                else f"{rel_path}::{chunk_hash[:16]}::{dup_idx}"
            )
            desired_records[chunk_id] = {
                "id": chunk_id,
                "hash": chunk_hash,
                "file_path": rel_path,
                "content": chunk.content,
                "node_type": chunk.node_type,
                "scope": scope,
                "fts_text": build_fts_text(rel_path, chunk.content, scope=scope, node_type=chunk.node_type),
                "start_line": int(chunk.start_line),
                "end_line": int(chunk.end_line),
            }

    prev_ids = set(prev_chunks.keys())
    desired_ids = set(desired_records.keys())

    to_delete_ids = sorted(prev_ids - desired_ids)
    to_add_ids = sorted(
        cid
        for cid in desired_ids
        if cid not in prev_chunks or prev_chunks[cid].get("hash") != desired_records[cid]["hash"]
    )
    to_update_meta_ids = sorted(
        cid
        for cid in desired_ids
        if cid in prev_chunks
        and prev_chunks[cid].get("hash") == desired_records[cid]["hash"]
        and "start_line" in prev_chunks[cid]
        and (
            prev_chunks[cid].get("start_line") != desired_records[cid]["start_line"]
            or prev_chunks[cid].get("end_line") != desired_records[cid]["end_line"]
            or prev_chunks[cid].get("node_type") != desired_records[cid]["node_type"]
            or prev_chunks[cid].get("scope", "") != desired_records[cid]["scope"]
        )
    )

    index_mutated = False
    if table is not None and to_update_meta_ids:
        existing_vectors = _fetch_vectors_by_ids(table, to_update_meta_ids)
        meta_rows: list[dict[str, Any]] = []
        meta_replaced_ids: list[str] = []
        for cid in to_update_meta_ids:
            vec = existing_vectors.get(cid)
            if vec is None:
                to_add_ids.append(cid)
                continue
            rec = desired_records[cid]
            meta_replaced_ids.append(cid)
            meta_rows.append(
                {
                    "id": rec["id"],
                    "file_path": rec["file_path"],
                    "content": rec["content"],
                    "node_type": rec["node_type"],
                    "scope": rec["scope"],
                    "fts_text": rec["fts_text"],
                    "start_line": rec["start_line"],
                    "end_line": rec["end_line"],
                    "vector": vec,
                }
            )
        if meta_replaced_ids:
            _delete_ids(table, meta_replaced_ids)
            table.add(meta_rows)
            index_mutated = True
        to_add_ids.sort()

    unchanged_count = len(desired_ids) - len(to_add_ids)

    print(
        f"[microindex] Scanned {len(source_files)} files ({len(desired_records)} chunks): "
        f"{len(to_add_ids)} to embed, {unchanged_count} unchanged, {len(to_delete_ids)} deleted.",
        file=sys.stderr,
        flush=True,
    )

    if table is not None and to_delete_ids:
        _delete_ids(table, to_delete_ids)
        index_mutated = True

    if to_add_ids:
        # Remove any modified IDs before inserting updated vectors.
        existing_modified = [cid for cid in to_add_ids if table is not None and cid in prev_chunks]
        if table is not None and existing_modified:
            _delete_ids(table, existing_modified)

        texts_to_embed = [
            (
                f"File: {desired_records[cid]['file_path']}\n"
                + (f"Scope: {desired_records[cid]['scope']}\n" if desired_records[cid]["scope"] else "")
                + f"{desired_records[cid]['content']}"
            )
            for cid in to_add_ids
        ]
        vectors: list[list[float]] = []
        batch_size = 64
        total_to_embed = len(texts_to_embed)
        total_batches = (total_to_embed + batch_size - 1) // batch_size
        for batch_idx in range(0, total_to_embed, batch_size):
            batch_texts = texts_to_embed[batch_idx : batch_idx + batch_size]
            vectors.extend(active_embedder.embed(batch_texts))
            current_batch = (batch_idx // batch_size) + 1
            if total_batches > 1:
                print(
                    f"[microindex] Embedded batch {current_batch}/{total_batches} "
                    f"({min(batch_idx + batch_size, total_to_embed)}/{total_to_embed} chunks)",
                    file=sys.stderr,
                    flush=True,
                )
        rows = [
            {
                "id": desired_records[cid]["id"],
                "file_path": desired_records[cid]["file_path"],
                "content": desired_records[cid]["content"],
                "node_type": desired_records[cid]["node_type"],
                "scope": desired_records[cid]["scope"],
                "fts_text": desired_records[cid]["fts_text"],
                "start_line": desired_records[cid]["start_line"],
                "end_line": desired_records[cid]["end_line"],
                "vector": vector,
            }
            for cid, vector in zip(to_add_ids, vectors, strict=True)
        ]

        if table is None:
            table = db.create_table(TABLE_NAME, data=rows, mode="overwrite")
        else:
            table.add(rows)
        index_mutated = True
    elif table is None and not desired_records:
        # Empty project edge case: drop any stale table on rebuild so old chunks do not linger.
        if rebuild:
            try:
                db.drop_table(TABLE_NAME)
            except Exception:
                pass

    if table is not None and index_mutated and desired_records:
        _ensure_fts_index(table)

    next_state = {
        "version": STATE_VERSION,
        "provider": active_embedder.provider_name,
        "model": active_embedder.model_name,
        "chunks": {
            cid: {
                "hash": rec["hash"],
                "file_path": rec["file_path"],
                "node_type": rec["node_type"],
                "scope": rec["scope"],
                "start_line": rec["start_line"],
                "end_line": rec["end_line"],
            }
            for cid, rec in desired_records.items()
        },
    }
    _save_state(resolved_state, next_state)

    if generate_map:
        generate_repo_map(resolved_project, list(desired_records.values()))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        f"[microindex] Indexing completed in {elapsed_ms / 1000.0:.2f}s ({elapsed_ms:.0f} ms).",
        file=sys.stderr,
        flush=True,
    )
    return IndexStats(
        project_dir=str(resolved_project),
        db_dir=str(resolved_db),
        state_file=str(resolved_state),
        provider=active_embedder.provider_name,
        model=active_embedder.model_name,
        total_files=len(source_files),
        total_chunks=len(desired_records),
        encoded_chunks=len(to_add_ids),
        deleted_chunks=len(to_delete_ids),
        unchanged_chunks=unchanged_count,
        languages_indexed=languages_indexed,
        elapsed_ms=elapsed_ms,
    )


def search_index(
    project_dir: str | Path | None = None,
    query: str = "",
    *,
    top_k: int = 5,
    db_dir: str | Path | None = None,
    embedder: EmbeddingProvider | None = None,
    table: Any | None = None,
) -> list[dict[str, Any]]:
    """Run hybrid (BM25 FTS + cosine vector + RRF) search with vector fallback."""
    if not query.strip():
        return []

    resolved_db = resolve_db_dir(project_dir, db_dir)
    if table is None:
        db = lancedb.connect(str(resolved_db))
        table = _open_table_or_none(db, TABLE_NAME)
        if table is None:
            raise FileNotFoundError(
                f"Index table '{TABLE_NAME}' not found in {resolved_db}. Run the indexer first."
            )

    active_embedder = embedder
    if active_embedder is None:
        state = _load_state(resolved_db / "index_state.json")
        env_provider = os.getenv("MICROINDEX_EMBEDDING_PROVIDER", "").strip().lower()
        state_provider = str(state.get("provider") or "").strip().lower()
        resolved_provider = env_provider or state_provider or None
        resolved_model = os.getenv("MICROINDEX_EMBEDDING_MODEL", "").strip() or (
            state.get("model") if not env_provider or env_provider == state_provider else None
        )
        active_embedder = create_embedding_provider(
            provider=resolved_provider,
            model=resolved_model,
        )

    limit = max(1, int(top_k))
    query_vec = active_embedder.embed([query])[0]
    fts_query = tokenize_for_fts(query)

    used_hybrid = False
    try:
        raw_rows = (
            table.search(query_type="hybrid")
            .vector(query_vec)
            .text(fts_query or query)
            .limit(limit)
            .to_list()
        )
        used_hybrid = True
    except Exception:
        raw_rows = table.search(query_vec).metric("cosine").limit(limit).to_list()

    results: list[dict[str, Any]] = []
    for row in raw_rows:
        if used_hybrid and "_relevance_score" in row:
            score = round(float(row["_relevance_score"]), 4)
        else:
            distance = float(row.get("_distance", 0.0))
            score = round(max(0.0, 1.0 - distance), 4)
        results.append(
            {
                "id": row["id"],
                "file_path": row["file_path"],
                "content": row["content"],
                "node_type": row["node_type"],
                "scope": str(row.get("scope") or ""),
                "start_line": int(row["start_line"]),
                "end_line": int(row["end_line"]),
                "score": score,
            }
        )
    return results


def get_file_chunks(
    project_dir: str | Path | None = None,
    file_path: str = "",
    *,
    node_type: str = "",
    db_dir: str | Path | None = None,
    table: Any | None = None,
) -> list[dict[str, Any]]:
    """Retrieve indexed AST chunks for a specific relative file path."""
    normalized = file_path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    if not normalized:
        return []

    resolved_db = resolve_db_dir(project_dir, db_dir)
    if table is None:
        db = lancedb.connect(str(resolved_db))
        table = _open_table_or_none(db, TABLE_NAME)
        if table is None:
            raise FileNotFoundError(
                f"Index table '{TABLE_NAME}' not found in {resolved_db}. Run the indexer first."
            )

    escaped_path = normalized.replace("'", "''")
    rows = (
        table.search()
        .where(f"file_path = '{escaped_path}'", prefilter=True)
        .limit(1000)
        .to_list()
    )

    filter_type = node_type.strip().lower()
    results: list[dict[str, Any]] = []
    for row in rows:
        row_type = str(row["node_type"])
        if filter_type and filter_type not in row_type.lower():
            continue
        results.append(
            {
                "id": row["id"],
                "file_path": row["file_path"],
                "content": row["content"],
                "node_type": row_type,
                "scope": str(row.get("scope") or ""),
                "start_line": int(row["start_line"]),
                "end_line": int(row["end_line"]),
            }
        )

    results.sort(key=lambda item: (item["start_line"], item["end_line"]))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Index a codebase with Tree-sitter AST chunking and LanceDB."
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Target project directory (default: MICROINDEX_PROJECT_DIR or current directory).",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="LanceDB directory (default: INDEXER_DATA_DIR or <project>/.lancedb_data).",
    )
    parser.add_argument(
        "--state-file",
        default=None,
        help="Incremental state JSON path (default: <db-dir>/index_state.json).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum characters per AST chunk (default: {DEFAULT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Embedding provider: local | ollama | openai | gemini (default: local).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override embedding model name for the selected provider.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop existing LanceDB table and rebuild the index from scratch.",
    )
    parser.add_argument(
        "--no-configs",
        action="store_true",
        help="Disable indexing of safe configuration files (.env.example, YAML, TOML).",
    )
    parser.add_argument(
        "--include-env",
        action="store_true",
        help="Index real .env files with zero-trust value redaction (***REDACTED***).",
    )
    parser.add_argument(
        "--generate-map",
        action="store_true",
        help="Generate a compact .microindex/REPO_MAP.md macro-map after indexing.",
    )

    args = parser.parse_args(argv)
    stats = update_index(
        project_dir=args.project,
        db_dir=args.db_dir,
        state_file=args.state_file,
        max_chars=args.max_chars,
        provider=args.provider,
        model=args.model,
        rebuild=args.rebuild,
        include_configs=not args.no_configs,
        include_env=args.include_env,
        generate_map=args.generate_map,
    )
    print(json.dumps(asdict(stats), indent=2), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
