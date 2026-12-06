"""End-to-End (E2E) task-completion benchmark in isolated git worktrees.

Compares `rg + Targeted (±30L)` against `microindex-mcp` (+ `.microindex/REPO_MAP.md`
+ doc/config sectional chunks) across multi-file coding tasks and AST blind spots
(configs, Markdown docs, JSON schemas), reporting:
  - pass@1
  - Total Session Tokens
  - Peak Context
  - Turns Count
  - Wall-Clock Time
  - Est. USD
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import lancedb
import tiktoken

# Ensure repository root is importable when executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import __version__ as _MICROINDEX_PKG_VERSION
from src.embeddings import EmbeddingProvider, create_embedding_provider
from src.indexer import TABLE_NAME, _open_table_or_none, get_file_chunks, search_index, update_index
from tools.ag_analytics.pricing import (
    CACHE_READ_MULTIPLIER,
    estimate_step_cost_usd,
    is_known_model,
    normalize_model_name,
)

VALID_MODES = ("rg", "microindex")
VALID_PROVIDERS = ("auto", "gemini", "openai", "anthropic", "ollama", "mock")

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-5-5",
    "ollama": "qwen2.5-coder:14b",
    "mock": "mock-sim-v1",
}

_EXTRA_MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "o3-mini": (1.10, 4.40),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}

_IGNORED_WALK_DIRS = frozenset(
    {
        ".git",
        ".lancedb_data",
        ".microindex",
        ".pytest_cache",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "dist",
        "build",
    }
)
_EVAL_ARTIFACT_PREFIXES = (".lancedb_data", ".microindex", "index_state.json")

_SIGNATURE_PREFIXES = (
    "def ",
    "async def ",
    "class ",
    "function ",
    "public ",
    "private ",
    "protected ",
    "static ",
    "export ",
    "interface ",
    "type ",
    "#",
)

_TOKEN_ENCODER: tiktoken.Encoding | None = None


def _get_encoder() -> tiktoken.Encoding | None:
    global _TOKEN_ENCODER
    if _TOKEN_ENCODER is None:
        try:
            _TOKEN_ENCODER = tiktoken.get_encoding("o200k_base")
        except Exception:
            _TOKEN_ENCODER = None
    return _TOKEN_ENCODER


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, len(text) // 4)


def _get_git_ref(repo_dir: Path, fallback: str = "HEAD") -> str:
    if not (repo_dir / ".git").exists():
        return "nogit"
    for args in (["describe", "--tags", "--exact-match"], ["rev-parse", "--short", fallback]):
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    return "nogit"


def _get_microindex_version() -> str:
    ref = _get_git_ref(_REPO_ROOT)
    if ref == "nogit":
        return f"v{_MICROINDEX_PKG_VERSION}"
    return ref


@dataclass(slots=True)
class E2ETask:
    """Single deterministic E2E benchmark task definition."""

    id: str
    category: str
    group: str
    title: str
    prompt: str
    target_files: list[str]
    max_turns: int
    expected_min_files_changed: int
    validator_python: str
    validator_pytest: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TurnRecord:
    """Per-LLM-turn token, cost, and latency telemetry."""

    turn: int
    input_tokens: int
    uncached_input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    tool_calls: list[str]
    est_usd: float
    latency_sec: float


@dataclass(slots=True)
class TrialResult:
    """Result for one (task, mode, repeat) execution inside a clean git worktree."""

    task_id: str
    category: str
    group: str
    mode: str
    repeat: int
    passed: bool
    validator_exit_code: int
    validator_output: str
    files_changed: list[str]
    turns: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    peak_context_tokens: int
    wall_clock_sec: float
    index_time_sec: float
    est_usd: float
    error: str = ""
    tool_call_counts: dict[str, int] = field(default_factory=dict)
    turn_records: list[TurnRecord] = field(default_factory=list)


def load_e2e_tasks(tasks_path: str | Path, task_ids: list[str] | None = None) -> list[E2ETask]:
    """Load and validate E2E tasks JSON file."""
    path = Path(tasks_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Tasks file must contain a non-empty JSON list: {path}")

    tasks: list[E2ETask] = []
    seen_ids: set[str] = set()
    wanted = {tid.strip() for tid in task_ids if tid.strip()} if task_ids else None

    for item in raw:
        tid = str(item["id"]).strip()
        if tid in seen_ids:
            raise ValueError(f"Duplicate task id in {path}: {tid}")
        seen_ids.add(tid)
        if wanted is not None and tid not in wanted:
            continue
        tasks.append(
            E2ETask(
                id=tid,
                category=str(item["category"]),
                group=str(item.get("group") or ("ast_blindspot" if "blindspot" in str(item["category"]) else "multi_file_code")),
                title=str(item["title"]),
                prompt=str(item["prompt"]),
                target_files=[str(p) for p in item.get("target_files", [])],
                max_turns=int(item.get("max_turns", 14)),
                expected_min_files_changed=int(item.get("expected_min_files_changed", 1)),
                validator_python=str(item.get("validator_python", "")),
                validator_pytest=[str(p) for p in item.get("validator_pytest", [])],
            )
        )

    if wanted is not None:
        missing = sorted(wanted - {t.id for t in tasks})
        if missing:
            raise ValueError(f"Requested task IDs not found in {path}: {', '.join(missing)}")
    if not tasks:
        raise ValueError("No tasks selected for E2E evaluation.")
    return tasks


def create_worktree(repo_dir: Path, worktree_dir: Path, git_ref: str = "HEAD") -> Path:
    """Create a clean detached git worktree at `worktree_dir`."""
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "worktree", "add", "--detach", "--force", str(worktree_dir), git_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to create git worktree at {worktree_dir} ({git_ref}): {proc.stderr.strip()}"
        )
    return worktree_dir


def remove_worktree(repo_dir: Path, worktree_dir: Path) -> None:
    """Force-remove a git worktree and prune stale git worktree metadata."""
    subprocess.run(
        ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(worktree_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    shutil.rmtree(worktree_dir, ignore_errors=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "worktree", "prune"],
        capture_output=True,
        text=True,
        check=False,
    )


@contextlib.contextmanager
def isolated_worktree(
    repo_dir: Path,
    base_dir: Path,
    name: str,
    git_ref: str = "HEAD",
) -> Iterator[Path]:
    """Context manager guaranteeing git worktree creation and cleanup even on errors."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "wt"
    wt_dir = base_dir / safe_name
    create_worktree(repo_dir, wt_dir, git_ref=git_ref)
    try:
        yield wt_dir
    finally:
        remove_worktree(repo_dir, wt_dir)


def estimate_eval_turn_cost_usd(
    provider: str,
    model: str,
    uncached_input_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
    input_price_override: float | None = None,
    output_price_override: float | None = None,
) -> float:
    """Estimate USD cost for a single agent turn."""
    if input_price_override is not None and output_price_override is not None:
        eff_in = max(0, uncached_input_tokens) + max(0, cache_read_tokens) * CACHE_READ_MULTIPLIER
        return (eff_in * input_price_override + max(0, output_tokens) * output_price_override) / 1_000_000.0

    if provider in ("ollama", "mock"):
        return 0.0

    norm = normalize_model_name(model)
    if is_known_model(norm):
        return estimate_step_cost_usd(
            norm,
            uncached_input_tokens=uncached_input_tokens,
            cache_read_tokens=cache_read_tokens,
            output_tokens=output_tokens,
        )

    extra = _EXTRA_MODEL_PRICING_PER_1M_USD.get(norm)
    if extra is not None:
        in_rate, out_rate = extra
        eff_in = max(0, uncached_input_tokens) + max(0, cache_read_tokens) * CACHE_READ_MULTIPLIER
        return (eff_in * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0

    return estimate_step_cost_usd(
        model,
        uncached_input_tokens=uncached_input_tokens,
        cache_read_tokens=cache_read_tokens,
        output_tokens=output_tokens,
    )


def _cap_cli_output(text: str, max_lines: int = 80, head: int = 40, tail: int = 30) -> str:
    """Mirror scripts/mi-run output capping to avoid flooding LLM context."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    omitted = len(lines) - head - tail
    return "\n".join(
        [
            *lines[:head],
            f"... [{omitted} lines omitted] ...",
            *lines[-tail:],
        ]
    )


def _build_isolated_subprocess_env(worktree_dir: Path) -> dict[str, str]:
    """Build subprocess env isolated to `worktree_dir` so host repo is never imported."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(worktree_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("INDEXER_DATA_DIR", None)
    env.pop("MICROINDEX_PROJECT_DIR", None)
    venv_bin = str(Path(sys.executable).resolve().parent)
    old_path = env.get("PATH", "")
    env["PATH"] = f"{venv_bin}{os.pathsep}{old_path}" if old_path else venv_bin
    return env


def _extract_chunk_signature(content: str, max_len: int = 100) -> str:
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


class WorktreeToolkit:
    """Sandboxed file/search/command tools scoped strictly inside a git worktree."""

    def __init__(
        self,
        worktree_dir: Path,
        mode: str,
        *,
        embedder: EmbeddingProvider | None = None,
        no_repo_map: bool = False,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        self.worktree_dir = worktree_dir.resolve()
        self.mode = mode
        self.embedder = embedder
        self.no_repo_map = no_repo_map
        self.db_dir = self.worktree_dir / ".lancedb_data"
        self.table: Any = None
        self.index_time_sec = 0.0
        self.repo_map_text = ""
        self.tool_call_counts: dict[str, int] = {}

        if self.mode == "microindex":
            t0 = time.perf_counter()
            update_index(
                project_dir=self.worktree_dir,
                db_dir=self.db_dir,
                state_file=self.worktree_dir / "index_state.json",
                embedder=self.embedder,
                include_configs=True,
                generate_map=not self.no_repo_map,
            )
            self.index_time_sec = round(time.perf_counter() - t0, 3)
            if self.db_dir.exists():
                db = lancedb.connect(str(self.db_dir))
                self.table = _open_table_or_none(db, TABLE_NAME)
            map_path = self.worktree_dir / ".microindex" / "REPO_MAP.md"
            if not self.no_repo_map and map_path.is_file():
                self.repo_map_text = map_path.read_text(encoding="utf-8")

    def _resolve_safe_path(self, rel_path: str) -> Path:
        raw = (rel_path or ".").strip()
        candidate = (self.worktree_dir / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        try:
            candidate.relative_to(self.worktree_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes worktree sandbox: {rel_path}") from exc
        return candidate

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return unified JSON-schema tool declarations for the active mode."""
        tools: list[dict[str, Any]] = []
        if self.mode == "microindex":
            tools.extend(
                [
                    {
                        "name": "search_code",
                        "description": (
                            "Hybrid AST + BM25 + doc/config section search across the repository. "
                            "Always start discovery here instead of broad grep."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Natural language or symbol query."},
                                "top_k": {"type": "integer", "description": "Max hits to return (1-15, default 5)."},
                            },
                            "required": ["query"],
                        },
                    },
                    {
                        "name": "get_code_chunk",
                        "description": (
                            "Retrieve indexed AST/doc/config chunks for a known relative file path. "
                            "Pass summary_only=true first on large files to inspect signatures & line ranges."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string", "description": "Relative path inside repository."},
                                "node_type": {"type": "string", "description": "Optional node_type substring filter."},
                                "summary_only": {"type": "boolean", "description": "Return compact signature skeleton."},
                            },
                            "required": ["file_path"],
                        },
                    },
                    {
                        "name": "rg_search",
                        "description": "Exact regex search scoped to an already-located file or subdirectory.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                                "path": {"type": "string", "description": "Relative file or directory path."},
                                "max_results": {"type": "integer", "description": "Maximum matching lines (default 40)."},
                            },
                            "required": ["pattern", "path"],
                        },
                    },
                ]
            )
        else:
            tools.extend(
                [
                    {
                        "name": "list_files",
                        "description": "List files under a relative path inside the repository.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Relative directory path (default '.')."},
                                "max_entries": {"type": "integer", "description": "Max files to list (default 80)."},
                            },
                        },
                    },
                    {
                        "name": "rg_search",
                        "description": "Search repository files with ripgrep (file:line:text).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": {"type": "string", "description": "Regex or literal pattern to search."},
                                "path": {"type": "string", "description": "Relative directory or file (default '.')."},
                                "max_results": {"type": "integer", "description": "Maximum matching lines (default 50)."},
                            },
                            "required": ["pattern"],
                        },
                    },
                ]
            )

        tools.extend(
            [
                {
                    "name": "read_lines",
                    "description": "Read a bounded line range [start_line, end_line] (max 160 lines per call).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "Relative path to file."},
                            "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                            "end_line": {"type": "integer", "description": "1-based inclusive end line (default 80)."},
                        },
                        "required": ["file_path"],
                    },
                },
                {
                    "name": "edit_file",
                    "description": "Replace an exact unique substring `target` with `replacement` in an existing file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "Relative path to file."},
                            "target": {"type": "string", "description": "Exact existing snippet to replace (must occur once)."},
                            "replacement": {"type": "string", "description": "Replacement snippet."},
                        },
                        "required": ["file_path", "target", "replacement"],
                    },
                },
                {
                    "name": "write_file",
                    "description": "Create or overwrite a file inside the repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "Relative path to file."},
                            "content": {"type": "string", "description": "Complete file contents."},
                        },
                        "required": ["file_path", "content"],
                    },
                },
                {
                    "name": "run_command",
                    "description": "Run a shell command inside the worktree (e.g. pytest, python -c) to verify changes.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to execute."},
                        },
                        "required": ["command"],
                    },
                },
            ]
        )
        return tools

    def system_prompt(self) -> str:
        """Build mode-specific system prompt."""
        if self.mode == "microindex":
            map_block = (
                f"\n\nRepository Map (`.microindex/REPO_MAP.md`):\n```markdown\n{self.repo_map_text.strip()}\n```"
                if self.repo_map_text
                else ""
            )
            return (
                "You are an expert software engineer working inside an isolated git worktree.\n"
                "Follow MicroIndex Agentic Governance Rules strictly to minimize context tokens:\n"
                "1. Start discovery with `search_code(query, top_k=5)` before reading files.\n"
                "2. For any located file, call `get_code_chunk(file_path, summary_only=True)` before `read_lines`, "
                "or read targeted sections via `get_code_chunk` (works for code, `.md`, `.json`, `.yml`, and `Makefile`).\n"
                "3. Use `read_lines` only for exact line slices needed around an edit.\n"
                "4. Use `rg_search` ONLY inside already-located files/subdirectories for pinpoint verification.\n"
                "5. Edit cleanly with `edit_file`, verify with `run_command` (e.g., `pytest -q --tb=short ...`), "
                "and finish with a concise summary once checks pass."
                f"{map_block}"
            )
        return (
            "You are an expert software engineer working inside an isolated git worktree.\n"
            "Follow `rg + Targeted (±30L)` discovery discipline:\n"
            "1. Locate relevant files and line numbers using `rg_search` (and `list_files` if needed).\n"
            "2. Read targeted ±30-line windows around matches using `read_lines(file_path, start_line, end_line)`.\n"
            "3. Edit cleanly with `edit_file`, verify with `run_command` (e.g., `pytest -q --tb=short ...`), "
            "and finish with a concise summary once checks pass."
        )

    def execute(self, name: str, args: dict[str, Any]) -> str:
        """Dispatch a tool call safely inside the worktree."""
        self.tool_call_counts[name] = self.tool_call_counts.get(name, 0) + 1
        try:
            if name == "search_code" and self.mode == "microindex":
                return self._tool_search_code(
                    query=str(args.get("query", "")),
                    top_k=int(args.get("top_k", 5) or 5),
                )
            if name == "get_code_chunk" and self.mode == "microindex":
                return self._tool_get_code_chunk(
                    file_path=str(args.get("file_path", "")),
                    node_type=str(args.get("node_type", "")),
                    summary_only=bool(args.get("summary_only", False)),
                )
            if name == "list_files":
                return self._tool_list_files(
                    path=str(args.get("path", ".")),
                    max_entries=int(args.get("max_entries", 80) or 80),
                )
            if name == "rg_search":
                return self._tool_rg_search(
                    pattern=str(args.get("pattern", "")),
                    path=str(args.get("path", ".")),
                    max_results=int(args.get("max_results", 50) or 50),
                )
            if name == "read_lines":
                return self._tool_read_lines(
                    file_path=str(args.get("file_path", "")),
                    start_line=int(args.get("start_line", 1) or 1),
                    end_line=int(args.get("end_line", 80) or 80),
                )
            if name == "edit_file":
                return self._tool_edit_file(
                    file_path=str(args.get("file_path", "")),
                    target=str(args.get("target", "")),
                    replacement=str(args.get("replacement", "")),
                )
            if name == "write_file":
                return self._tool_write_file(
                    file_path=str(args.get("file_path", "")),
                    content=str(args.get("content", "")),
                )
            if name == "run_command":
                return self._tool_run_command(command=str(args.get("command", "")))
            return f"Error: unknown or disallowed tool '{name}' in mode '{self.mode}'."
        except Exception as exc:
            return f"Tool error ({name}): {exc}"

    def _tool_search_code(self, query: str, top_k: int = 5) -> str:
        if not query.strip():
            return "Query must not be empty."
        if self.table is None or self.embedder is None:
            return "MicroIndex index is empty for this worktree."
        hits = search_index(
            query=query,
            top_k=max(1, min(top_k, 15)),
            db_dir=self.db_dir,
            embedder=self.embedder,
            table=self.table,
        )
        if not hits:
            return f"No code chunks matched query: {query}"
        sections: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            scope_part = f"scope={hit['scope']}, " if hit.get("scope") else ""
            header = (
                f"[{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
                f"({scope_part}{hit['node_type']}, score={hit['score']})"
            )
            sections.append(f"{header}\n```\n{hit['content']}\n```")
        first_fp = hits[0]["file_path"]
        sections.append(
            f'Tip: use get_code_chunk(file_path="{first_fp}", summary_only=True) instead of full read.'
        )
        return "\n\n".join(sections)

    def _tool_get_code_chunk(
        self,
        file_path: str,
        node_type: str = "",
        summary_only: bool = False,
    ) -> str:
        if not file_path.strip():
            return "file_path must not be empty."
        if self.table is None:
            return "MicroIndex index is empty for this worktree."
        norm_rel = file_path.strip().lstrip("./")
        chunks = get_file_chunks(
            file_path=norm_rel,
            node_type=node_type,
            db_dir=self.db_dir,
            table=self.table,
        )
        if not chunks:
            return f"No indexed chunks found for '{norm_rel}'."
        if summary_only:
            lines = [f"{chunks[0]['file_path']} ({len(chunks)} chunks):"]
            for ch in chunks:
                scope_tag = f" {ch['scope']}" if ch.get("scope") else ""
                sig = _extract_chunk_signature(ch["content"])
                lines.append(f"- L{ch['start_line']}-{ch['end_line']} [{ch['node_type']}]{scope_tag}: {sig}")
            return "\n".join(lines)
        sections: list[str] = []
        for ch in chunks:
            scope_part = f"scope={ch['scope']}, " if ch.get("scope") else ""
            header = f"{ch['file_path']}:{ch['start_line']}-{ch['end_line']} ({scope_part}{ch['node_type']})"
            sections.append(f"{header}\n```\n{ch['content']}\n```")
        return "\n\n".join(sections)

    def _tool_list_files(self, path: str = ".", max_entries: int = 80) -> str:
        target = self._resolve_safe_path(path)
        if not target.exists():
            return f"Path not found: {path}"
        if target.is_file():
            return target.relative_to(self.worktree_dir).as_posix()
        items: list[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _IGNORED_WALK_DIRS)
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel = fpath.relative_to(self.worktree_dir).as_posix()
                items.append(rel)
                if len(items) >= max_entries:
                    items.append(f"... [truncated at {max_entries} entries]")
                    return "\n".join(items)
        return "\n".join(items) if items else "(empty)"

    def _tool_rg_search(self, pattern: str, path: str = ".", max_results: int = 50) -> str:
        if not pattern:
            return "Pattern must not be empty."
        target = self._resolve_safe_path(path)
        if not target.exists():
            return f"Path not found: {path}"
        limit = max(1, min(max_results, 100))

        rg_bin = shutil.which("rg")
        if rg_bin is not None:
            cmd = [
                rg_bin,
                "-n",
                "--no-heading",
                "--color=never",
                "--glob",
                "!.git/**",
                "--glob",
                "!.lancedb_data/**",
                "--glob",
                "!.microindex/**",
                "--glob",
                "!__pycache__/**",
                "--",
                pattern,
                str(target),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=str(self.worktree_dir))
            if proc.returncode not in (0, 1):
                return f"rg error: {proc.stderr.strip()}"
            out_lines: list[str] = []
            prefix = str(self.worktree_dir) + os.sep
            for line in proc.stdout.splitlines():
                clean = line.replace(prefix, "", 1)
                out_lines.append(clean[:300])
                if len(out_lines) >= limit:
                    break
            return "\n".join(out_lines) if out_lines else f"No matches for: {pattern}"

        # Pure-Python fallback when ripgrep binary is not installed.
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in _IGNORED_WALK_DIRS)
                for fname in sorted(files):
                    files_to_scan.append(Path(root) / fname)

        matches: list[str] = []
        for fpath in files_to_scan:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = fpath.relative_to(self.worktree_dir).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}:{line[:260]}")
                    if len(matches) >= limit:
                        return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches for: {pattern}"

    def _tool_read_lines(self, file_path: str, start_line: int = 1, end_line: int = 80) -> str:
        target = self._resolve_safe_path(file_path)
        if not target.is_file():
            return f"File not found: {file_path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"{file_path} (empty file, 0 lines)"
        s = max(1, start_line)
        e = min(total, max(s, min(end_line, s + 159)))
        numbered = [f"L{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        rel = target.relative_to(self.worktree_dir).as_posix()
        return f"{rel} (lines {s}-{e} of {total}):\n" + "\n".join(numbered)

    def _tool_edit_file(self, file_path: str, target: str, replacement: str) -> str:
        path = self._resolve_safe_path(file_path)
        if not path.is_file():
            return f"File not found: {file_path}"
        if not target:
            return "target must not be empty."
        content = path.read_text(encoding="utf-8")
        count = content.count(target)
        if count == 0:
            return f"Edit failed: target snippet not found in {file_path}."
        if count > 1:
            return f"Edit failed: target snippet matched {count} times in {file_path}; provide more surrounding context."
        updated = content.replace(target, replacement, 1)
        path.write_text(updated, encoding="utf-8")
        rel = path.relative_to(self.worktree_dir).as_posix()
        return f"Edited {rel} successfully."

    def _tool_write_file(self, file_path: str, content: str) -> str:
        path = self._resolve_safe_path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        rel = path.relative_to(self.worktree_dir).as_posix()
        return f"Wrote {rel} ({len(content.splitlines())} lines)."

    def _tool_run_command(self, command: str) -> str:
        if not command.strip():
            return "Command must not be empty."
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(self.worktree_dir),
            env=_build_isolated_subprocess_env(self.worktree_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        capped = _cap_cli_output(combined)
        return f"exit_code={proc.returncode}\n{capped}" if capped else f"exit_code={proc.returncode}"


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
    retries: int = 2,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                last_exc = RuntimeError(f"HTTP {exc.code}: {err_body[:400]}")
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:500]}") from exc
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
                last_exc = exc
                continue
            raise RuntimeError(f"Network error calling {url}: {exc}") from exc
    raise RuntimeError(f"Failed request to {url}: {last_exc}")


def resolve_agent_provider(requested: str) -> str:
    """Resolve 'auto' provider from environment variables, or validate explicit choice."""
    choice = (requested or "auto").strip().lower()
    if choice != "auto":
        if choice not in VALID_PROVIDERS:
            raise ValueError(f"Unsupported agent provider: {requested}")
        return choice
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise RuntimeError(
        "No LLM API key found for --agent-provider auto. "
        "Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY, "
        "or pass --agent-provider ollama / --agent-provider mock."
    )


class AgentRunner:
    """Multi-provider tool-calling loop measuring exact turns, tokens, peak context, and cost."""

    def __init__(
        self,
        provider: str,
        model: str | None = None,
        *,
        temperature: float = 0.0,
        timeout: int = 120,
        input_price_per_1m: float | None = None,
        output_price_per_1m: float | None = None,
    ) -> None:
        self.provider = resolve_agent_provider(provider)
        self.model = model or DEFAULT_MODELS[self.provider]
        self.temperature = temperature
        self.timeout = timeout
        self.input_price_override = input_price_per_1m
        self.output_price_override = output_price_per_1m

    def run(
        self,
        task: E2ETask,
        toolkit: WorktreeToolkit,
        *,
        max_turns_override: int | None = None,
    ) -> tuple[list[TurnRecord], str]:
        """Run the agent loop inside `toolkit` and return (turn_records, error_message)."""
        max_turns = max_turns_override or task.max_turns
        system_prompt = toolkit.system_prompt()
        user_prompt = (
            f"Task: {task.title}\n\n"
            f"Instructions:\n{task.prompt}\n\n"
            "Make all edits directly in the worktree and verify them before finishing."
        )
        if self.provider == "mock":
            return self._run_mock(task, toolkit, system_prompt, user_prompt)
        if self.provider == "gemini":
            return self._run_gemini(toolkit, system_prompt, user_prompt, max_turns)
        if self.provider == "openai":
            return self._run_openai(toolkit, system_prompt, user_prompt, max_turns)
        if self.provider == "anthropic":
            return self._run_anthropic(toolkit, system_prompt, user_prompt, max_turns)
        if self.provider == "ollama":
            return self._run_ollama(toolkit, system_prompt, user_prompt, max_turns)
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _record_turn(
        self,
        turn: int,
        uncached_in: int,
        cache_read: int,
        out_tok: int,
        tool_names: list[str],
        latency_sec: float,
    ) -> TurnRecord:
        usd = estimate_eval_turn_cost_usd(
            self.provider,
            self.model,
            uncached_in,
            cache_read,
            out_tok,
            input_price_override=self.input_price_override,
            output_price_override=self.output_price_override,
        )
        return TurnRecord(
            turn=turn,
            input_tokens=uncached_in + cache_read,
            uncached_input_tokens=uncached_in,
            cache_read_tokens=cache_read,
            output_tokens=out_tok,
            tool_calls=tool_names,
            est_usd=round(usd, 6),
            latency_sec=round(latency_sec, 3),
        )

    def _run_mock(
        self,
        task: E2ETask,
        toolkit: WorktreeToolkit,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[list[TurnRecord], str]:
        """Offline deterministic tool-calling simulation using real toolkit calls."""
        schemas_tok = _count_tokens(json.dumps(toolkit.tool_schemas()))
        ctx_tokens = schemas_tok + _count_tokens(system_prompt) + _count_tokens(user_prompt)
        records: list[TurnRecord] = []

        first_target = task.target_files[0] if task.target_files else "."
        keyword = Path(first_target).stem

        # Turn 1: Discovery
        t0 = time.perf_counter()
        if toolkit.mode == "microindex":
            out1 = toolkit.execute("search_code", {"query": task.title, "top_k": 5})
            calls1 = ["search_code"]
        else:
            out1a = toolkit.execute("list_files", {"path": ".", "max_entries": 40})
            out1b = toolkit.execute("rg_search", {"pattern": keyword, "path": ".", "max_results": 30})
            out1 = f"{out1a}\n{out1b}"
            calls1 = ["list_files", "rg_search"]
        records.append(self._record_turn(1, ctx_tokens, 0, 48, calls1, time.perf_counter() - t0))
        ctx_tokens += 48 + _count_tokens(out1)

        # Turn 2: Inspect target file
        t0 = time.perf_counter()
        if toolkit.mode == "microindex":
            out2a = toolkit.execute("get_code_chunk", {"file_path": first_target, "summary_only": True})
            out2b = toolkit.execute("read_lines", {"file_path": first_target, "start_line": 1, "end_line": 40})
            out2 = f"{out2a}\n{out2b}"
            calls2 = ["get_code_chunk", "read_lines"]
        else:
            out2 = toolkit.execute("read_lines", {"file_path": first_target, "start_line": 1, "end_line": 80})
            calls2 = ["read_lines"]
        records.append(self._record_turn(2, max(0, ctx_tokens - records[-1].input_tokens), records[-1].input_tokens, 42, calls2, time.perf_counter() - t0))
        ctx_tokens += 42 + _count_tokens(out2)

        # Turn 3: Final response (offline mock does not synthesize arbitrary task patches)
        t0 = time.perf_counter()
        records.append(
            self._record_turn(
                3,
                max(0, ctx_tokens - records[-1].input_tokens),
                records[-1].input_tokens,
                32,
                [],
                time.perf_counter() - t0,
            )
        )
        return records, ""

    def _run_gemini(
        self,
        toolkit: WorktreeToolkit,
        system_prompt: str,
        user_prompt: str,
        max_turns: int,
    ) -> tuple[list[TurnRecord], str]:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for gemini provider.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        tools_payload = [{"functionDeclarations": toolkit.tool_schemas()}]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user_prompt}]}]
        records: list[TurnRecord] = []

        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            resp = _http_post_json(
                url,
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                    "tools": tools_payload,
                    "generationConfig": {"temperature": self.temperature},
                },
                headers={"x-goog-api-key": api_key},
                timeout=self.timeout,
            )
            dt = time.perf_counter() - t0
            meta = resp.get("usageMetadata", {})
            total_in = int(meta.get("promptTokenCount", 0) or 0)
            cache_read = int(meta.get("cachedContentTokenCount", 0) or 0)
            uncached_in = max(0, total_in - cache_read)
            out_tok = int(meta.get("candidatesTokenCount", 0) or 0)

            candidates = resp.get("candidates") or []
            if not candidates:
                records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, [], dt))
                return records, "Gemini returned no candidates."
            parts = candidates[0].get("content", {}).get("parts", [])
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, [], dt))
                return records, ""

            tool_names: list[str] = []
            response_parts: list[dict[str, Any]] = []
            for call in fn_calls:
                name = str(call.get("name", ""))
                args = call.get("args") or {}
                tool_names.append(name)
                result = toolkit.execute(name, args if isinstance(args, dict) else {})
                response_parts.append(
                    {"functionResponse": {"name": name, "response": {"output": result}}}
                )
            records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, tool_names, dt))
            contents.append({"role": "user", "parts": response_parts})

        return records, f"Max turns ({max_turns}) reached before completion."

    def _run_openai(
        self,
        toolkit: WorktreeToolkit,
        system_prompt: str,
        user_prompt: str,
        max_turns: int,
    ) -> tuple[list[TurnRecord], str]:
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not api_key and "api.openai.com" in base_url:
            raise RuntimeError("OPENAI_API_KEY is required for openai provider.")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        tools_payload = [{"type": "function", "function": t} for t in toolkit.tool_schemas()]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        records: list[TurnRecord] = []

        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            resp = _http_post_json(
                f"{base_url}/chat/completions",
                {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools_payload,
                    "temperature": self.temperature,
                },
                headers=headers,
                timeout=self.timeout,
            )
            dt = time.perf_counter() - t0
            usage = resp.get("usage", {})
            total_in = int(usage.get("prompt_tokens", 0) or 0)
            details = usage.get("prompt_tokens_details") or {}
            cache_read = int(details.get("cached_tokens", 0) or 0)
            uncached_in = max(0, total_in - cache_read)
            out_tok = int(usage.get("completion_tokens", 0) or 0)

            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, [], dt))
                return records, ""

            tool_names: list[str] = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_names.append(name)
                result = toolkit.execute(name, parsed_args if isinstance(parsed_args, dict) else {})
                messages.append({"role": "tool", "tool_call_id": tc.get("id", name), "content": result})
            records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, tool_names, dt))

        return records, f"Max turns ({max_turns}) reached before completion."

    def _run_anthropic(
        self,
        toolkit: WorktreeToolkit,
        system_prompt: str,
        user_prompt: str,
        max_turns: int,
    ) -> tuple[list[TurnRecord], str]:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for anthropic provider.")
        tools_payload = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in toolkit.tool_schemas()
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        records: list[TurnRecord] = []

        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            resp = _http_post_json(
                "https://api.anthropic.com/v1/messages",
                {
                    "model": self.model,
                    "system": system_prompt,
                    "messages": messages,
                    "tools": tools_payload,
                    "max_tokens": 4096,
                    "temperature": self.temperature,
                },
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                timeout=self.timeout,
            )
            dt = time.perf_counter() - t0
            usage = resp.get("usage", {})
            uncached_in = int(usage.get("input_tokens", 0) or 0) + int(usage.get("cache_creation_input_tokens", 0) or 0)
            cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
            out_tok = int(usage.get("output_tokens", 0) or 0)

            content = resp.get("content") or []
            messages.append({"role": "assistant", "content": content})
            tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
            if not tool_uses:
                records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, [], dt))
                return records, ""

            tool_names: list[str] = []
            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                name = str(tu.get("name", ""))
                args = tu.get("input") or {}
                tool_names.append(name)
                result = toolkit.execute(name, args if isinstance(args, dict) else {})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.get("id", ""),
                        "content": result,
                    }
                )
            records.append(self._record_turn(turn, uncached_in, cache_read, out_tok, tool_names, dt))
            messages.append({"role": "user", "content": tool_results})

        return records, f"Max turns ({max_turns}) reached before completion."

    def _run_ollama(
        self,
        toolkit: WorktreeToolkit,
        system_prompt: str,
        user_prompt: str,
        max_turns: int,
    ) -> tuple[list[TurnRecord], str]:
        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        tools_payload = [{"type": "function", "function": t} for t in toolkit.tool_schemas()]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        records: list[TurnRecord] = []

        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            resp = _http_post_json(
                f"{base_url}/api/chat",
                {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools_payload,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.timeout,
            )
            dt = time.perf_counter() - t0
            in_tok = int(resp.get("prompt_eval_count", 0) or 0)
            out_tok = int(resp.get("eval_count", 0) or 0)
            msg = resp.get("message") or {}
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                records.append(self._record_turn(turn, in_tok, 0, out_tok, [], dt))
                return records, ""

            tool_names: list[str] = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = str(fn.get("name", ""))
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                tool_names.append(name)
                result = toolkit.execute(name, args if isinstance(args, dict) else {})
                messages.append({"role": "tool", "content": result})
            records.append(self._record_turn(turn, in_tok, 0, out_tok, tool_names, dt))

        return records, f"Max turns ({max_turns}) reached before completion."


def collect_worktree_changed_files(worktree_dir: Path) -> list[str]:
    """Return relative paths of modified/untracked files excluding MicroIndex artifacts."""
    proc = subprocess.run(
        ["git", "-C", str(worktree_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    changed: list[str] = []
    for raw in proc.stdout.splitlines():
        if len(raw) < 4:
            continue
        rel = raw[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        if any(rel == pref or rel.startswith(pref + "/") for pref in _EVAL_ARTIFACT_PREFIXES):
            continue
        changed.append(rel)
    return sorted(set(changed))


def run_task_validator(task: E2ETask, worktree_dir: Path) -> tuple[bool, int, str, list[str]]:
    """Run deterministic task validator inside `worktree_dir` with isolated PYTHONPATH."""
    files_changed = collect_worktree_changed_files(worktree_dir)
    if len(files_changed) < task.expected_min_files_changed:
        return (
            False,
            2,
            (
                f"Expected at least {task.expected_min_files_changed} changed files, "
                f"found {len(files_changed)}: {files_changed}"
            ),
            files_changed,
        )

    env = _build_isolated_subprocess_env(worktree_dir)
    outputs: list[str] = []

    if task.validator_python.strip():
        proc = subprocess.run(
            [sys.executable, "-c", task.validator_python],
            cwd=str(worktree_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if out:
            outputs.append(out)
        if proc.returncode != 0:
            return False, proc.returncode, "\n".join(outputs), files_changed

    if task.validator_pytest:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", *task.validator_pytest],
            cwd=str(worktree_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if out:
            outputs.append(_cap_cli_output(out))
        if proc.returncode != 0:
            return False, proc.returncode, "\n".join(outputs), files_changed

    return True, 0, "\n".join(outputs), files_changed


def _summarize_trials(trials: list[TrialResult]) -> dict[str, Any]:
    n = len(trials)
    if n == 0:
        return {
            "trials": 0,
            "passed_trials": 0,
            "pass_at_1": 0.0,
            "total_session_tokens": 0,
            "avg_total_tokens": 0.0,
            "avg_peak_context_tokens": 0.0,
            "max_peak_context_tokens": 0,
            "avg_turns": 0.0,
            "avg_wall_clock_sec": 0.0,
            "total_wall_clock_sec": 0.0,
            "avg_index_time_sec": 0.0,
            "avg_est_usd": 0.0,
            "total_est_usd": 0.0,
        }
    passed = sum(1 for t in trials if t.passed)
    tot_tok = sum(t.total_tokens for t in trials)
    tot_wall = sum(t.wall_clock_sec for t in trials)
    tot_usd = sum(t.est_usd for t in trials)
    return {
        "trials": n,
        "passed_trials": passed,
        "pass_at_1": round(passed / n, 4),
        "total_session_tokens": tot_tok,
        "avg_total_tokens": round(tot_tok / n, 1),
        "avg_peak_context_tokens": round(sum(t.peak_context_tokens for t in trials) / n, 1),
        "max_peak_context_tokens": max(t.peak_context_tokens for t in trials),
        "avg_turns": round(sum(t.turns for t in trials) / n, 2),
        "avg_wall_clock_sec": round(tot_wall / n, 2),
        "total_wall_clock_sec": round(tot_wall, 2),
        "avg_index_time_sec": round(sum(t.index_time_sec for t in trials) / n, 3),
        "avg_est_usd": round(tot_usd / n, 6),
        "total_est_usd": round(tot_usd, 6),
    }


def _pct_savings(baseline: float, candidate: float) -> float:
    if baseline <= 0:
        return 0.0
    return round((1.0 - (candidate / baseline)) * 100.0, 2)


def aggregate_e2e_report(
    trials: list[TrialResult],
    tasks: list[E2ETask],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate per-mode, per-group, per-category, and per-task E2E metrics."""
    modes_present = [m for m in VALID_MODES if any(t.mode == m for t in trials)]
    by_mode = {m: _summarize_trials([t for t in trials if t.mode == m]) for m in modes_present}

    comparison: dict[str, Any] = {}
    if "rg" in by_mode and "microindex" in by_mode:
        rg_s = by_mode["rg"]
        mi_s = by_mode["microindex"]
        comparison = {
            "pass_at_1_delta_pp": round((mi_s["pass_at_1"] - rg_s["pass_at_1"]) * 100.0, 2),
            "token_savings_pct": _pct_savings(rg_s["avg_total_tokens"], mi_s["avg_total_tokens"]),
            "peak_context_savings_pct": _pct_savings(
                rg_s["avg_peak_context_tokens"], mi_s["avg_peak_context_tokens"]
            ),
            "turns_delta": round(mi_s["avg_turns"] - rg_s["avg_turns"], 2),
            "wall_clock_delta_sec": round(mi_s["avg_wall_clock_sec"] - rg_s["avg_wall_clock_sec"], 2),
            "usd_savings_pct": _pct_savings(rg_s["total_est_usd"], mi_s["total_est_usd"]),
        }

    groups = sorted({t.group for t in tasks})
    by_group: dict[str, dict[str, Any]] = {}
    for grp in groups:
        by_group[grp] = {
            m: _summarize_trials([tr for tr in trials if tr.group == grp and tr.mode == m])
            for m in modes_present
        }

    categories = sorted({t.category for t in tasks})
    by_category: dict[str, dict[str, Any]] = {}
    for cat in categories:
        by_category[cat] = {
            m: _summarize_trials([tr for tr in trials if tr.category == cat and tr.mode == m])
            for m in modes_present
        }

    per_task: list[dict[str, Any]] = []
    for task in tasks:
        row: dict[str, Any] = {
            "task_id": task.id,
            "category": task.category,
            "group": task.group,
            "title": task.title,
        }
        for m in modes_present:
            row[m] = _summarize_trials([tr for tr in trials if tr.task_id == task.id and tr.mode == m])
        if "rg" in row and "microindex" in row:
            row["token_savings_pct"] = _pct_savings(
                row["rg"]["avg_total_tokens"], row["microindex"]["avg_total_tokens"]
            )
        per_task.append(row)

    return {
        "metadata": metadata,
        "summary_by_mode": by_mode,
        "comparison": comparison,
        "by_group": by_group,
        "by_category": by_category,
        "per_task": per_task,
        "trials": [asdict(t) for t in trials],
    }


def run_e2e_eval(
    *,
    project_dir: str | Path = ".",
    tasks_path: str | Path = "benchmarks/e2e_tasks.json",
    git_ref: str = "HEAD",
    modes: list[str] | None = None,
    repeats: int = 2,
    task_ids: list[str] | None = None,
    agent_provider: str = "auto",
    agent_model: str | None = None,
    embed_provider: str = "local",
    embed_model: str | None = None,
    embedder: EmbeddingProvider | None = None,
    max_turns_override: int | None = None,
    no_repo_map: bool = False,
    temperature: float = 0.0,
    timeout: int = 120,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
) -> dict[str, Any]:
    """Execute the full E2E evaluation across clean git worktrees and return report dict."""
    repo_dir = Path(project_dir).expanduser().resolve()
    if not (repo_dir / ".git").exists():
        raise ValueError(f"Project directory must be a git repository: {repo_dir}")

    chosen_modes = modes or list(VALID_MODES)
    for m in chosen_modes:
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{m}'. Expected one of: {', '.join(VALID_MODES)}")

    tasks = load_e2e_tasks(tasks_path, task_ids=task_ids)
    runner = AgentRunner(
        provider=agent_provider,
        model=agent_model,
        temperature=temperature,
        timeout=timeout,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )

    shared_embedder = embedder
    if "microindex" in chosen_modes and shared_embedder is None:
        shared_embedder = create_embedding_provider(provider=embed_provider, model=embed_model)

    trials: list[TrialResult] = []
    with tempfile.TemporaryDirectory(prefix="microindex_e2e_") as tmp_root:
        tmp_base = Path(tmp_root)
        for task in tasks:
            for repeat_idx in range(1, max(1, repeats) + 1):
                for mode in chosen_modes:
                    wt_name = f"{task.id}_{mode}_r{repeat_idx}"
                    with isolated_worktree(repo_dir, tmp_base, wt_name, git_ref=git_ref) as wt_dir:
                        t_start = time.perf_counter()
                        error_msg = ""
                        turn_records: list[TurnRecord] = []
                        toolkit = WorktreeToolkit(
                            wt_dir,
                            mode,
                            embedder=shared_embedder,
                            no_repo_map=no_repo_map,
                        )
                        try:
                            turn_records, error_msg = runner.run(
                                task,
                                toolkit,
                                max_turns_override=max_turns_override,
                            )
                        except Exception as exc:
                            error_msg = str(exc)

                        passed, val_rc, val_out, files_changed = run_task_validator(task, wt_dir)
                        wall_sec = round(time.perf_counter() - t_start, 2)

                        total_in = sum(r.input_tokens for r in turn_records)
                        total_out = sum(r.output_tokens for r in turn_records)
                        peak_ctx = max((r.input_tokens for r in turn_records), default=0)
                        total_usd = round(sum(r.est_usd for r in turn_records), 6)

                        trials.append(
                            TrialResult(
                                task_id=task.id,
                                category=task.category,
                                group=task.group,
                                mode=mode,
                                repeat=repeat_idx,
                                passed=passed and not error_msg,
                                validator_exit_code=val_rc,
                                validator_output=val_out,
                                files_changed=files_changed,
                                turns=len(turn_records),
                                total_input_tokens=total_in,
                                total_output_tokens=total_out,
                                total_tokens=total_in + total_out,
                                peak_context_tokens=peak_ctx,
                                wall_clock_sec=wall_sec,
                                index_time_sec=toolkit.index_time_sec,
                                est_usd=total_usd,
                                error=error_msg,
                                tool_call_counts=dict(toolkit.tool_call_counts),
                                turn_records=turn_records,
                            )
                        )

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "project_dir": str(repo_dir),
        "project_name": repo_dir.name,
        "git_ref": git_ref,
        "target_git_ref": _get_git_ref(repo_dir, git_ref),
        "microindex_version": _get_microindex_version(),
        "tasks_path": str(tasks_path),
        "num_tasks": len(tasks),
        "repeats": max(1, repeats),
        "modes": chosen_modes,
        "agent_provider": runner.provider,
        "agent_model": runner.model,
        "embed_provider": shared_embedder.provider_name if shared_embedder else embed_provider,
        "embed_model": shared_embedder.model_name if shared_embedder else (embed_model or "none"),
        "repo_map_enabled": not no_repo_map,
    }
    return aggregate_e2e_report(trials, tasks, metadata)


def _render_ascii_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    lines = [sep, header_line, sep]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    lines.append(sep)
    return "\n".join(lines)


def print_e2e_report(report: dict[str, Any]) -> None:
    """Print human-readable E2E evaluation summary and per-task comparison tables."""
    meta = report["metadata"]
    print(f"\nMicroIndex E2E Eval — {meta['project_name']} ({meta['target_git_ref']})")
    print(
        f"Agent: {meta['agent_provider']} ({meta['agent_model']}) | "
        f"Tasks: {meta['num_tasks']} x {meta['repeats']} repeats | "
        f"REPO_MAP: {'on' if meta['repo_map_enabled'] else 'off'}"
    )
    if meta["agent_provider"] == "mock":
        print("NOTE: Running in offline 'mock' provider mode (pipeline/token telemetry check, not live LLM).")

    by_mode = report["summary_by_mode"]
    mode_rows = []
    for mode, s in by_mode.items():
        mode_rows.append(
            [
                mode,
                f"{s['passed_trials']}/{s['trials']} ({s['pass_at_1'] * 100:.1f}%)",
                f"{s['avg_total_tokens']:.0f} (sum {s['total_session_tokens']})",
                f"{s['avg_peak_context_tokens']:.0f} (max {s['max_peak_context_tokens']})",
                f"{s['avg_turns']:.2f}",
                f"{s['avg_wall_clock_sec']:.2f}s",
                f"${s['total_est_usd']:.4f}",
            ]
        )
    print(
        _render_ascii_table(
            ["Mode", "pass@1", "Avg / Total Tokens", "Avg / Max Peak Ctx", "Avg Turns", "Avg Wall Time", "Total Est. USD"],
            mode_rows,
        )
    )

    comp = report.get("comparison") or {}
    if comp:
        print(
            f"Delta (microindex vs rg): pass@1 {comp['pass_at_1_delta_pp']:+.1f} pp | "
            f"Tokens {comp['token_savings_pct']:+.1f}% savings | "
            f"Peak Ctx {comp['peak_context_savings_pct']:+.1f}% savings | "
            f"Turns {comp['turns_delta']:+.2f} | "
            f"USD {comp['usd_savings_pct']:+.1f}% savings"
        )


def render_e2e_markdown_report(report: dict[str, Any]) -> str:
    """Render Markdown comparison report with summary, group breakdown, and per-task metrics."""
    meta = report["metadata"]
    by_mode = report["summary_by_mode"]
    comp = report.get("comparison") or {}

    lines = [
        f"# MicroIndex E2E Evaluation Report (`{meta['project_name']}`)",
        "",
        f"- **Generated:** `{meta['generated_at_utc']}`",
        f"- **Git Ref:** `{meta['target_git_ref']}` | **MicroIndex Version:** `{meta['microindex_version']}`",
        f"- **Agent Provider / Model:** `{meta['agent_provider']}` (`{meta['agent_model']}`)",
        f"- **Embeddings:** `{meta['embed_provider']}` (`{meta['embed_model']}`) | **REPO_MAP:** `{'on' if meta['repo_map_enabled'] else 'off'}`",
        f"- **Tasks / Repeats:** `{meta['num_tasks']}` tasks × `{meta['repeats']}` repeats",
        "",
    ]

    if meta["agent_provider"] == "mock":
        lines.extend(
            [
                "> **Warning (`mock` provider):** Offline simulated tool-calling run for pipeline verification; "
                "use a live LLM provider (`gemini`, `openai`, `anthropic`, or `ollama`) for real `pass@1` benchmarks.",
                "",
            ]
        )

    lines.extend(["## Overall Comparison (`rg + Targeted ±30L` vs `microindex-mcp`)", ""])
    if "rg" in by_mode and "microindex" in by_mode:
        rg_s = by_mode["rg"]
        mi_s = by_mode["microindex"]
        lines.extend(
            [
                "| Metric | `rg + Targeted (±30L)` | `microindex-mcp` | Delta / Savings |",
                "|---|---:|---:|---:|",
                f"| **pass@1** | `{rg_s['pass_at_1'] * 100:.1f}%` ({rg_s['passed_trials']}/{rg_s['trials']}) | `{mi_s['pass_at_1'] * 100:.1f}%` ({mi_s['passed_trials']}/{mi_s['trials']}) | `{comp['pass_at_1_delta_pp']:+.1f} pp` |",
                f"| **Total Session Tokens (Sum)** | `{rg_s['total_session_tokens']}` | `{mi_s['total_session_tokens']}` | `{comp['token_savings_pct']:+.2f}%` |",
                f"| **Avg Tokens / Run** | `{rg_s['avg_total_tokens']:.1f}` | `{mi_s['avg_total_tokens']:.1f}` | `{comp['token_savings_pct']:+.2f}%` |",
                f"| **Avg Peak Context** | `{rg_s['avg_peak_context_tokens']:.1f}` | `{mi_s['avg_peak_context_tokens']:.1f}` | `{comp['peak_context_savings_pct']:+.2f}%` |",
                f"| **Max Peak Context** | `{rg_s['max_peak_context_tokens']}` | `{mi_s['max_peak_context_tokens']}` | — |",
                f"| **Avg Turns Count** | `{rg_s['avg_turns']:.2f}` | `{mi_s['avg_turns']:.2f}` | `{comp['turns_delta']:+.2f}` |",
                f"| **Avg Wall-Clock Time** | `{rg_s['avg_wall_clock_sec']:.2f}s` | `{mi_s['avg_wall_clock_sec']:.2f}s` | `{comp['wall_clock_delta_sec']:+.2f}s` |",
                f"| **Total Est. USD** | `${rg_s['total_est_usd']:.4f}` | `${mi_s['total_est_usd']:.4f}` | `{comp['usd_savings_pct']:+.2f}%` |",
                f"| **Avg Est. USD / Run** | `${rg_s['avg_est_usd']:.4f}` | `${mi_s['avg_est_usd']:.4f}` | `{comp['usd_savings_pct']:+.2f}%` |",
                "",
            ]
        )
    else:
        lines.extend(["| Mode | pass@1 | Total Session Tokens | Avg Peak Context | Avg Turns | Avg Wall Time | Total Est. USD |", "|---|---:|---:|---:|---:|---:|---:|"])
        for mode, s in by_mode.items():
            lines.append(
                f"| `{mode}` | `{s['pass_at_1'] * 100:.1f}%` ({s['passed_trials']}/{s['trials']}) | "
                f"`{s['total_session_tokens']}` | `{s['avg_peak_context_tokens']:.1f}` | "
                f"`{s['avg_turns']:.2f}` | `{s['avg_wall_clock_sec']:.2f}s` | `${s['total_est_usd']:.4f}` |"
            )
        lines.append("")

    lines.extend(["## Breakdown by Task Group (`multi_file_code` vs `ast_blindspot`)", ""])
    lines.extend(["| Group | Mode | pass@1 | Avg Session Tokens | Avg Peak Context | Avg Turns | Avg Wall Time | Total Est. USD |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for grp, mode_map in report["by_group"].items():
        for mode, s in mode_map.items():
            lines.append(
                f"| `{grp}` | `{mode}` | `{s['pass_at_1'] * 100:.1f}%` ({s['passed_trials']}/{s['trials']}) | "
                f"`{s['avg_total_tokens']:.1f}` | `{s['avg_peak_context_tokens']:.1f}` | "
                f"`{s['avg_turns']:.2f}` | `{s['avg_wall_clock_sec']:.2f}s` | `${s['total_est_usd']:.4f}` |"
            )
    lines.append("")

    lines.extend(["## Per-Task Breakdown", ""])
    if "rg" in by_mode and "microindex" in by_mode:
        lines.extend(
            [
                "| Task ID | Category | rg pass@1 | MI pass@1 | rg Tok | MI Tok | Tok Savings | rg Peak | MI Peak | rg Turns | MI Turns | rg Time | MI Time | rg USD | MI USD |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["per_task"]:
            rg_t = row["rg"]
            mi_t = row["microindex"]
            lines.append(
                f"| `{row['task_id']}` | `{row['category']}` | "
                f"`{rg_t['pass_at_1'] * 100:.0f}%` | `{mi_t['pass_at_1'] * 100:.0f}%` | "
                f"`{rg_t['avg_total_tokens']:.0f}` | `{mi_t['avg_total_tokens']:.0f}` | `{row.get('token_savings_pct', 0.0):+.1f}%` | "
                f"`{rg_t['avg_peak_context_tokens']:.0f}` | `{mi_t['avg_peak_context_tokens']:.0f}` | "
                f"`{rg_t['avg_turns']:.1f}` | `{mi_t['avg_turns']:.1f}` | "
                f"`{rg_t['avg_wall_clock_sec']:.2f}s` | `{mi_t['avg_wall_clock_sec']:.2f}s` | "
                f"`${rg_t['total_est_usd']:.4f}` | `${mi_t['total_est_usd']:.4f}` |"
            )
    else:
        lines.extend(
            [
                "| Task ID | Category | Mode | pass@1 | Avg Tok | Avg Peak | Avg Turns | Avg Time | Total USD |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["per_task"]:
            for mode in by_mode:
                s = row[mode]
                lines.append(
                    f"| `{row['task_id']}` | `{row['category']}` | `{mode}` | "
                    f"`{s['pass_at_1'] * 100:.0f}%` | `{s['avg_total_tokens']:.0f}` | "
                    f"`{s['avg_peak_context_tokens']:.0f}` | `{s['avg_turns']:.1f}` | "
                    f"`{s['avg_wall_clock_sec']:.2f}s` | `${s['total_est_usd']:.4f}` |"
                )
    lines.append("")
    return "\n".join(lines)


def save_e2e_report_files(
    report: dict[str, Any],
    report_dir: str | Path,
    *,
    json_out: str | Path | None = None,
    md_out: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save E2E Markdown + JSON reports."""
    meta = report["metadata"]
    safe = lambda val: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val)).strip("_") or "unknown"

    out_dir = Path(report_dir) / safe(meta["project_name"]) / safe(meta["microindex_version"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"e2e_{safe(meta['agent_provider'])}__{safe(meta['agent_model'])}_{stamp}"

    md_path = Path(md_out) if md_out else (out_dir / f"{stem}.md")
    json_path = Path(json_out) if json_out else (out_dir / f"{stem}.json")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    md_path.write_text(render_e2e_markdown_report(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run E2E task-completion benchmark (rg vs microindex-mcp) in clean git worktrees."
    )
    parser.add_argument("--project", default=".", help="Git repository root to evaluate (default: .).")
    parser.add_argument("--tasks", default="benchmarks/e2e_tasks.json", help="Path to E2E tasks JSON.")
    parser.add_argument("--git-ref", default="HEAD", help="Git ref/branch/commit for worktrees (default: HEAD).")
    parser.add_argument("--modes", default="rg,microindex", help="Comma-separated modes: rg,microindex.")
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per task per mode (default: 2).")
    parser.add_argument("--task-ids", default="", help="Optional comma-separated subset of task IDs.")
    parser.add_argument(
        "--agent-provider",
        choices=VALID_PROVIDERS,
        default="auto",
        help="LLM agent provider (default: auto).",
    )
    parser.add_argument("--agent-model", default=None, help="Agent LLM model override.")
    parser.add_argument("--embed-provider", default="local", help="MicroIndex embedding provider (default: local).")
    parser.add_argument("--embed-model", default=None, help="MicroIndex embedding model override.")
    parser.add_argument("--max-turns", type=int, default=None, help="Override max turns per task.")
    parser.add_argument("--no-repo-map", action="store_true", help="Disable .microindex/REPO_MAP.md injection.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Agent sampling temperature (default: 0.0).")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP request timeout in seconds (default: 120).")
    parser.add_argument("--input-price-per-1m", type=float, default=None, help="Override input USD per 1M tokens.")
    parser.add_argument("--output-price-per-1m", type=float, default=None, help="Override output USD per 1M tokens.")
    parser.add_argument("--report-dir", default="benchmarks/reports", help="Output directory for reports.")
    parser.add_argument("--json-out", default=None, help="Optional explicit JSON report path.")
    parser.add_argument("--md-out", default=None, help="Optional explicit Markdown report path.")
    parser.add_argument("--no-save", action="store_true", help="Print results without saving report files.")

    args = parser.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    task_ids = [t.strip() for t in args.task_ids.split(",") if t.strip()] or None

    report = run_e2e_eval(
        project_dir=args.project,
        tasks_path=args.tasks,
        git_ref=args.git_ref,
        modes=modes,
        repeats=args.repeats,
        task_ids=task_ids,
        agent_provider=args.agent_provider,
        agent_model=args.agent_model,
        embed_provider=args.embed_provider,
        embed_model=args.embed_model,
        max_turns_override=args.max_turns,
        no_repo_map=args.no_repo_map,
        temperature=args.temperature,
        timeout=args.timeout,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
    )
    print_e2e_report(report)

    if not args.no_save:
        md_path, json_path = save_e2e_report_files(
            report,
            args.report_dir,
            json_out=args.json_out,
            md_out=args.md_out,
        )
        print(f"\nSaved E2E report:\n  Markdown: {md_path}\n  JSON:     {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
