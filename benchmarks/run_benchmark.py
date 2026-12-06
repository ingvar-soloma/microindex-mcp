"""Benchmark MicroIndex (AST + Vector) vs Baseline (Grep + Full-File Read) using tiktoken."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lancedb
import tiktoken

# Ensure repository root is importable when executed as `python benchmarks/run_benchmark.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import __version__ as _MICROINDEX_PKG_VERSION
from src.embeddings import create_embedding_provider
from src.indexer import (
    TABLE_NAME,
    discover_source_files,
    resolve_db_dir,
    resolve_project_dir,
    search_index,
    update_index,
)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "how",
    "does",
    "are",
    "from",
    "into",
    "within",
    "stay",
    "when",
    "that",
    "this",
    "what",
    "where",
    "which",
    "code",
    "file",
    "files",
}


def _get_git_ref(repo_dir: Path) -> str:
    """Return exact git tag if present, otherwise short commit SHA, or 'nogit'."""
    if not (repo_dir / ".git").exists():
        return "nogit"
    for args in (["describe", "--tags", "--exact-match"], ["rev-parse", "--short", "HEAD"]):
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


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, math.floor(pct * (len(sorted_values) - 1)))
    return sorted_values[idx]


def _extract_grep_keywords(query_item: dict[str, Any]) -> list[str]:
    explicit = query_item.get("grep_keywords")
    if isinstance(explicit, list) and explicit:
        return [str(k).lower() for k in explicit if str(k).strip()]
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", str(query_item.get("query", "")))
    return [tok.lower() for tok in tokens if tok.lower() not in _STOPWORDS][:5]


def _prepare_baseline_corpus(
    project_dir: Path,
    source_files: list[Path],
    encoding: tiktoken.Encoding,
) -> tuple[list[tuple[str, list[str], str, int]], int]:
    """Pre-read and pre-tokenize repository files once for baseline simulations."""
    corpus: list[tuple[str, list[str], str, int]] = []
    total_repo_tokens = 0
    for path in source_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        rel_path = path.relative_to(project_dir).as_posix()
        lines = text.splitlines()
        rel_text = f"{rel_path}\n{text}".lower()
        tok_count = len(encoding.encode(text, disallowed_special=()))
        corpus.append((rel_path, lines, rel_text, tok_count))
        total_repo_tokens += tok_count
    return corpus, total_repo_tokens


def _baseline_grep_read(
    corpus: list[tuple[str, list[str], str, int]],
    total_repo_tokens: int,
    keywords: list[str],
) -> tuple[int, int]:
    """Simulate Baseline 1: keyword grep, then read all matching files in full."""
    matched_tokens = 0
    matched_files = 0

    for _rel_path, _lines, rel_text, tok_count in corpus:
        if keywords and any(kw in rel_text for kw in keywords):
            matched_tokens += tok_count
            matched_files += 1

    # If grep finds nothing (pure semantic mismatch), agent falls back to scanning files.
    if matched_files == 0:
        return total_repo_tokens, len(corpus)
    return matched_tokens, matched_files


def _merge_line_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    sorted_iv = sorted(intervals)
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _baseline_rg_targeted_read(
    corpus: list[tuple[str, list[str], str, int]],
    total_repo_tokens: int,
    keywords: list[str],
    encoding: tiktoken.Encoding,
    expected_files: set[str],
    expected_terms: list[str],
    *,
    top_k: int = 5,
    window_lines: int = 30,
    max_windows_per_file: int = 3,
    max_rg_lines: int = 50,
) -> tuple[int, int, bool]:
    """Simulate Baseline 2: `rg -n` search + targeted ±window_lines reads on top-K files."""
    if not keywords:
        return total_repo_tokens, len(corpus), False

    file_matches: list[tuple[int, int, str, list[str], list[int]]] = []
    for rel_path, lines, _rel_text, _tok_count in corpus:
        matched_lines: list[int] = []
        matched_kws: set[str] = set()
        for idx, line in enumerate(lines):
            low = line.lower()
            hit_kws = [kw for kw in keywords if kw in low]
            if hit_kws:
                matched_lines.append(idx)
                matched_kws.update(hit_kws)
        if matched_lines:
            file_matches.append((len(matched_kws), len(matched_lines), rel_path, lines, matched_lines))

    if not file_matches:
        return total_repo_tokens, len(corpus), False

    file_matches.sort(key=lambda item: (-item[0], -item[1], item[2]))

    # 1) Token cost of `rg -n` output (capped at max_rg_lines, like `rg -n ... | head -n 50`).
    rg_output_lines: list[str] = []
    for _distinct, _cnt, rel_path, lines, matched_lines in file_matches:
        for ln in matched_lines:
            rg_output_lines.append(f"{rel_path}:{ln + 1}:{lines[ln][:200]}")
            if len(rg_output_lines) >= max_rg_lines:
                break
        if len(rg_output_lines) >= max_rg_lines:
            break

    # 2) Token cost of targeted line-window reads across top_k ranked files.
    top_files = file_matches[:top_k]
    slice_parts: list[str] = []
    rg_hit = False

    for _distinct, _cnt, rel_path, lines, matched_lines in top_files:
        if not lines:
            continue
        selected_centers: list[int] = []
        for ln in matched_lines:
            if not selected_centers or all(abs(ln - c) > window_lines for c in selected_centers):
                selected_centers.append(ln)
                if len(selected_centers) >= max_windows_per_file:
                    break

        intervals = [
            (max(0, c - window_lines), min(len(lines) - 1, c + window_lines))
            for c in selected_centers
        ]
        merged = _merge_line_intervals(intervals)

        file_slice_texts: list[str] = []
        for start, end in merged:
            snippet = "\n".join(lines[start : end + 1])
            file_slice_texts.append(snippet)
            slice_parts.append(f"{rel_path}:{start + 1}-{end + 1}\n{snippet}")

        if rel_path in expected_files:
            if not expected_terms:
                rg_hit = True
            else:
                combined_low = "\n".join(file_slice_texts).lower()
                if any(term.lower() in combined_low for term in expected_terms):
                    rg_hit = True

    total_payload = "\n".join(rg_output_lines) + "\n\n" + "\n\n".join(slice_parts)
    rg_tokens = len(encoding.encode(total_payload, disallowed_special=()))
    return rg_tokens, len(top_files), rg_hit


def _find_ast_grep_binary() -> str | None:
    """Return path to ast-grep binary (`ast-grep` or `sg`) if installed and verified."""
    for candidate in ("ast-grep", "sg"):
        resolved = shutil.which(candidate)
        if not resolved:
            continue
        try:
            proc = subprocess.run(
                [resolved, "--version"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if "ast-grep" in (proc.stdout + proc.stderr).lower():
                return resolved
        except OSError:
            continue
    return None


def _baseline_ast_grep_read(
    ast_grep_bin: str,
    project_dir: Path,
    total_repo_tokens: int,
    keywords: list[str],
    encoding: tiktoken.Encoding,
    expected_files: set[str],
    expected_terms: list[str],
    *,
    top_k: int = 5,
) -> tuple[int, int, bool]:
    """Simulate structural `ast-grep` (`sg`) search + matched AST snippet reads."""
    ident_kws = [kw for kw in keywords if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", kw)][:4]
    if not ident_kws:
        return total_repo_tokens, 0, False

    file_snippets: dict[str, list[str]] = {}
    for kw in ident_kws:
        try:
            proc = subprocess.run(
                [ast_grep_bin, "run", "--pattern", kw, "--json=compact", str(project_dir)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode not in (0, 1) or not proc.stdout.strip():
                continue
            matches = json.loads(proc.stdout)
            if not isinstance(matches, list):
                continue
            for m in matches[:30]:
                raw_file = str(m.get("file") or "")
                if not raw_file:
                    continue
                try:
                    rel = Path(raw_file).resolve().relative_to(project_dir).as_posix()
                except ValueError:
                    rel = raw_file.replace("\\", "/")
                snippet = str(m.get("text") or "").strip()
                if snippet:
                    file_snippets.setdefault(rel, []).append(snippet[:600])
        except Exception:
            continue

    if not file_snippets:
        return total_repo_tokens, 0, False

    ranked = sorted(file_snippets.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:top_k]
    payload_parts: list[str] = []
    sg_hit = False
    for rel_path, snippets in ranked:
        joined = "\n".join(snippets[:5])
        payload_parts.append(f"{rel_path}\n{joined}")
        if rel_path in expected_files:
            if not expected_terms or any(t.lower() in joined.lower() for t in expected_terms):
                sg_hit = True

    sg_tokens = len(encoding.encode("\n\n".join(payload_parts), disallowed_special=()))
    return sg_tokens, len(ranked), sg_hit


def _is_chunk_relevant(hit: dict[str, Any], expected_files: set[str], expected_terms: list[str]) -> bool:
    if hit["file_path"] not in expected_files:
        return False
    if not expected_terms:
        return True
    haystack = hit["content"].lower()
    return any(term.lower() in haystack for term in expected_terms)


def run_benchmark(
    project_dir: str | Path = "examples/polyglot-mini",
    queries_path: str | Path = "benchmarks/queries_polyglot.json",
    *,
    top_k: int = 5,
    provider: str | None = None,
    model: str | None = None,
    db_dir: str | Path | None = None,
    skip_index: bool = False,
) -> dict[str, Any]:
    """Index project, run queries, and compute retrieval + token savings metrics."""
    resolved_project = resolve_project_dir(project_dir)
    resolved_db = resolve_db_dir(resolved_project, db_dir)
    queries_file = Path(queries_path)
    if not queries_file.is_absolute():
        queries_file = _REPO_ROOT / queries_file
    queries: list[dict[str, Any]] = json.loads(queries_file.read_text(encoding="utf-8"))

    embedder = create_embedding_provider(provider=provider, model=model)
    source_files = discover_source_files(resolved_project)
    if skip_index:
        index_stats = None
    else:
        index_stats = update_index(
            resolved_project,
            db_dir=resolved_db,
            embedder=embedder,
        )

    db = lancedb.connect(str(resolved_db))
    table = db.open_table(TABLE_NAME)
    encoding = tiktoken.get_encoding("o200k_base")
    baseline_corpus, total_repo_tokens = _prepare_baseline_corpus(resolved_project, source_files, encoding)
    print(f"[bench] Running {len(queries)} benchmark queries...", file=sys.stderr, flush=True)

    # Warm up embedding model & LanceDB mmap cache before timing queries.
    _ = search_index(
        resolved_project,
        query="warmup embedding model and vector index",
        top_k=1,
        db_dir=resolved_db,
        embedder=embedder,
        table=table,
    )

    per_query: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    hits = 0
    rg_hits = 0
    sg_hits = 0
    mrr_sum = 0.0
    precision_sum = 0.0
    total_ast_tokens = 0
    total_baseline_tokens = 0
    total_rg_tokens = 0
    total_sg_tokens = 0
    ast_grep_bin = _find_ast_grep_binary()

    for item in queries:
        query_text = str(item["query"])
        expected_files = {str(f).replace("\\", "/") for f in item.get("expected_files", [])}
        expected_terms = [str(t) for t in item.get("expected_terms", [])]

        t0 = time.perf_counter()
        results = search_index(
            resolved_project,
            query=query_text,
            top_k=top_k,
            db_dir=resolved_db,
            embedder=embedder,
            table=table,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        first_rank = None
        relevant_chunks = 0
        ast_payload_parts: list[str] = []

        for rank, hit in enumerate(results, start=1):
            if hit["file_path"] in expected_files and first_rank is None:
                first_rank = rank
            if _is_chunk_relevant(hit, expected_files, expected_terms):
                relevant_chunks += 1
            ast_payload_parts.append(
                f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']} ({hit['node_type']})\n{hit['content']}"
            )

        hit_at_k = first_rank is not None
        rr = (1.0 / first_rank) if first_rank is not None else 0.0
        chunk_precision = (relevant_chunks / len(results)) if results else 0.0

        ast_tokens = len(encoding.encode("\n\n".join(ast_payload_parts), disallowed_special=()))
        grep_keywords = _extract_grep_keywords(item)
        baseline_tokens, baseline_files = _baseline_grep_read(
            baseline_corpus, total_repo_tokens, grep_keywords
        )
        rg_tokens, rg_files, rg_hit = _baseline_rg_targeted_read(
            baseline_corpus,
            total_repo_tokens,
            grep_keywords,
            encoding,
            expected_files,
            expected_terms,
            top_k=top_k,
        )

        savings_pct = (
            ((baseline_tokens - ast_tokens) / baseline_tokens) * 100.0
            if baseline_tokens > 0
            else 0.0
        )
        rg_savings_pct = (
            ((rg_tokens - ast_tokens) / rg_tokens) * 100.0
            if rg_tokens > 0
            else 0.0
        )

        sg_tokens = 0
        sg_files = 0
        sg_hit = False
        sg_savings_pct = 0.0
        if ast_grep_bin is not None:
            sg_tokens, sg_files, sg_hit = _baseline_ast_grep_read(
                ast_grep_bin,
                resolved_project,
                total_repo_tokens,
                grep_keywords,
                encoding,
                expected_files,
                expected_terms,
                top_k=top_k,
            )
            sg_savings_pct = (
                ((sg_tokens - ast_tokens) / sg_tokens) * 100.0
                if sg_tokens > 0
                else 0.0
            )
            sg_hits += int(sg_hit)
            total_sg_tokens += sg_tokens

        hits += int(hit_at_k)
        rg_hits += int(rg_hit)
        mrr_sum += rr
        precision_sum += chunk_precision
        total_ast_tokens += ast_tokens
        total_baseline_tokens += baseline_tokens
        total_rg_tokens += rg_tokens

        q_entry: dict[str, Any] = {
            "id": item.get("id", f"q_{len(per_query) + 1}"),
            "category": item.get("category", "general"),
            "hit_at_k": hit_at_k,
            "first_rank": first_rank,
            "reciprocal_rank": round(rr, 4),
            "chunk_precision": round(chunk_precision, 4),
            "latency_ms": round(latency_ms, 2),
            "ast_tokens": ast_tokens,
            "baseline_tokens": baseline_tokens,
            "baseline_files_read": baseline_files,
            "token_savings_pct": round(savings_pct, 2),
            "rg_hit_at_k": rg_hit,
            "rg_tokens": rg_tokens,
            "rg_files_read": rg_files,
            "rg_savings_pct": round(rg_savings_pct, 2),
        }
        if ast_grep_bin is not None:
            q_entry["sg_hit_at_k"] = sg_hit
            q_entry["sg_tokens"] = sg_tokens
            q_entry["sg_files_read"] = sg_files
            q_entry["sg_savings_pct"] = round(sg_savings_pct, 2)
        per_query.append(q_entry)

    n = max(1, len(queries))
    sorted_lat = sorted(latencies_ms)
    overall_savings = (
        ((total_baseline_tokens - total_ast_tokens) / total_baseline_tokens) * 100.0
        if total_baseline_tokens > 0
        else 0.0
    )
    overall_rg_savings = (
        ((total_rg_tokens - total_ast_tokens) / total_rg_tokens) * 100.0
        if total_rg_tokens > 0
        else 0.0
    )

    summary = {
        "microindex_version": _get_microindex_version(),
        "target_git_ref": _get_git_ref(resolved_project),
        "project_dir": str(resolved_project),
        "provider": embedder.provider_name,
        "model": embedder.model_name,
        "top_k": top_k,
        "num_queries": len(queries),
        "total_files": index_stats.total_files if index_stats is not None else len(source_files),
        "total_chunks": index_stats.total_chunks if index_stats is not None else table.count_rows(),
        "hit_at_5": round(hits / n, 4),
        "rg_hit_at_5": round(rg_hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "avg_chunk_precision": round(precision_sum / n, 4),
        "latency_avg_ms": round(sum(latencies_ms) / n, 2),
        "latency_p50_ms": round(_percentile(sorted_lat, 0.50), 2),
        "latency_p95_ms": round(_percentile(sorted_lat, 0.95), 2),
        "avg_ast_tokens_per_query": round(total_ast_tokens / n, 1),
        "avg_baseline_tokens_per_query": round(total_baseline_tokens / n, 1),
        "avg_rg_tokens_per_query": round(total_rg_tokens / n, 1),
        "total_ast_tokens": total_ast_tokens,
        "total_baseline_tokens": total_baseline_tokens,
        "total_rg_tokens": total_rg_tokens,
        "token_savings_pct": round(overall_savings, 2),
        "rg_token_savings_pct": round(overall_rg_savings, 2),
        "sg_available": ast_grep_bin is not None,
    }
    if ast_grep_bin is not None:
        overall_sg_savings = (
            ((total_sg_tokens - total_ast_tokens) / total_sg_tokens) * 100.0
            if total_sg_tokens > 0
            else 0.0
        )
        summary["sg_hit_at_5"] = round(sg_hits / n, 4)
        summary["avg_sg_tokens_per_query"] = round(total_sg_tokens / n, 1)
        summary["total_sg_tokens"] = total_sg_tokens
        summary["sg_token_savings_pct"] = round(overall_sg_savings, 2)

    return {"summary": summary, "per_query": per_query}


def _color(text: str, code: str) -> str:
    if os.getenv("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _render_ascii_table(
    headers: list[str],
    rows: list[list[str]],
    cell_colors: dict[tuple[int, int], str] | None = None,
) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(_color(h.ljust(widths[i]), "1;36") for i, h in enumerate(headers)) + " |"
    lines = [sep, header_line, sep]
    for r_idx, row in enumerate(rows):
        formatted_cells: list[str] = []
        for c_idx, cell in enumerate(row):
            padded = cell.ljust(widths[c_idx])
            color_code = cell_colors.get((r_idx, c_idx)) if cell_colors else None
            formatted_cells.append(_color(padded, color_code) if color_code else padded)
        lines.append("| " + " | ".join(formatted_cells) + " |")
    lines.append(sep)
    return "\n".join(lines)


def print_report(report: dict[str, Any]) -> None:
    s = report["summary"]
    print(_color(f"\nMicroIndex Benchmark Report ({Path(s['project_dir']).name})", "1;36"))
    print(
        f"Provider: {s['provider']} ({s['model']}) | Files: {s['total_files']} | "
        f"AST Chunks: {s['total_chunks']} | Queries: {s['num_queries']}\n"
    )

    top_k_label = f"Hit@{int(s.get('top_k', 5))}"
    hit_color = "1;32" if s["hit_at_5"] >= 0.80 else ("1;33" if s["hit_at_5"] >= 0.60 else "1;31")
    sav_color = "1;32" if s["token_savings_pct"] >= 80.0 else ("1;33" if s["token_savings_pct"] >= 50.0 else "1;31")
    rg_sav = s.get("rg_token_savings_pct", 0.0)
    rg_sav_color = "1;32" if rg_sav >= 50.0 else ("1;33" if rg_sav >= 20.0 else "1;31")

    summary_rows = [
        [top_k_label + " (MicroIndex)", f"{s['hit_at_5']:.2f} ({s['hit_at_5'] * 100:.1f}%)"],
        [top_k_label + " (rg + Targeted)", f"{s['rg_hit_at_5']:.2f} ({s['rg_hit_at_5'] * 100:.1f}%)"],
        ["MRR", f"{s['mrr']:.4f}"],
        ["Avg Chunk Precision", f"{s['avg_chunk_precision']:.2f} ({s['avg_chunk_precision'] * 100:.1f}%)"],
        [
            "Latency (Avg / P50 / P95)",
            f"{s['latency_avg_ms']:.1f} / {s['latency_p50_ms']:.1f} / {s['latency_p95_ms']:.1f} ms",
        ],
        ["Avg Tokens / Query (MicroIndex)", f"{s['avg_ast_tokens_per_query']:.1f} tok"],
        ["Avg Tokens / Query (Grep + Full-File)", f"{s['avg_baseline_tokens_per_query']:.1f} tok"],
        ["Avg Tokens / Query (rg + Targeted ±30L)", f"{s['avg_rg_tokens_per_query']:.1f} tok"],
        [
            "Total Tokens (AST vs Full / rg)",
            f"{s['total_ast_tokens']} vs {s['total_baseline_tokens']} / {s['total_rg_tokens']} tok",
        ],
        ["Token Savings vs Grep + Full-File", f"{s['token_savings_pct']:.2f}%"],
        ["Token Savings vs rg + Targeted ±30L", f"{rg_sav:.2f}%"],
    ]
    if s.get("sg_available"):
        summary_rows.extend(
            [
                [top_k_label + " (ast-grep / sg)", f"{s['sg_hit_at_5']:.2f} ({s['sg_hit_at_5'] * 100:.1f}%)"],
                ["Avg Tokens / Query (ast-grep / sg)", f"{s['avg_sg_tokens_per_query']:.1f} tok"],
                ["Token Savings vs ast-grep (sg)", f"{s['sg_token_savings_pct']:.2f}%"],
            ]
        )
    print(
        _render_ascii_table(
            ["Metric", "Value"],
            summary_rows,
            cell_colors={(0, 1): hit_color, (9, 1): sav_color, (10, 1): rg_sav_color},
        )
    )

    print(_color("\nPer-Query Breakdown:\n", "1;36"))
    query_rows: list[list[str]] = []
    query_colors: dict[tuple[int, int], str] = {}
    for r_idx, q in enumerate(report["per_query"]):
        status = "PASS" if q["hit_at_k"] else "MISS"
        rg_status = "PASS" if q.get("rg_hit_at_k") else "MISS"
        query_colors[(r_idx, 2)] = "1;32" if q["hit_at_k"] else "1;31"
        query_colors[(r_idx, 3)] = "1;32" if q.get("rg_hit_at_k") else "1;31"
        query_colors[(r_idx, 10)] = "32" if q["token_savings_pct"] >= 80.0 else ("33" if q["token_savings_pct"] >= 50.0 else "31")
        rg_q_sav = q.get("rg_savings_pct", 0.0)
        query_colors[(r_idx, 11)] = "32" if rg_q_sav >= 50.0 else ("33" if rg_q_sav >= 20.0 else "31")
        query_rows.append(
            [
                q["id"],
                q["category"],
                status,
                rg_status,
                f"{q['reciprocal_rank']:.2f}",
                f"{q['chunk_precision']:.2f}",
                f"{q['latency_ms']:.1f} ms",
                str(q["ast_tokens"]),
                str(q["baseline_tokens"]),
                str(q.get("rg_tokens", 0)),
                f"{q['token_savings_pct']:.1f}%",
                f"{rg_q_sav:.1f}%",
            ]
        )
    print(
        _render_ascii_table(
            [
                "Query ID",
                "Category",
                top_k_label,
                "rg Hit",
                "RR",
                "Prec",
                "Latency",
                "AST Tok",
                "Full Tok",
                "rg Tok",
                "vs Full",
                "vs rg",
            ],
            query_rows,
            cell_colors=query_colors,
        )
    )


def _render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    top_k_label = f"Hit@{int(s.get('top_k', 5))}"
    project_name = Path(s["project_dir"]).name
    lines = [
        f"# MicroIndex Benchmark Report (`{project_name}`)",
        "",
        f"- **Generated:** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        f"- **MicroIndex Version:** `{s.get('microindex_version', 'unknown')}` | **Target Ref:** `{s.get('target_git_ref', 'nogit')}`",
        f"- **Provider / Model:** `{s['provider']}` (`{s['model']}`)",
        f"- **Files / AST Chunks / Queries:** `{s['total_files']}` files | `{s['total_chunks']}` chunks | `{s['num_queries']}` queries",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **{top_k_label} (MicroIndex)** | `{s['hit_at_5']:.2f}` ({s['hit_at_5'] * 100:.1f}%) |",
        f"| **{top_k_label} (rg + Targeted)** | `{s.get('rg_hit_at_5', 0.0):.2f}` ({s.get('rg_hit_at_5', 0.0) * 100:.1f}%) |",
        f"| **MRR** | `{s['mrr']:.4f}` |",
        f"| **Avg Chunk Precision** | `{s['avg_chunk_precision']:.2f}` ({s['avg_chunk_precision'] * 100:.1f}%) |",
        f"| **Latency (Avg / P50 / P95)** | `{s['latency_avg_ms']:.1f} / {s['latency_p50_ms']:.1f} / {s['latency_p95_ms']:.1f} ms` |",
        f"| **Avg Tokens / Query (MicroIndex)** | `{s['avg_ast_tokens_per_query']:.1f} tok` |",
        f"| **Avg Tokens / Query (Grep + Full-File)** | `{s['avg_baseline_tokens_per_query']:.1f} tok` |",
        f"| **Avg Tokens / Query (rg + Targeted ±30L)** | `{s.get('avg_rg_tokens_per_query', 0.0):.1f} tok` |",
        f"| **Total Tokens (AST vs Full / rg)** | `{s['total_ast_tokens']} vs {s['total_baseline_tokens']} / {s.get('total_rg_tokens', 0)} tok` |",
        f"| **Token Savings vs Grep + Full-File** | **`{s['token_savings_pct']:.2f}%`** |",
        f"| **Token Savings vs rg + Targeted ±30L** | **`{s.get('rg_token_savings_pct', 0.0):.2f}%`** |",
        "",
        "## Per-Query Breakdown",
        "",
        f"| Query ID | Category | {top_k_label} | rg Hit | RR | Prec | Latency | AST Tok | Full Tok | rg Tok | vs Full | vs rg |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for q in report["per_query"]:
        status = "PASS" if q["hit_at_k"] else "MISS"
        rg_status = "PASS" if q.get("rg_hit_at_k") else "MISS"
        lines.append(
            f"| `{q['id']}` | `{q['category']}` | {status} | {rg_status} | {q['reciprocal_rank']:.2f} | "
            f"{q['chunk_precision']:.2f} | {q['latency_ms']:.1f} ms | {q['ast_tokens']} | "
            f"{q['baseline_tokens']} | {q.get('rg_tokens', 0)} | {q['token_savings_pct']:.1f}% | {q.get('rg_savings_pct', 0.0):.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def save_report_files(report: dict[str, Any], report_dir: str | Path) -> tuple[Path, Path]:
    """Save reports grouped by <project>/<microindex_version>/<provider>__<model>_<timestamp>."""
    s = report["summary"]
    safe = lambda val: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val)).strip("_") or "unknown"

    project_slug = safe(Path(s["project_dir"]).name)
    version_slug = safe(s.get("microindex_version", "unknown"))
    provider_slug = safe(s["provider"])
    model_slug = safe(s["model"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    out_dir = Path(report_dir) / project_slug / version_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{provider_slug}__{model_slug}_{stamp}"

    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark MicroIndex AST+Vector retrieval vs Baseline grep+read."
    )
    parser.add_argument("--project", default="examples/polyglot-mini", help="Target project path.")
    parser.add_argument(
        "--queries",
        default="benchmarks/queries_polyglot.json",
        help="Path to JSON query suite.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K chunks per query (default: 5).")
    parser.add_argument("--provider", default=None, help="Embedding provider override.")
    parser.add_argument("--model", default=None, help="Embedding model override.")
    parser.add_argument("--db-dir", default=None, help="Optional LanceDB directory override.")
    parser.add_argument("--skip-index", action="store_true", help="Benchmark existing LanceDB index without re-indexing.")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON metrics.")
    parser.add_argument(
        "--report-dir",
        default="benchmarks/reports",
        help="Directory to auto-save Markdown + JSON reports (default: benchmarks/reports).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save report files to --report-dir.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Also generate anonymized Markdown, social post text, and 1200x630 SVG viral card.",
    )
    parser.add_argument(
        "--share-label",
        default="Private Production Codebase",
        help="Anonymized project label for the viral social card.",
    )

    args = parser.parse_args(argv)
    report = run_benchmark(
        project_dir=args.project,
        queries_path=args.queries,
        top_k=args.top_k,
        provider=args.provider,
        model=args.model,
        db_dir=args.db_dir,
        skip_index=args.skip_index,
    )
    print_report(report)

    if not args.no_save:
        md_path, json_path = save_report_files(report, args.report_dir)
        print(_color(f"\nSaved benchmark report:\n  Markdown: {md_path}\n  JSON:     {json_path}", "36"))
        if args.share:
            from benchmarks.share_card import generate_share_bundle

            bundle = generate_share_bundle(
                report,
                out_dir=json_path.parent,
                stem=json_path.stem,
                label=args.share_label,
            )
            print(_color("Generated anonymized social share bundle:", "1;32"))
            for key, path in bundle.items():
                print(f"  {key:8s}: {path}")
    elif args.share:
        print(
            "[bench] Warning: --share was ignored because --no-save is set.",
            file=sys.stderr,
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
