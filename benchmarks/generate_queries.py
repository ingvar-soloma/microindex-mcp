"""Lightweight benchmark query generator from random git commits in a custom repository.

Produces a JSON query suite compatible with `benchmarks/run_benchmark.py`.
Supports:
  - `offline-template` (default): 100% local deterministic generation from commit messages & AST symbols (no LLM).
  - `ollama`: local Ollama chat/generate API (no code leaves your machine).
  - `openai` / `gemini`: cloud LLM synthesis (explicitly warns before sending code/diffs externally).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.indexer import discover_source_files
from src.languages.registry import get_supported_extensions

_CLOUD_PROVIDERS = {"openai", "gemini"}


def _color(text: str, code: str, *, stream: Any = None) -> str:
    target = stream or sys.stdout
    if os.getenv("NO_COLOR") or not hasattr(target, "isatty") or not target.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _run_git(project_dir: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(project_dir), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _confirm_external_code_access(provider: str, project_dir: Path, auto_yes: bool) -> bool:
    """Warn the user that an external LLM provider will receive repository code snippets."""
    if provider not in _CLOUD_PROVIDERS:
        return True

    print(
        _color("\n" + "=" * 72, "33", stream=sys.stderr) + "\n"
        + _color(f"PRIVACY WARNING: Provider '{provider}' will send commit messages and", "33;1", stream=sys.stderr) + "\n"
        + _color(f"code diff snippets from '{project_dir}' to an external LLM API.", "33", stream=sys.stderr) + "\n"
        "If this repository is private or NDA-protected, abort and use:\n"
        "  --provider ollama            (100% local LLM)\n"
        "  --provider offline-template  (zero LLM, deterministic)\n"
        + _color("=" * 72, "33", stream=sys.stderr),
        file=sys.stderr,
    )
    if auto_yes:
        return True
    try:
        answer = input("Proceed with sending code snippets to external LLM? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _sample_commits(
    project_dir: Path,
    *,
    count: int,
    max_history: int = 120,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample non-merge commits that touch 1..5 currently existing indexed source files."""
    supported_exts = get_supported_extensions()
    active_files = {
        p.relative_to(project_dir).as_posix()
        for p in discover_source_files(project_dir)
    }
    raw_log = _run_git(
        project_dir,
        ["log", "--no-merges", f"-n{max_history}", "--pretty=format:%H\t%s"],
    )
    candidates: list[dict[str, Any]] = []

    for line in raw_log.splitlines():
        if "\t" not in line:
            continue
        sha, subject = line.split("\t", 1)
        if not subject.strip():
            continue
        files_raw = _run_git(
            project_dir,
            ["-c", "core.quotePath=false", "diff-tree", "--no-commit-id", "--name-only", "-r", sha],
        )
        changed_files = [
            f.strip()
            for f in files_raw.splitlines()
            if f.strip()
            and Path(f.strip()).suffix.lower() in supported_exts
            and f.strip() in active_files
        ]
        if 1 <= len(changed_files) <= 5:
            candidates.append(
                {
                    "sha": sha,
                    "subject": subject.strip(),
                    "files": changed_files,
                }
            )

    if not candidates:
        raise RuntimeError(
            f"No non-merge commits touching supported extensions ({sorted(supported_exts)}) "
            f"were found in {project_dir}."
        )

    rng = random.Random(seed)
    if len(candidates) > count:
        return rng.sample(candidates, count)
    return candidates


def _get_commit_diff(project_dir: Path, sha: str, files: list[str], max_chars: int = 2400) -> str:
    diff = _run_git(project_dir, ["show", "--unified=2", "--no-color", sha, "--", *files])
    return diff[:max_chars]


def _extract_identifiers_from_diff(diff_text: str) -> list[str]:
    added_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    joined = "\n".join(added_lines)
    tokens = re.findall(r"\b(?:def|function|class|fn|func|const|export)\s+([A-Za-z_][A-Za-z0-9_]{2,})", joined)
    if not tokens:
        tokens = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{4,})\b", joined)
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen and tok.lower() not in {"return", "import", "string", "public", "private"}:
            seen.append(tok)
        if len(seen) >= 4:
            break
    return seen


def _generate_offline_query(idx: int, commit: dict[str, Any], diff_text: str) -> dict[str, Any]:
    terms = _extract_identifiers_from_diff(diff_text)
    subject_clean = re.sub(r"^(feat|fix|refactor|chore|perf|docs)(\([^)]+\))?:\s*", "", commit["subject"], flags=re.I)
    if terms:
        query = f"Where is {subject_clean} implemented ({', '.join(terms[:2])})?"
    else:
        query = f"Where is {subject_clean} implemented?"

    keywords = terms[:3] + [
        w.lower()
        for w in re.findall(r"[A-Za-z_]{4,}", subject_clean)
        if w.lower() not in {"with", "from", "into", "that", "this", "when", "where"}
    ][:3]

    return {
        "id": f"commit_{idx}_{commit['sha'][:7]}",
        "category": "commit_history",
        "source_commit": commit["sha"][:7],
        "query": query,
        "expected_files": commit["files"],
        "expected_terms": terms,
        "grep_keywords": list(dict.fromkeys(keywords))[:4],
    }


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"LLM API HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc


def _parse_llm_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _call_llm_for_query(
    provider: str,
    model: str | None,
    commit: dict[str, Any],
    diff_text: str,
) -> dict[str, Any]:
    prompt = (
        "Given this git commit subject, changed files, and diff snippet, generate ONE realistic "
        "developer code-search query to locate this functionality.\n"
        "Return ONLY valid JSON with keys: query (string), expected_terms (list of 2-3 symbol names), "
        "grep_keywords (list of 2-4 single-word grep terms).\n\n"
        f"Commit subject: {commit['subject']}\n"
        f"Changed files: {commit['files']}\n"
        f"Diff:\n{diff_text}\n"
    )

    if provider == "ollama":
        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        chosen_model = model or "llama3.1:8b"
        resp = _http_post_json(
            f"{base_url}/api/generate",
            {"model": chosen_model, "prompt": prompt, "stream": False, "format": "json"},
        )
        raw_text = resp["response"]
        in_tok = int(resp.get("prompt_eval_count", 0) or 0)
        out_tok = int(resp.get("eval_count", 0) or 0)
        usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not api_key and "api.openai.com" in base_url:
            raise ValueError("OPENAI_API_KEY is required for --provider openai.")
        chosen_model = model or "gpt-4o-mini"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        resp = _http_post_json(
            f"{base_url}/chat/completions",
            {
                "model": chosen_model,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            headers=headers,
        )
        raw_text = resp["choices"][0]["message"]["content"]
        raw_usage = resp.get("usage", {})
        in_tok = int(raw_usage.get("prompt_tokens", 0) or 0)
        out_tok = int(raw_usage.get("completion_tokens", 0) or 0)
        tot_tok = int(raw_usage.get("total_tokens", in_tok + out_tok) or 0)
        usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}
    elif provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for --provider gemini.")
        chosen_model = model or "gemini-3.8-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}"
            ":generateContent"
        )
        resp = _http_post_json(
            url,
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            },
            headers={"x-goog-api-key": api_key},
        )
        raw_text = resp["candidates"][0]["content"]["parts"][0]["text"]
        meta = resp.get("usageMetadata", {})
        in_tok = int(meta.get("promptTokenCount", 0) or 0)
        out_tok = int(meta.get("candidatesTokenCount", 0) or 0)
        tot_tok = int(meta.get("totalTokenCount", in_tok + out_tok) or 0)
        usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}
    else:
        raise ValueError(f"Unsupported generator provider: {provider}")

    parsed = _parse_llm_json(raw_text)
    return {
        "query": str(parsed["query"]).strip(),
        "expected_terms": [str(t) for t in parsed.get("expected_terms", [])][:4],
        "grep_keywords": [str(k) for k in parsed.get("grep_keywords", [])][:4],
        "usage": usage,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a custom benchmark query suite from random git commits."
    )
    parser.add_argument("--project", required=True, help="Path to target git repository.")
    parser.add_argument("--count", type=int, default=6, help="Number of random commits to sample.")
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path (default: benchmarks/queries_<repo_name>.json).",
    )
    parser.add_argument(
        "--provider",
        choices=("offline-template", "ollama", "openai", "gemini"),
        default="offline-template",
        help="Query synthesis mode (default: offline-template, zero external data).",
    )
    parser.add_argument("--model", default=None, help="Optional LLM model override.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for commit sampling.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Acknowledge external LLM code access without interactive prompt.",
    )

    args = parser.parse_args(argv)
    project_dir = Path(args.project).expanduser().resolve()
    if not (project_dir / ".git").exists():
        print(f"Error: '{project_dir}' is not a git repository.", file=sys.stderr)
        return 1

    if not _confirm_external_code_access(args.provider, project_dir, args.yes):
        print("Aborted. No code was sent to any external LLM.", file=sys.stderr)
        return 1

    commits = _sample_commits(project_dir, count=max(1, args.count), seed=args.seed)
    total = len(commits)
    print(
        f"[gen-queries] Sampled {total} commits from {project_dir.name}; "
        f"synthesizing queries via '{args.provider}'...",
        file=sys.stderr,
        flush=True,
    )

    if args.provider == "offline-template":
        generated = [
            _generate_offline_query(idx, commit, _get_commit_diff(project_dir, commit["sha"], commit["files"]))
            for idx, commit in enumerate(commits, start=1)
        ]
        total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    else:
        def _process_commit(idx_commit: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any], dict[str, int]]:
            idx, commit = idx_commit
            diff_text = _get_commit_diff(project_dir, commit["sha"], commit["files"])
            llm_data = _call_llm_for_query(args.provider, args.model, commit, diff_text)
            item = {
                "id": f"commit_{idx}_{commit['sha'][:7]}",
                "category": "commit_history",
                "source_commit": commit["sha"][:7],
                "query": llm_data["query"],
                "expected_files": commit["files"],
                "expected_terms": llm_data["expected_terms"],
                "grep_keywords": llm_data["grep_keywords"],
            }
            return idx, item, llm_data["usage"]

        results_by_idx: dict[int, dict[str, Any]] = {}
        total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_process_commit, (idx, commit)) for idx, commit in enumerate(commits, start=1)]
            completed = 0
            for fut in as_completed(futures):
                idx, item, usage = fut.result()
                results_by_idx[idx] = item
                total_usage["input_tokens"] += usage["input_tokens"]
                total_usage["output_tokens"] += usage["output_tokens"]
                total_usage["total_tokens"] += usage["total_tokens"]
                completed += 1
                tok_badge = _color(
                    f"{usage['input_tokens']} in + {usage['output_tokens']} out = {usage['total_tokens']} tok",
                    "36",
                    stream=sys.stderr,
                )
                done_badge = _color(f"{completed}/{total} ready ({item['source_commit']})", "32", stream=sys.stderr)
                print(
                    f"[gen-queries] {done_badge} | {tok_badge}",
                    file=sys.stderr,
                    flush=True,
                )
        generated = [results_by_idx[idx] for idx in sorted(results_by_idx)]

    if args.out:
        out_path = Path(args.out)
    else:
        repo_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", project_dir.name)
        out_path = _REPO_ROOT / "benchmarks" / f"queries_{repo_slug}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(generated, indent=2), encoding="utf-8")
    print(_color(f"Generated {len(generated)} benchmark queries -> {out_path}", "32;1"))
    if total_usage["total_tokens"] > 0:
        print(
            _color(
                f"LLM generation tokens ({args.provider}): "
                f"{total_usage['input_tokens']:,} in + {total_usage['output_tokens']:,} out = "
                f"{total_usage['total_tokens']:,} total tok",
                "36;1",
            )
        )
    print(
        f"Run benchmark with:\n  make bench TARGET={project_dir} QUERIES={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
