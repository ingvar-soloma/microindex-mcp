"""Install MicroIndex into one or more target git repositories.

Performs an idempotent setup per repository:
1. Ensures ``.lancedb_data/`` and ``.microindex/`` are listed in ``.gitignore``.
2. Installs canonical ``.agent/rules/microindex.md`` and
   ``.agent/skills/microindex-code-discovery/SKILL.md``.
3. Installs or appends a non-blocking ``.git/hooks/post-commit`` auto-reindex hook.
4. Builds/updates the LanceDB index and generates ``.microindex/REPO_MAP.md``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

_GITIGNORE_ENTRIES = (".lancedb_data/", ".microindex/")


def ensure_gitignore(repo: Path, dry_run: bool = False) -> list[str]:
    gitignore = repo / ".gitignore"
    existing = gitignore.read_text(encoding="utf-8") if gitignore.is_file() else ""
    lines = {line.strip() for line in existing.splitlines()}
    missing = [entry for entry in _GITIGNORE_ENTRIES if entry not in lines and entry.rstrip("/") not in lines]
    if not missing or dry_run:
        return missing

    addition = "\n".join(missing) + "\n"
    if existing and not existing.endswith("\n"):
        addition = "\n" + addition
    gitignore.write_text(existing + addition, encoding="utf-8")
    return missing


def install_rules_and_skill(repo: Path, dry_run: bool = False) -> list[str]:
    updated: list[str] = []
    pairs = [
        (TEMPLATES_DIR / "AGENT_RULES.md", repo / ".agent" / "rules" / "microindex.md"),
        (TEMPLATES_DIR / "SKILL.md", repo / ".agent" / "skills" / "microindex-code-discovery" / "SKILL.md"),
    ]
    for src, dst in pairs:
        if not src.is_file():
            continue
        src_text = src.read_text(encoding="utf-8")
        if dst.is_file() and dst.read_text(encoding="utf-8") == src_text:
            continue
        updated.append(str(dst.relative_to(repo)))
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    return updated


def ensure_post_commit_hook(repo: Path, dry_run: bool = False) -> str:
    hooks_dir = repo / ".git" / "hooks"
    if not hooks_dir.is_dir():
        return "skipped (no .git/hooks)"

    py_bin = str(VENV_PYTHON if VENV_PYTHON.is_file() else Path(sys.executable))
    hook_file = hooks_dir / "post-commit"
    hook_cmd = (
        f'PROJECT_ROOT="$(git rev-parse --show-toplevel)"\n'
        f'HF_HUB_OFFLINE=1 "{py_bin}" -u -m src.indexer '
        f'--project "$PROJECT_ROOT" --db-dir "$PROJECT_ROOT/.lancedb_data" --generate-map >/dev/null 2>&1 &\n'
    )

    if hook_file.is_file():
        content = hook_file.read_text(encoding="utf-8")
        if "src.indexer" in content:
            return "up-to-date"
        if not dry_run:
            sep = "" if content.endswith("\n") else "\n"
            hook_file.write_text(content + sep + "\n# MicroIndex auto-reindex\n" + hook_cmd, encoding="utf-8")
            hook_file.chmod(hook_file.stat().st_mode | 0o111)
        return "appended"

    if not dry_run:
        hook_file.write_text("#!/usr/bin/env bash\n" + hook_cmd, encoding="utf-8")
        hook_file.chmod(0o755)
    return "created"


def run_index_and_map(repo: Path, dry_run: bool = False) -> tuple[bool, str]:
    if dry_run:
        return True, "dry-run"
    py_bin = str(VENV_PYTHON if VENV_PYTHON.is_file() else Path(sys.executable))
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if "PYTHONPATH" in env else str(REPO_ROOT)

    proc = subprocess.run(
        [
            py_bin,
            "-u",
            "-m",
            "src.indexer",
            "--project",
            str(repo),
            "--db-dir",
            str(repo / ".lancedb_data"),
            "--provider",
            "local",
            "--generate-map",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return False, " | ".join(err)
    summary = ""
    for line in proc.stdout.splitlines():
        if "Indexing completed" in line or "Scanned " in line:
            summary = line.strip()
    return True, summary or "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mi-install",
        description="Install MicroIndex (index, REPO_MAP, rules, skill, .gitignore, post-commit hook) into repositories.",
    )
    parser.add_argument("repos", nargs="+", type=Path, help="Target repository paths")
    parser.add_argument("--no-hook", action="store_true", help="Skip .git/hooks/post-commit setup")
    parser.add_argument("--no-index", action="store_true", help="Skip indexing and REPO_MAP generation")
    parser.add_argument("--dry-run", action="store_true", help="Preview actions without modifying files")
    args = parser.parse_args(argv)

    failures = 0
    for raw_path in args.repos:
        repo = raw_path.expanduser().resolve()
        if not repo.is_dir():
            print(f"[SKIP] Not a directory: {raw_path}", file=sys.stderr)
            continue
        if repo == REPO_ROOT:
            print(f"[SKIP] {repo.name} (self)")
            continue

        added_gi = ensure_gitignore(repo, dry_run=args.dry_run)
        updated_docs = install_rules_and_skill(repo, dry_run=args.dry_run)
        hook_status = "skipped" if args.no_hook else ensure_post_commit_hook(repo, dry_run=args.dry_run)
        ok, idx_msg = (True, "skipped") if args.no_index else run_index_and_map(repo, dry_run=args.dry_run)

        status = "OK" if ok else "FAIL"
        if not ok:
            failures += 1
        gi_str = f"+gitignore({','.join(added_gi)})" if added_gi else "gitignore=ok"
        docs_str = f"+docs({len(updated_docs)})" if updated_docs else "docs=ok"
        print(f"[{status}] {repo.name:<36} {gi_str} | {docs_str} | hook={hook_status} | {idx_msg}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
