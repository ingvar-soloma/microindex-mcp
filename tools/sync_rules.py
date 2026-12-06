"""Diagnose and safely synchronize MicroIndex agent rules and skills across projects."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

MARKER_START = "<!-- microindex-mcp -->"
MARKER_END = "<!-- /microindex-mcp -->"

_PROJECT_MARKERS: frozenset[str] = frozenset(
    {
        ".git",
        ".lancedb_data",
        "pyproject.toml",
        "package.json",
        "composer.json",
        ".agent",
        ".agents",
        ".cursor",
        "CLAUDE.md",
        "AGENTS.md",
        "GEMINI.md",
    }
)

_STANDALONE_RULE_RELPATHS: tuple[str, ...] = (
    ".agent/rules/microindex.md",
    ".agents/rules/microindex.md",
    ".cursor/rules/microindex.mdc",
)

_STANDALONE_SKILL_RELPATHS: tuple[str, ...] = (
    ".agent/skills/microindex-code-discovery/SKILL.md",
    ".agents/skills/microindex-code-discovery/SKILL.md",
    ".claude/skills/microindex-code-discovery/SKILL.md",
    ".cursor/skills/microindex-code-discovery/SKILL.md",
    ".github/skills/microindex-code-discovery/SKILL.md",
)

_SHARED_RULE_RELPATHS: tuple[str, ...] = (
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
    ".github/copilot-instructions.md",
)

_FRONTMATTER_RE = re.compile(r"\A(---\r?\n.*?\r?\n---\r?\n)", re.DOTALL)
_CUSTOM_MENTION_RE = re.compile(r"\b(?:MicroIndex|search_code|get_code_chunk)\b", re.IGNORECASE)


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:8]


def _split_frontmatter(text: str) -> tuple[str, str]:
    """Split leading YAML frontmatter from markdown body."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return "", text
    return m.group(1), text[m.end() :]


def _is_project_root(path: Path) -> bool:
    return any((path / marker).exists() for marker in _PROJECT_MARKERS)


def discover_projects(paths: list[Path]) -> list[Path]:
    """Resolve input directories into deduplicated project root paths."""
    projects: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        target = raw.expanduser().resolve()
        if not target.is_dir():
            continue
        if _is_project_root(target):
            if target not in seen:
                seen.add(target)
                projects.append(target)
            continue

        for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and not child.name.startswith("."):
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    projects.append(resolved)
    return projects


@dataclass
class TargetFinding:
    """Diagnostic or update result for a single rule/skill file or missing expectation."""

    scope: str
    kind: str  # "rule" or "skill"
    mode: str  # "standalone", "marker", "custom", "missing"
    status: str  # "UP_TO_DATE", "OUTDATED", "CUSTOM", "MISSING", "UPDATED"
    path: str
    reason: str
    diff_text: str = ""
    _new_content: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, str]:
        data = asdict(self)
        data.pop("_new_content", None)
        return data


def _make_diff(old_text: str, new_text: str, label: str) -> str:
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
        )
    )
    return "".join(lines)


def _inspect_standalone_file(
    scope: str,
    kind: str,
    path: Path,
    canonical_text: str,
) -> TargetFinding:
    raw = path.read_text(encoding="utf-8", errors="replace")
    canonical_clean = canonical_text.strip()

    if kind == "rule":
        frontmatter, body = _split_frontmatter(raw)
        current_clean = body.strip()
        expected_full = f"{frontmatter}\n{canonical_clean}\n" if frontmatter else f"{canonical_clean}\n"
    else:
        current_clean = raw.strip()
        expected_full = f"{canonical_clean}\n"

    if current_clean == canonical_clean:
        return TargetFinding(
            scope=scope,
            kind=kind,
            mode="standalone",
            status="UP_TO_DATE",
            path=str(path),
            reason=f"matches canonical ({_short_hash(canonical_clean)})",
        )

    return TargetFinding(
        scope=scope,
        kind=kind,
        mode="standalone",
        status="OUTDATED",
        path=str(path),
        reason=f"hash {_short_hash(current_clean)} != canonical {_short_hash(canonical_clean)}",
        diff_text=_make_diff(raw, expected_full, path.name),
        _new_content=expected_full,
    )


def _inspect_shared_file(
    scope: str,
    path: Path,
    canonical_rule: str,
) -> TargetFinding | None:
    raw = path.read_text(encoding="utf-8", errors="replace")
    canonical_clean = canonical_rule.strip()

    start_idx = raw.find(MARKER_START)
    end_idx = raw.find(MARKER_END)
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        inner_start = start_idx + len(MARKER_START)
        current_inner = raw[inner_start:end_idx].strip()
        if current_inner == canonical_clean:
            return TargetFinding(
                scope=scope,
                kind="rule",
                mode="marker",
                status="UP_TO_DATE",
                path=str(path),
                reason=f"managed block up to date ({_short_hash(canonical_clean)})",
            )
        replacement = f"{MARKER_START}\n{canonical_clean}\n{MARKER_END}"
        updated_full = raw[:start_idx] + replacement + raw[end_idx + len(MARKER_END) :]
        return TargetFinding(
            scope=scope,
            kind="rule",
            mode="marker",
            status="OUTDATED",
            path=str(path),
            reason=f"managed block {_short_hash(current_inner)} != canonical {_short_hash(canonical_clean)}",
            diff_text=_make_diff(raw, updated_full, path.name),
            _new_content=updated_full,
        )

    matching_lines = [
        f"L{idx}: {line.strip()}"
        for idx, line in enumerate(raw.splitlines(), start=1)
        if _CUSTOM_MENTION_RE.search(line)
    ]
    if matching_lines:
        return TargetFinding(
            scope=scope,
            kind="rule",
            mode="custom",
            status="CUSTOM",
            path=str(path),
            reason=f"unmanaged MicroIndex rules ({len(matching_lines)} lines); review manually or wrap in markers",
            diff_text="\n".join(matching_lines[:15]),
        )
    return None


def scan_targets(
    project_dirs: list[Path],
    templates_dir: Path,
    include_global: bool = False,
    home_dir: Path | None = None,
) -> list[TargetFinding]:
    """Scan projects (and optionally user-home global configs) for rule/skill drift."""
    rule_tpl_path = templates_dir / "AGENT_RULES.md"
    skill_tpl_path = templates_dir / "SKILL.md"
    if not rule_tpl_path.is_file() or not skill_tpl_path.is_file():
        raise FileNotFoundError(f"Canonical templates missing in {templates_dir}")

    canonical_rule = rule_tpl_path.read_text(encoding="utf-8")
    canonical_skill = skill_tpl_path.read_text(encoding="utf-8")

    findings: list[TargetFinding] = []
    home = (home_dir or Path.home()).expanduser().resolve()
    has_global_skill = False

    if include_global:
        global_shared = (
            home / ".gemini/GEMINI.md",
            home / ".claude/CLAUDE.md",
            home / ".codex/AGENTS.md",
        )
        for gp in global_shared:
            if gp.is_file():
                f = _inspect_shared_file("GLOBAL", gp, canonical_rule)
                if f is not None:
                    findings.append(f)

        global_rule = home / ".gemini/antigravity/rules/microindex.md"
        if global_rule.is_file():
            findings.append(_inspect_standalone_file("GLOBAL", "rule", global_rule, canonical_rule))

        global_skills = (
            home / ".gemini/antigravity/skills/microindex-code-discovery/SKILL.md",
            home / ".claude/skills/microindex-code-discovery/SKILL.md",
            home / ".agents/skills/microindex-code-discovery/SKILL.md",
        )
        for gs in global_skills:
            if gs.is_file():
                has_global_skill = True
                findings.append(_inspect_standalone_file("GLOBAL", "skill", gs, canonical_skill))

    for proj in discover_projects(project_dirs):
        scope = proj.name
        found_rule = False
        found_skill = False
        checked_paths: set[Path] = set()

        for rel in _STANDALONE_RULE_RELPATHS:
            p = proj / rel
            if p.is_file():
                checked_paths.add(p.resolve())
                found_rule = True
                findings.append(_inspect_standalone_file(scope, "rule", p, canonical_rule))

        for rel in _STANDALONE_SKILL_RELPATHS:
            p = proj / rel
            if p.is_file():
                checked_paths.add(p.resolve())
                found_skill = True
                findings.append(_inspect_standalone_file(scope, "skill", p, canonical_skill))

        shared_candidates: list[Path] = [proj / rel for rel in _SHARED_RULE_RELPATHS]
        for rdir in (".agent/rules", ".agents/rules"):
            d = proj / rdir
            if d.is_dir():
                shared_candidates.extend(sorted(d.glob("*.md")))

        for cand in shared_candidates:
            if not cand.is_file() or cand.resolve() in checked_paths:
                continue
            checked_paths.add(cand.resolve())
            res = _inspect_shared_file(scope, cand, canonical_rule)
            if res is not None:
                found_rule = True
                findings.append(res)

        if (proj / ".lancedb_data").exists():
            if not found_rule:
                findings.append(
                    TargetFinding(
                        scope=scope,
                        kind="rule",
                        mode="missing",
                        status="MISSING",
                        path=str(proj / ".agent/rules/microindex.md"),
                        reason="Indexed project (.lancedb_data present) has no MicroIndex rules",
                    )
                )
            if not found_skill:
                note = " (global skill installed)" if has_global_skill else ""
                findings.append(
                    TargetFinding(
                        scope=scope,
                        kind="skill",
                        mode="missing",
                        status="MISSING",
                        path=str(proj / ".agent/skills/microindex-code-discovery/SKILL.md"),
                        reason=f"Indexed project (.lancedb_data present) has no local MicroIndex skill{note}",
                    )
                )

    return findings


def apply_updates(findings: list[TargetFinding], dry_run: bool = False) -> int:
    """Apply safe updates to OUTDATED standalone and marker-managed targets."""
    updated = 0
    for f in findings:
        if f.status != "OUTDATED" or f.mode not in {"standalone", "marker"} or f._new_content is None:
            continue
        if not dry_run:
            Path(f.path).write_text(f._new_content, encoding="utf-8")
            f.status = "UPDATED"
            f.reason = f"updated to canonical ({f.mode})"
        updated += 1
    return updated


_STATUS_COLORS: dict[str, str] = {
    "UP_TO_DATE": "1;32",
    "UPDATED": "1;32",
    "OUTDATED": "1;33",
    "WOULD UPDATE": "1;33",
    "CUSTOM": "1;35",
    "MISSING": "1;31",
}


def _use_color(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    return bool(os.environ.get("FORCE_COLOR")) or (
        sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    )


def _c(text: str, code: str, enabled: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


def _format_diff_line(line: str, enabled: bool) -> str:
    if line.startswith(("--- ", "+++ ")):
        return _c(line, "1", enabled)
    if line.startswith("@@"):
        return _c(line, "36", enabled)
    if line.startswith("+"):
        return _c(line, "32", enabled)
    if line.startswith("-"):
        return _c(line, "31", enabled)
    return _c(line, "2", enabled)


def print_report(
    findings: list[TargetFinding],
    show_diff: bool = False,
    dry_run: bool = False,
    use_color: bool = False,
) -> None:
    """Print grouped human-readable diagnostics to stdout."""
    if not findings:
        print(_c("No MicroIndex rules, skills, or indexed projects found in specified paths.", "2", use_color))
        return

    by_scope: dict[str, list[TargetFinding]] = {}
    for f in findings:
        by_scope.setdefault(f.scope, []).append(f)

    for scope, items in by_scope.items():
        print(f"\n{_c(f'[{scope}]', '1;36', use_color)}")
        for f in items:
            tag = "WOULD UPDATE" if (dry_run and f.status == "OUTDATED") else f.status
            tag_padded = f"{tag:<12}"
            tag_colored = _c(tag_padded, _STATUS_COLORS.get(tag, "0"), use_color)
            meta = _c(f"({f.mode:<10})", "2", use_color)
            print(f"  {tag_colored} {f.kind:<5} {meta} {f.path}")
            print(f"               {_c(f.reason, '2', use_color)}")
            if show_diff and f.diff_text:
                for line in f.diff_text.splitlines():
                    print(f"                 {_format_diff_line(line, use_color)}")

    counts = {s: sum(1 for f in findings if f.status == s) for s in ("UP_TO_DATE", "UPDATED", "OUTDATED", "CUSTOM", "MISSING")}
    parts = [
        _c(f"{counts['UP_TO_DATE']} up-to-date", "1;32", use_color and counts["UP_TO_DATE"] > 0),
        _c(f"{counts['UPDATED']} updated", "1;32", use_color and counts["UPDATED"] > 0),
        _c(f"{counts['OUTDATED']} outdated", "1;33", use_color and counts["OUTDATED"] > 0),
        _c(f"{counts['CUSTOM']} custom", "1;35", use_color and counts["CUSTOM"] > 0),
        _c(f"{counts['MISSING']} missing", "1;31", use_color and counts["MISSING"] > 0),
    ]
    print(f"\n{_c('Summary:', '1', use_color)} {', '.join(parts)}")


def main(argv: list[str] | None = None) -> int:
    default_templates = Path(__file__).resolve().parent.parent / "templates"
    parser = argparse.ArgumentParser(
        prog="sync_rules",
        description="Check and safely update MicroIndex rules and skills across projects.",
    )
    parser.add_argument("dirs", nargs="*", type=Path, default=[Path(".")], help="Project or parent directories to scan")
    parser.add_argument("--global", dest="include_global", action="store_true", help="Include user-home global configs")
    parser.add_argument("--home-dir", type=Path, default=None, help="Override home directory (for testing)")
    parser.add_argument("--templates-dir", type=Path, default=default_templates, help="Canonical templates directory")
    parser.add_argument("--diff", action="store_true", help="Show unified diff for outdated files / custom matches")
    parser.add_argument("--apply", action="store_true", help="Safely update outdated standalone & marker-managed files")
    parser.add_argument("--dry-run", action="store_true", help="Preview --apply changes without writing files")
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="Colorize terminal output")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON diagnostics report to PATH")
    args = parser.parse_args(argv)

    findings = scan_targets(
        project_dirs=args.dirs,
        templates_dir=args.templates_dir,
        include_global=args.include_global,
        home_dir=args.home_dir,
    )

    if args.apply:
        apply_updates(findings, dry_run=args.dry_run)

    print_report(
        findings,
        show_diff=args.diff,
        dry_run=args.dry_run,
        use_color=_use_color(args.color),
    )

    if args.json_out:
        payload = {"findings": [f.to_dict() for f in findings]}
        args.json_out.expanduser().resolve().write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    has_unresolved = any(f.status in {"OUTDATED", "MISSING"} for f in findings)
    return 2 if has_unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
