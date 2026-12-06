"""Unit tests for tools.sync_rules rule/skill drift diagnostics and safe updates."""

from __future__ import annotations

import json
from pathlib import Path

from tools.sync_rules import MARKER_END, MARKER_START, main, scan_targets


def _make_templates(tmp_path: Path) -> Path:
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    (tpl_dir / "AGENT_RULES.md").write_text(
        "# MicroIndex Agentic Governance Rules\n\n1. Use search_code.\n2. Use get_code_chunk.\n",
        encoding="utf-8",
    )
    (tpl_dir / "SKILL.md").write_text(
        "---\nname: microindex-code-discovery\ndescription: AST runbook\n---\n\n# Runbook\n\nStep 1\n",
        encoding="utf-8",
    )
    return tpl_dir


def test_standalone_rule_with_frontmatter_detected_diffed_and_updated(tmp_path: Path, capsys):
    tpl_dir = _make_templates(tmp_path)
    proj = tmp_path / "proj-a"
    (proj / ".git").mkdir(parents=True)
    rule_path = proj / ".agent/rules/microindex.md"
    rule_path.parent.mkdir(parents=True)
    rule_path.write_text("---\ntrigger: always_on\n---\n\n# Old Rules\n", encoding="utf-8")

    skill_path = proj / ".agent/skills/microindex-code-discovery/SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill_path.write_text((tpl_dir / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8")

    # Check mode returns 2 because rule is OUTDATED and prints unified diff
    rc_check = main(["--templates-dir", str(tpl_dir), "--diff", str(proj)])
    out_check = capsys.readouterr().out
    assert rc_check == 2
    assert "OUTDATED" in out_check
    assert "-# Old Rules" in out_check
    assert "+# MicroIndex Agentic Governance Rules" in out_check

    # Apply updates body while preserving YAML frontmatter verbatim
    rc_apply = main(["--templates-dir", str(tpl_dir), "--apply", str(proj)])
    out_apply = capsys.readouterr().out
    assert rc_apply == 0
    assert "UPDATED" in out_apply
    updated_text = rule_path.read_text(encoding="utf-8")
    assert updated_text.startswith("---\ntrigger: always_on\n---\n\n# MicroIndex Agentic Governance Rules")

    # Subsequent scan is UP_TO_DATE and returns 0
    rc_recheck = main(["--templates-dir", str(tpl_dir), str(proj)])
    assert rc_recheck == 0


def test_marker_managed_shared_file_preserves_surrounding_rules(tmp_path: Path):
    tpl_dir = _make_templates(tmp_path)
    proj = tmp_path / "proj-marker"
    (proj / ".git").mkdir(parents=True)
    gemini = proj / "GEMINI.md"
    gemini.write_text(
        "# Project Header\n\nKeep me intact.\n\n"
        f"{MARKER_START}\nOld managed block\n{MARKER_END}\n\n"
        "## Footer\nAlso keep me.\n",
        encoding="utf-8",
    )

    rc = main(["--templates-dir", str(tpl_dir), "--apply", str(proj)])
    assert rc == 0
    new_text = gemini.read_text(encoding="utf-8")
    assert new_text.startswith("# Project Header\n\nKeep me intact.\n\n")
    assert new_text.endswith("\n\n## Footer\nAlso keep me.\n")
    assert "1. Use search_code." in new_text
    assert "Old managed block" not in new_text


def test_custom_unmanaged_file_never_overwritten(tmp_path: Path):
    tpl_dir = _make_templates(tmp_path)
    proj = tmp_path / "proj-custom"
    (proj / ".git").mkdir(parents=True)
    claude = proj / "CLAUDE.md"
    original = "# Custom Team Rules\nAlways call search_code before read_file.\n"
    claude.write_text(original, encoding="utf-8")

    findings = scan_targets([proj], templates_dir=tpl_dir)
    assert len(findings) == 1
    assert findings[0].status == "CUSTOM"
    assert findings[0].mode == "custom"

    rc = main(["--templates-dir", str(tpl_dir), "--apply", str(proj)])
    assert rc == 0
    assert claude.read_text(encoding="utf-8") == original


def test_indexed_project_missing_rules_and_skills_returns_exit_2(tmp_path: Path):
    tpl_dir = _make_templates(tmp_path)
    proj = tmp_path / "proj-indexed"
    (proj / ".lancedb_data").mkdir(parents=True)

    rc = main(["--templates-dir", str(tpl_dir), str(proj)])
    assert rc == 2
    findings = scan_targets([proj], templates_dir=tpl_dir)
    assert {(f.kind, f.status) for f in findings} == {("rule", "MISSING"), ("skill", "MISSING")}


def test_container_dir_dry_run_and_global_home_override(tmp_path: Path):
    tpl_dir = _make_templates(tmp_path)
    workspace_root = tmp_path / "workspaces"
    p1 = workspace_root / "repo-one"
    (p1 / ".git").mkdir(parents=True)
    r1 = p1 / ".agent/rules/microindex.md"
    r1.parent.mkdir(parents=True)
    r1.write_text("Old rule", encoding="utf-8")

    p2 = workspace_root / "repo-two"
    (p2 / ".lancedb_data").mkdir(parents=True)

    home = tmp_path / "fake_home"
    g_gemini = home / ".gemini/GEMINI.md"
    g_gemini.parent.mkdir(parents=True)
    g_gemini.write_text(f"Intro\n{MARKER_START}\nStale global\n{MARKER_END}\n", encoding="utf-8")

    json_out = tmp_path / "report.json"
    rc_dry = main(
        [
            "--templates-dir",
            str(tpl_dir),
            "--global",
            "--home-dir",
            str(home),
            "--apply",
            "--dry-run",
            "--json-out",
            str(json_out),
            str(workspace_root),
        ]
    )
    # Still unresolved because --dry-run did not write files and repo-two is MISSING
    assert rc_dry == 2
    assert r1.read_text(encoding="utf-8") == "Old rule"
    assert "Stale global" in g_gemini.read_text(encoding="utf-8")

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    scopes = {item["scope"] for item in payload["findings"]}
    assert scopes == {"GLOBAL", "repo-one", "repo-two"}


def test_color_always_and_never_flags(tmp_path: Path, capsys):
    tpl_dir = _make_templates(tmp_path)
    proj = tmp_path / "proj-color"
    (proj / ".git").mkdir(parents=True)
    rule_path = proj / ".agent/rules/microindex.md"
    rule_path.parent.mkdir(parents=True)
    rule_path.write_text("# Old Rule\n", encoding="utf-8")

    rc_color = main(["--templates-dir", str(tpl_dir), "--diff", "--color", "always", str(proj)])
    out_color = capsys.readouterr().out
    assert rc_color == 2
    assert "\033[1;36m[proj-color]\033[0m" in out_color
    assert "\033[1;33mOUTDATED" in out_color
    assert "\033[31m-# Old Rule\033[0m" in out_color
    assert "\033[32m+# MicroIndex Agentic Governance Rules\033[0m" in out_color

    rc_plain = main(["--templates-dir", str(tpl_dir), "--diff", "--color", "never", str(proj)])
    out_plain = capsys.readouterr().out
    assert rc_plain == 2
    assert "\033[" not in out_plain
