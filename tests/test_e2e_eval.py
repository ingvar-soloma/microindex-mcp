"""Offline unit tests for benchmarks/run_e2e_eval.py and benchmarks/e2e_tasks.json."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.run_e2e_eval import (
    E2ETask,
    TrialResult,
    WorktreeToolkit,
    aggregate_e2e_report,
    isolated_worktree,
    load_e2e_tasks,
    render_e2e_markdown_report,
    run_e2e_eval,
    save_e2e_report_files,
)
from src.embeddings import EmbeddingProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_FILE = REPO_ROOT / "benchmarks" / "e2e_tasks.json"


class _StubEmbedder(EmbeddingProvider):
    """Deterministic lightweight embedder for offline E2E harness tests."""

    provider_name = "stub"
    model_name = "stub-8d"
    dimension = 8

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 8
            for idx, ch in enumerate(text.encode("utf-8")):
                vec[idx % 8] += (ch % 31) / 31.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "app.py").write_text(
        "class OrderService:\n"
        "    def compute_total(self, price: int, qty: int) -> int:\n"
        "        return price * qty\n",
        encoding="utf-8",
    )
    (repo_dir / "config.json").write_text('{"service": "orders", "retries": 2}\n', encoding="utf-8")
    (repo_dir / "README.md").write_text("# Sample Repo\n\n## Usage\nRun tests.\n", encoding="utf-8")

    subprocess.run(["git", "-C", str(repo_dir), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "eval@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Eval Bot"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True)


def test_e2e_tasks_json_schema_and_coverage() -> None:
    tasks = load_e2e_tasks(TASKS_FILE)
    assert 6 <= len(tasks) <= 8

    code_tasks = [t for t in tasks if t.group == "multi_file_code"]
    blindspot_tasks = [t for t in tasks if t.group == "ast_blindspot"]
    assert len(code_tasks) >= 3
    assert len(blindspot_tasks) >= 2

    categories = {t.category for t in blindspot_tasks}
    assert {"ast_blindspot_config", "ast_blindspot_docs", "ast_blindspot_schema"} <= categories

    for task in tasks:
        assert task.prompt.strip()
        assert task.validator_python.strip()
        assert task.target_files
        for rel in task.target_files:
            assert (REPO_ROOT / rel).exists(), f"Missing target file for {task.id}: {rel}"


def test_isolated_worktree_lifecycle_and_cleanup_on_error(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _init_temp_git_repo(repo_dir)
    wt_base = tmp_path / "worktrees"

    with isolated_worktree(repo_dir, wt_base, "clean_case") as wt:
        assert wt.is_dir()
        assert (wt / "app.py").is_file()
    assert not (wt_base / "clean_case").exists()

    with pytest.raises(RuntimeError, match="boom"):
        with isolated_worktree(repo_dir, wt_base, "err_case") as wt:
            assert wt.is_dir()
            raise RuntimeError("boom")
    assert not (wt_base / "err_case").exists()

    wt_list = subprocess.run(
        ["git", "-C", str(repo_dir), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert wt_list.count("worktree ") == 1


def test_worktree_toolkit_path_traversal_and_edits(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _init_temp_git_repo(repo_dir)
    toolkit = WorktreeToolkit(repo_dir, "rg")

    assert "L1: class OrderService:" in toolkit.execute("read_lines", {"file_path": "app.py", "start_line": 1, "end_line": 5})
    assert "app.py:2:" in toolkit.execute("rg_search", {"pattern": "compute_total", "path": "."})

    edit_res = toolkit.execute(
        "edit_file",
        {
            "file_path": "app.py",
            "target": "return price * qty",
            "replacement": "return max(0, price * qty)",
        },
    )
    assert "Edited app.py successfully" in edit_res
    assert "max(0, price * qty)" in (repo_dir / "app.py").read_text(encoding="utf-8")

    write_res = toolkit.execute("write_file", {"file_path": "notes.txt", "content": "ok\n"})
    assert "Wrote notes.txt" in write_res
    assert (repo_dir / "notes.txt").read_text(encoding="utf-8") == "ok\n"

    err_msg = toolkit.execute("read_lines", {"file_path": "../../etc/passwd"})
    assert "escapes worktree sandbox" in err_msg


def test_run_e2e_eval_mock_end_to_end_and_reports(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _init_temp_git_repo(repo_dir)

    tasks_json = tmp_path / "tasks.json"
    tasks_json.write_text(
        json.dumps(
            [
                {
                    "id": "t1_sample",
                    "category": "multi_file_code",
                    "group": "multi_file_code",
                    "title": "Check OrderService compute_total",
                    "prompt": "Verify OrderService.compute_total and config.json.",
                    "target_files": ["app.py", "config.json"],
                    "max_turns": 6,
                    "expected_min_files_changed": 1,
                    "validator_python": "print('checked')",
                    "validator_pytest": [],
                }
            ]
        ),
        encoding="utf-8",
    )

    report = run_e2e_eval(
        project_dir=repo_dir,
        tasks_path=tasks_json,
        modes=["rg", "microindex"],
        repeats=2,
        agent_provider="mock",
        embedder=_StubEmbedder(),
    )

    assert set(report["summary_by_mode"].keys()) == {"rg", "microindex"}
    assert report["summary_by_mode"]["rg"]["trials"] == 2
    assert report["summary_by_mode"]["microindex"]["trials"] == 2
    assert report["summary_by_mode"]["microindex"]["total_session_tokens"] > 0

    wt_list = subprocess.run(
        ["git", "-C", str(repo_dir), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert wt_list.count("worktree ") == 1

    md_path, json_path = save_e2e_report_files(report, tmp_path / "reports")
    assert md_path.is_file() and json_path.is_file()

    md_text = md_path.read_text(encoding="utf-8")
    for required_col in ("pass@1", "Total Session Tokens", "Peak Context", "Turns Count", "Wall-Clock Time", "Est. USD"):
        assert required_col in md_text


def test_aggregate_e2e_report_metrics_and_deltas() -> None:
    tasks = [
        E2ETask(
            id="t_code",
            category="multi_file_code",
            group="multi_file_code",
            title="Code task",
            prompt="...",
            target_files=["a.py"],
            max_turns=10,
            expected_min_files_changed=1,
            validator_python="",
        ),
        E2ETask(
            id="t_doc",
            category="ast_blindspot_docs",
            group="ast_blindspot",
            title="Doc task",
            prompt="...",
            target_files=["README.md"],
            max_turns=10,
            expected_min_files_changed=1,
            validator_python="",
        ),
    ]
    trials = [
        TrialResult("t_code", "multi_file_code", "multi_file_code", "rg", 1, False, 1, "err", ["a.py"], 8, 9000, 1000, 10000, 3000, 12.0, 0.0, 0.04),
        TrialResult("t_code", "multi_file_code", "multi_file_code", "microindex", 1, True, 0, "ok", ["a.py"], 5, 4200, 800, 5000, 1500, 7.5, 0.5, 0.015),
        TrialResult("t_doc", "ast_blindspot_docs", "ast_blindspot", "rg", 1, True, 0, "ok", ["README.md"], 4, 3500, 500, 4000, 2000, 5.0, 0.0, 0.02),
        TrialResult("t_doc", "ast_blindspot_docs", "ast_blindspot", "microindex", 1, True, 0, "ok", ["README.md"], 3, 1600, 400, 2000, 1000, 4.0, 0.5, 0.005),
    ]

    report = aggregate_e2e_report(
        trials,
        tasks,
        {
            "generated_at_utc": "2026-12-06 00:00:00 UTC",
            "project_dir": "/tmp/demo",
            "project_name": "demo",
            "git_ref": "HEAD",
            "target_git_ref": "abc1234",
            "microindex_version": "v2.0.0",
            "tasks_path": "benchmarks/e2e_tasks.json",
            "num_tasks": 2,
            "repeats": 1,
            "modes": ["rg", "microindex"],
            "agent_provider": "gemini",
            "agent_model": "gemini-3.8-flash",
            "embed_provider": "local",
            "embed_model": "all-MiniLM-L6-v2",
            "repo_map_enabled": True,
        },
    )

    assert report["summary_by_mode"]["rg"]["pass_at_1"] == 0.5
    assert report["summary_by_mode"]["microindex"]["pass_at_1"] == 1.0
    assert report["comparison"]["pass_at_1_delta_pp"] == 50.0
    assert report["comparison"]["token_savings_pct"] == 50.0
    assert report["comparison"]["peak_context_savings_pct"] == 50.0
    assert report["comparison"]["turns_delta"] == -2.0
    assert report["comparison"]["usd_savings_pct"] == 66.67
    assert report["by_group"]["ast_blindspot"]["microindex"]["pass_at_1"] == 1.0
    md = render_e2e_markdown_report(report)
    assert "multi_file_code" in md and "ast_blindspot" in md
