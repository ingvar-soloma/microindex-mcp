"""Unit tests for tools.ag_analytics using synthetic Antigravity transcript fixtures."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date
from pathlib import Path

import tools.ag_analytics.cli as ag_cli
import tools.ag_analytics.parser as ag_parser
from tools.ag_analytics.batch import (
    compare_before_date,
    compare_with_baseline,
    export_batch_csv,
    export_batch_json,
    generate_handoff,
)
from tools.ag_analytics.cli import main as cli_main
from tools.ag_analytics.html_report import render_batch_html_report, render_session_html_report
from tools.ag_analytics.metrics import (
    aggregate_batch,
    audit_session,
    check_active_threshold,
    compute_rule_regression_metrics,
)
from tools.ag_analytics.parser import load_chat_titles, parse_conversation, resolve_chat_title
from tools.ag_analytics.pricing import get_model_pricing, is_known_model, normalize_model_name


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_pricing_normalization_and_scheduled_updates():
    assert normalize_model_name("models/gemini-4-hydrogen-medium") == "gemini-4-hydrogen"
    assert normalize_model_name("gemini-4-neon-xhigh") == "gemini-4-neon"
    assert normalize_model_name("gemini-4-hydrogen-tiered-high") == "gemini-4-hydrogen"
    assert is_known_model("gemini-4-carbon-high") is True
    assert is_known_model("claude-opus-5-5-medium") is True
    assert is_known_model("some-unknown-model") is False

    assert get_model_pricing("gemini-4-carbon-medium", on_date=date(2026, 11, 25)) == (2.00, 10.00)
    assert get_model_pricing("gemini-4-carbon-medium", on_date=date(2026, 12, 1)) == (4.00, 20.00)
    assert get_model_pricing("gemini-3.1-pro-preview", prompt_tokens=250_000) == (4.00, 18.00)


def test_parser_handles_pascal_case_double_escaped_args_and_generic_responses(tmp_path: Path):
    transcript = tmp_path / "transcript.jsonl"
    _write_jsonl(
        transcript,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-05T10:00:00Z",
                "content": "<USER_REQUEST>\nFix auth bug\n</USER_REQUEST>\nActive Workspaces:\n- /home/user/projects/demo-repo",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:00:02Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 20000,
                "cache_read_tokens": 0,
                "output_tokens": 300,
                "tool_calls": [
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": '"MicroIndex-demo"',
                            "ToolName": '"search_code"',
                            "Arguments": '{"query": "auth login", "top_k": 5}',
                        },
                    },
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": '"StitchMCP"',
                            "ToolName": '"get_screen"',
                            "Arguments": '{"id": "1"}',
                        },
                    },
                ],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "created_at": "2026-12-05T10:00:03Z",
                "content": "A" * 400,
            },
            {
                "step_index": 3,
                "source": "MODEL",
                "type": "GENERIC",
                "created_at": "2026-12-05T10:00:03Z",
                "content": "B" * 800,
            },
            {
                "step_index": 4,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:00:10Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 2500,
                "cache_read_tokens": 20000,
                "output_tokens": 200,
                "tool_calls": [
                    {
                        "name": "read_file",
                        "args": {"Path": '"/home/user/projects/demo-repo/app.py"', "StartLine": 10, "EndLine": 40},
                    },
                    {
                        "name": "read_file",
                        "args": {"Path": '"/home/user/projects/demo-repo/README.md"'},
                    },
                ],
            },
            {
                "step_index": 5,
                "source": "MODEL",
                "type": "GENERIC",
                "created_at": "2026-12-05T10:00:11Z",
                "content": "C" * 120,
            },
            {
                "step_index": 6,
                "source": "MODEL",
                "type": "GENERIC",
                "created_at": "2026-12-05T10:00:11Z",
                "content": "D" * 1600,
            },
        ],
    )

    stats = parse_conversation(str(transcript))
    assert stats.project_name == "demo-repo"
    assert stats.prompt_preview == "Fix auth bug"
    assert stats.has_telemetry is True
    assert stats.mi_discovery_calls == 1
    assert stats.blind_discovery_calls == 0  # sliced .py and full .md are not blind code reads
    assert stats.microindex_adoption_pct == 100.0
    assert stats.invocations[0].resolved_name == "mcp:MicroIndex-demo/search_code"
    assert stats.invocations[0].response_chars == 400
    assert stats.invocations[1].resolved_name == "mcp:StitchMCP/get_screen"
    assert stats.invocations[1].is_microindex_discovery is False
    assert stats.invocations[2].read_kind == "sliced"
    assert stats.invocations[3].read_kind == "full"
    assert stats.invocations[3].file_ext == ".md"


def test_cache_reset_on_idle_and_model_switch_without_tools(tmp_path: Path):
    transcript = tmp_path / "reset_chat.jsonl"
    _write_jsonl(
        transcript,
        [
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:00:00Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 5000,
                "cache_read_tokens": 85000,
                "output_tokens": 400,
                "tool_calls": [],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:06:00Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 92000,
                "cache_read_tokens": 0,
                "output_tokens": 500,
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": '"/repo/a.py"'}},
                    {"name": "edit_file", "args": {"Path": '"/repo/a.py"'}},
                    {"name": "edit_file", "args": {"Path": '"/repo/a.py"'}},
                    {"name": "edit_file", "args": {"Path": '"/repo/a.py"'}},
                ],
            },
        ],
    )

    stats = parse_conversation(str(transcript))
    audit = audit_session(stats)
    assert "MODEL SWITCH" in stats.steps[0].next_step_cache_flag
    assert "IDLE CACHE RESET" in stats.steps[0].next_step_cache_flag
    assert audit.model_switches == 1
    assert audit.model_switch_usd > 0
    assert audit.high_ctx_80k_usd > 0
    assert audit.multi_edit_steps == 1


def test_batch_aggregation_exports_and_html(tmp_path: Path):
    t1 = tmp_path / "c1.jsonl"
    _write_jsonl(
        t1,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-05T10:00:00Z",
                "content": "Active Workspaces:\n- /home/user/projects/alpha",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:00:02Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 30000,
                "cache_read_tokens": 100000,
                "output_tokens": 1000,
                "tool_calls": [
                    {
                        "name": "call_mcp_tool",
                        "args": {"ServerName": '"MicroIndex"', "ToolName": '"search_code"', "Arguments": '{"query":"x"}'},
                    }
                ],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:00:05Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 2000,
                "cache_read_tokens": 130000,
                "output_tokens": 500,
                "tool_calls": [{"name": "read_file", "args": {"Path": '"/repo/foo.php"'}}],
            },
        ],
    )
    t_legacy = tmp_path / "legacy.jsonl"
    _write_jsonl(
        t_legacy,
        [
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-05-20T02:29:45Z",
                "tool_calls": [],
            }
        ],
    )

    s1 = parse_conversation(str(t1))
    s_leg = parse_conversation(str(t_legacy))
    report = aggregate_batch([s1, s_leg])

    assert len(report.sessions) == 1
    assert len(report.skipped_no_telemetry) == 1
    assert report.sessions[0].mi_fallback_count == 1
    assert report.sessions[0].mi_fallback_rate_pct == 100.0
    assert report.by_project[0].project == "alpha"

    json_p = tmp_path / "audit.json"
    csv_p = tmp_path / "audit.csv"
    html_batch_p = tmp_path / "audit.html"
    html_sess_p = tmp_path / "sess.html"

    export_batch_json(report, json_p)
    export_batch_csv(report, csv_p)
    render_batch_html_report(report, html_batch_p)
    render_session_html_report([s1], html_sess_p)

    assert json.loads(json_p.read_text(encoding="utf-8"))["summary"]["analyzed_sessions"] == 1
    assert "conv_id,project,verdict" in csv_p.read_text(encoding="utf-8")
    assert "Antigravity Fleet Audit" in html_batch_p.read_text(encoding="utf-8")
    assert "Antigravity Conversation Statistics" in html_sess_p.read_text(encoding="utf-8")


def test_project_detection_ignores_antigravity_internal_paths_and_filenames(tmp_path: Path):
    # 1. File inside non-container dir should resolve to the directory name, not filename
    t_apk = tmp_path / "apk.jsonl"
    _write_jsonl(
        t_apk,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-05T10:00:00Z",
                "content": (
                    "<USER_REQUEST>\nFind ad SDKs\n</USER_REQUEST>\n"
                    "<ADDITIONAL_METADATA>\n"
                    "Active Document: /home/ingvar/unpacked_app/AndroidManifest.xml (XML)\n"
                    "</ADDITIONAL_METADATA>"
                ),
            },
        ],
    )
    assert parse_conversation(str(t_apk)).project_name == "unpacked_app"

    # 2. Internal ~/.gemini/antigravity path ignored in favor of open repo document
    t_cfg = tmp_path / "cfg.jsonl"
    _write_jsonl(
        t_cfg,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-05T10:00:00Z",
                "content": (
                    "<USER_REQUEST>\nCheck MCP setup\n</USER_REQUEST>\n"
                    "<ADDITIONAL_METADATA>\n"
                    "Active Document: /home/ingvar/.gemini/antigravity/mcp_config.json\n"
                    "Other open documents:\n"
                    "- /home/ingvar/Документи/microindex-mcp/README.md\n"
                    "</ADDITIONAL_METADATA>"
                ),
            },
        ],
    )
    assert parse_conversation(str(t_cfg)).project_name == "microindex-mcp"

    # 3. Trailing bracket in prompt path stripped cleanly
    t_br = tmp_path / "br.jsonl"
    _write_jsonl(
        t_br,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-05T10:00:00Z",
                "content": (
                    "<USER_REQUEST>\nInspect [/home/ingvar/Projects/recruter-agent]\n</USER_REQUEST>"
                ),
            },
        ],
    )
    assert parse_conversation(str(t_br)).project_name == "recruter-agent"

    # 4. Fallback to tool call paths when USER_INPUT only has internal image upload path
    t_tool = tmp_path / "tool.jsonl"
    _write_jsonl(
        t_tool,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-05T10:00:00Z",
                "content": (
                    "<USER_REQUEST>\nFix meta tags\n</USER_REQUEST>\n"
                    "<ADDITIONAL_METADATA>\n"
                    "- /home/ingvar/.gemini/antigravity/brain/abc/.user_uploaded/media.png\n"
                    "</ADDITIONAL_METADATA>"
                ),
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-05T10:00:02Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 10000,
                "cache_read_tokens": 0,
                "output_tokens": 100,
                "tool_calls": [
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": '"MicroIndex"',
                            "ToolName": '"search_code"',
                            "Arguments": '{"project_dir": "/home/ingvar/Projects/ingvarsoloma-platform", "query": "og:title"}',
                        },
                    }
                ],
            },
        ],
    )
    assert parse_conversation(str(t_tool)).project_name == "ingvarsoloma-platform"


def _make_simple_transcript(
    path: Path,
    *,
    peak_ctx: int,
    reqs: int = 2,
    ts_prefix: str = "2026-12-06T10:00",
    with_chunk: bool = True,
    with_full_indexed: bool = False,
) -> Path:
    rows: list[dict] = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "created_at": f"{ts_prefix}:00Z",
            "content": "<USER_REQUEST>\nInitial goal\n</USER_REQUEST>\nActive Workspaces:\n- /home/user/projects/demo-repo",
        }
    ]
    for i in range(1, reqs + 1):
        tool_calls = []
        if i == 1:
            if with_chunk:
                tool_calls.append(
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": '"MicroIndex"',
                            "ToolName": '"get_code_chunk"',
                            "Arguments": '{"file_path": "app.py"}',
                        },
                    }
                )
            if with_full_indexed:
                tool_calls.append(
                    {
                        "name": "read_file",
                        "args": {"Path": '"/home/user/projects/demo-repo/other.py"'},
                    }
                )
        rows.append(
            {
                "step_index": i,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": f"{ts_prefix}:{i:02d}Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 1000 if i > 1 else peak_ctx,
                "cache_read_tokens": (peak_ctx - 1000) if i > 1 else 0,
                "output_tokens": 200,
                "tool_calls": tool_calls,
            }
        )
    return _write_jsonl(path, rows)


def test_check_active_threshold_exit_codes_and_cost_banner(tmp_path: Path, capsys):
    ok_path = _make_simple_transcript(tmp_path / "ok.jsonl", peak_ctx=40_000, reqs=5)
    warn_path = _make_simple_transcript(tmp_path / "warn.jsonl", peak_ctx=70_000, reqs=10)
    crit_ctx_path = _make_simple_transcript(tmp_path / "crit_ctx.jsonl", peak_ctx=85_000, reqs=10)
    crit_reqs_path = _make_simple_transcript(tmp_path / "crit_reqs.jsonl", peak_ctx=30_000, reqs=46)

    assert check_active_threshold(parse_conversation(str(ok_path))).exit_code == 0
    assert check_active_threshold(parse_conversation(str(warn_path))).exit_code == 2
    assert check_active_threshold(parse_conversation(str(crit_ctx_path))).exit_code == 3
    assert check_active_threshold(parse_conversation(str(crit_reqs_path))).exit_code == 3

    rc = cli_main(["--check-active", str(crit_ctx_path)])
    assert rc == 3
    out = capsys.readouterr().out
    assert "[CLOSE CHAT NOW]" in out
    assert "  Chat: Initial goal" in out
    assert "Next 10 reqs est." in out
    assert "make ag-handoff" in out


def test_generate_handoff_deterministic_compact(tmp_path: Path, capsys):
    t_path = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-06T10:00:00Z",
                "content": "<USER_REQUEST>\nFirst task\n</USER_REQUEST>\nActive Workspaces:\n- /home/user/projects/microindex-mcp",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-06T10:00:05Z",
                "model": "gemini-4-hydrogen-medium",
                "input_tokens": 12000,
                "cache_read_tokens": 0,
                "output_tokens": 200,
                "tool_calls": [
                    {
                        "name": "update_steps",
                        "args": {
                            "steps": json.dumps(
                                [
                                    {"status": "done", "title": "Inspect modules"},
                                    {"status": "in_progress", "title": "Implement ag-handoff"},
                                    {"status": "pending", "title": "Update Makefile"},
                                ]
                            )
                        },
                    },
                    {
                        "name": "edit_file",
                        "args": {"Path": '"/home/user/projects/microindex-mcp/tools/ag_analytics/cli.py"'},
                    },
                    {
                        "name": "run_command",
                        "args": {"CommandLine": '".venv/bin/pytest -q tests/"'},
                    },
                ],
            },
            {"step_index": 2, "source": "MODEL", "type": "GENERIC", "content": "ok"},
            {"step_index": 3, "source": "MODEL", "type": "GENERIC", "content": "ok"},
            {
                "step_index": 4,
                "source": "MODEL",
                "type": "GENERIC",
                "content": "Command exited with code 0.\n\n12 passed in 0.5s",
            },
            {
                "step_index": 5,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-06T10:01:00Z",
                "content": "<USER_REQUEST>\nFinish handoff and regression check\n</USER_REQUEST>",
            },
        ],
    )

    block = generate_handoff(str(t_path))
    lines = block.splitlines()
    assert len(lines) <= 30
    assert len(block) < 2000
    assert "microindex-mcp" in block
    assert "Finish handoff and regression check" in block
    assert "tools/ag_analytics/cli.py" in block
    assert "[exit 0] .venv/bin/pytest -q tests/" in block
    assert "[in_progress] Implement ag-handoff" in block
    assert "[pending] Update Makefile" in block
    assert "Inspect modules" not in block
    assert "DO NOT switch model" in block

    rc = cli_main(["--handoff", str(t_path)])
    assert rc == 0
    assert "=== HANDOFF" in capsys.readouterr().out


def test_rule_regression_baseline_and_compare_before(tmp_path: Path, capsys):
    old_t = _make_simple_transcript(
        tmp_path / "old.jsonl",
        peak_ctx=90_000,
        reqs=2,
        ts_prefix="2026-12-01T10:00",
        with_chunk=False,
        with_full_indexed=True,
    )
    new_t = _make_simple_transcript(
        tmp_path / "new.jsonl",
        peak_ctx=40_000,
        reqs=2,
        ts_prefix="2026-12-06T10:00",
        with_chunk=True,
        with_full_indexed=False,
    )

    old_stats = parse_conversation(str(old_t))
    new_stats = parse_conversation(str(new_t))

    baseline_json = tmp_path / "chats.audit.json"
    export_batch_json(aggregate_batch([old_stats]), baseline_json)

    new_report = aggregate_batch([new_stats])
    m_new = compute_rule_regression_metrics(new_report)
    assert m_new["mi_chunk_calls_pct"] == 100.0
    assert m_new["full_reads_indexed_per_session"] == 0.0
    assert m_new["high_ctx_80k_share_pct"] == 0.0

    compare_with_baseline(new_report, baseline_json)
    out_base = capsys.readouterr().out
    assert "AGENT_RULES REGRESSION CHECK" in out_base
    assert "IMPROVED" in out_base

    compare_before_date([old_stats, new_stats], date(2026, 12, 5))
    out_date = capsys.readouterr().out
    assert "< 2026-12-05" in out_date
    assert ">= 2026-12-05" in out_date
    assert "IMPROVED" in out_date


def test_load_chat_titles_from_sqlite_and_fallback(tmp_path: Path):
    db_path = tmp_path / "conversation_summaries.db"
    assert load_chat_titles(["c1"], db_path=db_path) == {}

    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "CREATE TABLE conversation_summaries "
            "(conversation_id TEXT PRIMARY KEY, title TEXT, preview TEXT)"
        )
        con.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?)",
            ("c1", "Explicit Chat Title", "Preview text"),
        )
        con.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?)",
            ("c2", "", "  Fallback\npreview   title  "),
        )
        con.commit()
    finally:
        con.close()

    titles = load_chat_titles(["c1", "c2", "missing"], db_path=db_path)
    assert titles == {
        "c1": "Explicit Chat Title",
        "c2": "Fallback preview title",
    }

    t_path = _make_simple_transcript(tmp_path / "t.jsonl", peak_ctx=20_000, reqs=2)
    stats = parse_conversation(str(t_path))
    assert resolve_chat_title(stats, titles) == "Initial goal"
    stats.prompt_preview = ""
    assert resolve_chat_title(stats, titles) == "(untitled)"


def test_check_active_multiple_recent_chats_and_cap_at_10(tmp_path: Path, monkeypatch, capsys):
    brain_dir = tmp_path / "brain"
    db_path = tmp_path / "conversation_summaries.db"

    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "CREATE TABLE conversation_summaries "
            "(conversation_id TEXT PRIMARY KEY, title TEXT, preview TEXT)"
        )
        for i in range(12):
            cid = f"conv-{i:02d}"
            t_path = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
            peak_ctx = 70_000 if i == 10 else 30_000
            _make_simple_transcript(t_path, peak_ctx=peak_ctx, reqs=3)
            mtime = 1_700_000_000 + i * 10
            os.utime(t_path, (mtime, mtime))
            if i != 11:
                con.execute(
                    "INSERT INTO conversation_summaries VALUES (?, ?, ?)",
                    (cid, f"Chat Title {i:02d}", ""),
                )
        con.commit()
    finally:
        con.close()

    monkeypatch.setattr(ag_cli, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(ag_parser, "BRAIN_DIR", brain_dir)

    rc_one = cli_main(["--check-active"])
    assert rc_one == 0
    out_one = capsys.readouterr().out
    assert "conv-11" in out_one
    assert "  Chat: Initial goal" in out_one
    assert out_one.count("  Chat: ") == 1

    rc_three = cli_main(["--check-active", "--limit", "3"])
    assert rc_three == 2
    out_three = capsys.readouterr().out
    assert out_three.count("  Chat: ") == 3
    assert "conv-11" in out_three
    assert "  Chat: Chat Title 10" in out_three
    assert "  Chat: Chat Title 09" in out_three
    assert "conv-08" not in out_three
    assert "\n\n" in out_three

    rc_cap = cli_main(["--check-active", "--limit", "15"])
    assert rc_cap == 2
    captured_cap = capsys.readouterr()
    assert captured_cap.out.count("  Chat: ") == 10
    assert "conv-02" in captured_cap.out
    assert "conv-01" not in captured_cap.out
    assert "limiting to 10" in captured_cap.err
