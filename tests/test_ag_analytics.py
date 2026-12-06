"""Unit tests for tools.ag_analytics using synthetic Antigravity transcript fixtures."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from tools.ag_analytics.batch import export_batch_csv, export_batch_json
from tools.ag_analytics.html_report import render_batch_html_report, render_session_html_report
from tools.ag_analytics.metrics import aggregate_batch, audit_session
from tools.ag_analytics.parser import parse_conversation
from tools.ag_analytics.pricing import get_model_pricing, is_known_model, normalize_model_name


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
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
