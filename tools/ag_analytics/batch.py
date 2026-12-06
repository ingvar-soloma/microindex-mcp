"""Terminal reporting and JSON/CSV export for single-session and batch audits."""

from __future__ import annotations

import csv
import json
import re
from datetime import date
from pathlib import Path

from .html_report import fmt_duration, fmt_int
from .metrics import (
    BatchAuditReport,
    aggregate_batch,
    colorize,
    compute_rule_regression_metrics,
    compute_rule_regression_metrics_from_json,
    status_color_code,
)
from .parser import (
    EDIT_TOOL_NAMES,
    INDEXED_CODE_EXTENSIONS,
    ConversationStats,
    _USER_REQ_RE,
    _WORKSPACE_LINE_RE,
    _extract_args_dict,
    _extract_project_from_path,
    _get_ci,
    _unwrap_json_value,
    _unwrap_str,
    resolve_transcript_path,
)
from .pricing import normalize_model_name


def print_session_terminal_report(all_stats: list[ConversationStats], show_steps: bool) -> None:
    """Print a formatted summary table and optional per-step breakdown."""
    print()
    header = (
        f"{'CONV ID':<14} {'PROJECT':<18} {'REQS':>5} {'UNCACHED':>11} {'CACHE':>11} "
        f"{'HIT%':>6} {'MI%':>6} {'OUTPUT':>9} {'EST_USD':>9} {'ACTIVE':>9}  VERDICT & MODELS"
    )
    print(header)
    print("-" * len(header))

    for s in all_stats:
        models_str = ", ".join(f"{m}({c})" for m, c in s.model_counts.most_common()) or "-"
        _, verdict_label, reasons = s.health_verdict()
        print(
            f"{s.conv_id[:12]:<14} {s.project_name[:17]:<18} {s.requests:>5} "
            f"{fmt_int(s.uncached_input_tokens):>11} {fmt_int(s.cache_read_tokens):>11} "
            f"{s.cache_hit_pct:>5.1f}% {s.microindex_adoption_pct:>5.1f}% {fmt_int(s.output_tokens):>9} "
            f"${s.est_cost_usd:>8.4f} {fmt_duration(s.active_duration_seconds()):>9}  "
            f"{colorize(f'[{verdict_label}]', status_color_code(verdict_label))} {models_str}"
        )
        if reasons and verdict_label != "HEALTHY":
            print(f"  -> {'; '.join(reasons)}")

    for s in all_stats:
        if s.tool_counts:
            top_tools = ", ".join(f"{name}: {cnt}" for name, cnt in s.tool_counts.most_common(12))
            print(f"\n[{s.conv_id[:8]}] Tools ({sum(s.tool_counts.values())} total): {top_tools}")

        bloat_steps = sorted(
            [st for st in s.steps if st.tool_names and st.next_step_net_context_added > 0],
            key=lambda st: st.next_step_net_context_added,
            reverse=True,
        )[:8]
        if bloat_steps:
            print(f"[{s.conv_id[:8]}] Top Context Bloat Steps (Net Context Added = Δ Total In):")
            for st in bloat_steps:
                flag_str = f" [{st.next_step_cache_flag}]" if st.next_step_cache_flag else ""
                print(
                    f"  step {st.step_index:>3} | net +{fmt_int(st.next_step_net_context_added):>7} tok | "
                    f"uncached +{fmt_int(st.next_step_uncached_added):>7}{flag_str} | "
                    f"{', '.join(st.tool_names)}"
                )

        heaviest = [h for h in sorted(s.invocations, key=lambda i: i.response_chars, reverse=True) if h.response_chars > 0][:8]
        if heaviest:
            print(f"[{s.conv_id[:8]}] Top Tool Response Offenders:")
            for h in heaviest:
                trunc = " (trunc)" if h.response_truncated else ""
                print(
                    f"  step {h.step_index:>3} | ~{fmt_int(h.est_response_tokens):>6} tok{trunc} | "
                    f"{h.resolved_name:<28} | {h.target_preview}"
                )

        if show_steps and s.steps:
            print(f"\n[{s.conv_id[:8]}] Per-step breakdown (sorted by time):")
            print(f"  {'STEP':>5} {'DELTA':>7} {'UNCACHED':>10} {'CACHE':>10} {'TOTAL_IN':>10} {'OUTPUT':>8}  TOOLS")
            for st in s.steps:
                tools_str = ", ".join(st.tool_names) if st.tool_names else "-"
                print(
                    f"  {st.step_index:>5} {fmt_duration(st.delta_seconds):>7} "
                    f"{fmt_int(st.uncached_input_tokens):>10} {fmt_int(st.cache_read_tokens):>10} "
                    f"{fmt_int(st.total_input_tokens):>10} {fmt_int(st.output_tokens):>8}  {tools_str}"
                )
    print()


def print_batch_terminal_report(report: BatchAuditReport) -> None:
    """Print fleet-wide leak attribution, model/project breakdown, and MI telemetry."""
    n = len(report.sessions)
    denom_usd = max(report.total_usd, 1e-9)

    print(
        f"\nAnalyzed sessions: {n} (skipped legacy w/o telemetry: {len(report.skipped_no_telemetry)}) | "
        f"Total Reqs: {fmt_int(report.total_requests)} | Cache Hit: {report.cache_hit_pct:.1f}% | "
        f"Est. Total Spend: ${report.total_usd:.2f}"
    )
    if report.unpriced_models:
        print(f"Note: unpriced models fell back to default rate: {', '.join(sorted(report.unpriced_models))}")

    print("\n=== TOP COST LEAK DRIVERS (IN USD) ===")
    print(f"1. Output tokens cost:               ${report.output_cost_usd:7.2f} ({report.output_cost_usd / denom_usd * 100:4.1f}%)")
    print(f"2. High-context carry (>80k tok):    ${report.high_ctx_80k_usd:7.2f} ({report.high_ctx_80k_usd / denom_usd * 100:4.1f}%)")
    print(f"   of which >120k bloat carry:       ${report.high_ctx_120k_usd:7.2f} ({report.high_ctx_120k_usd / denom_usd * 100:4.1f}%)")
    print(f"3. Cache resets & model switches:    ${report.total_reset_waste_usd:7.2f} ({report.total_reset_waste_usd / denom_usd * 100:4.1f}%)")
    print(
        f"   (idle >=3m: ${report.idle_reset_usd:.2f} | "
        f"model switch: ${report.model_switch_usd:.2f} | other: ${report.other_reset_usd:.2f})"
    )

    if report.flag_counts:
        print("\n=== RED-FLAG FREQUENCY ACROSS SESSIONS ===")
        for fl, cnt in report.flag_counts.most_common():
            print(f"- {fl:<20} {cnt:>3}/{n} ({cnt / max(n, 1) * 100:4.1f}%)")

    print("\n=== SPEND BY MODEL ===")
    print(f"{'MODEL':<32} {'CHATS':>5} {'STEPS':>6} {'AVG_CTX':>8} {'HIT%':>6} {'EST_USD':>9} {'SHARE':>6}")
    for m in report.by_model:
        print(
            f"{m.model[:31]:<32} {m.sessions:>5} {m.steps:>6} {m.avg_ctx // 1000:>6}k "
            f"{m.cache_hit_pct:>5.1f}% ${m.total_usd:>8.2f} {m.total_usd / denom_usd * 100:>5.1f}%"
        )

    print("\n=== SPEND & MICROINDEX ADOPTION BY PROJECT ===")
    print(f"{'PROJECT':<24} {'CHATS':>5} {'STEPS':>6} {'AVG_PEAK':>8} {'HIT%':>6} {'MI%':>6} {'EST_USD':>9}")
    for p in report.by_project[:12]:
        print(
            f"{p.project[:23]:<24} {p.sessions:>5} {p.steps:>6} {p.avg_peak_ctx // 1000:>6}k "
            f"{p.cache_hit_pct:>5.1f}% {p.mi_adoption_pct:>5.1f}% ${p.total_usd:>8.2f}"
        )

    hi, lo = report.high_mi_cohort, report.low_mi_cohort
    print("\n=== OBSERVATIONAL A/B: MICROINDEX ADOPTION (discovery >= 4) ===")
    print(
        f"- {hi.label:<16} chats={hi.sessions:>2} | avg/chat=${hi.avg_usd_per_session:.3f} | "
        f"avg/step=${hi.avg_usd_per_step:.4f} | avg_peak={hi.avg_peak_ctx // 1000}k | avg_delta=+{fmt_int(hi.avg_net_delta)}"
    )
    print(
        f"- {lo.label:<16} chats={lo.sessions:>2} | avg/chat=${lo.avg_usd_per_session:.3f} | "
        f"avg/step=${lo.avg_usd_per_step:.4f} | avg_peak={lo.avg_peak_ctx // 1000}k | avg_delta=+{fmt_int(lo.avg_net_delta)}"
    )

    if report.full_read_ext_counts:
        print("\n=== TOP FULL-FILE READ EXTENSIONS ===")
        for ext, cnt in report.full_read_ext_counts.most_common(10):
            tag = "indexed" if ext in INDEXED_CODE_EXTENSIONS else "UNINDEXED"
            print(f"- {ext:<16} {cnt:>4}x  [{tag}]")

    if report.tool_response_tok_by_name:
        print("\n=== TOP TOOL RESPONSE BLOAT BY TOOL (EST. TOKENS) ===")
        for name, tok in report.tool_response_tok_by_name.most_common(8):
            print(f"- {name:<34} ~{fmt_int(tok):>9} tok")

    print("\n=== TOP 10 MOST EXPENSIVE SESSIONS ===")
    for a in sorted(report.sessions, key=lambda x: x.est_cost_usd, reverse=True)[:10]:
        s = a.stats
        fl_str = ", ".join(a.flags) if a.flags else "OK"
        print(
            f"{s.conv_id[:12]} | {s.project_name[:15]:<15} | ${a.est_cost_usd:6.3f} | "
            f"reqs={s.requests:3d} | peak={s.peak_context_tokens // 1000:3d}k | "
            f"hit={s.cache_hit_pct:4.1f}% | MI={s.microindex_adoption_pct:4.1f}% | {fl_str}"
        )

    print("\n=== ACTIONABLE DIAGNOSTICS ===")
    print("Workflow / Process Fixes:")
    for item in report.workflow_fixes:
        print(f"  * {item}")
    print("MicroIndex Evolution Opportunities:")
    for item in report.indexer_opportunities:
        print(f"  * {item}")
    print()


def export_batch_json(report: BatchAuditReport, out_path: Path) -> None:
    """Write structured batch audit summary + per-session rows to JSON."""
    payload = {
        "summary": {
            "analyzed_sessions": len(report.sessions),
            "skipped_no_telemetry": len(report.skipped_no_telemetry),
            "total_requests": report.total_requests,
            "total_usd": round(report.total_usd, 4),
            "cache_hit_pct": round(report.cache_hit_pct, 2),
            "output_cost_usd": round(report.output_cost_usd, 4),
            "high_ctx_80k_usd": round(report.high_ctx_80k_usd, 4),
            "high_ctx_120k_usd": round(report.high_ctx_120k_usd, 4),
            "idle_reset_usd": round(report.idle_reset_usd, 4),
            "model_switch_usd": round(report.model_switch_usd, 4),
            "other_reset_usd": round(report.other_reset_usd, 4),
            "flag_counts": dict(report.flag_counts),
            "full_read_ext_counts": dict(report.full_read_ext_counts.most_common(20)),
            "workflow_fixes": report.workflow_fixes,
            "indexer_opportunities": report.indexer_opportunities,
        },
        "sessions": [
            {
                "conv_id": a.stats.conv_id,
                "project": a.stats.project_name,
                "verdict": a.verdict_label,
                "requests": a.stats.requests,
                "peak_context": a.stats.peak_context_tokens,
                "cache_hit_pct": round(a.stats.cache_hit_pct, 2),
                "mi_adoption_pct": round(a.stats.microindex_adoption_pct, 2),
                "est_cost_usd": round(a.est_cost_usd, 4),
                "output_cost_usd": round(a.output_cost_usd, 4),
                "high_ctx_80k_usd": round(a.high_ctx_80k_usd, 4),
                "reset_waste_usd": round(a.total_reset_waste_usd, 4),
                "mi_search_calls": a.mi_search_calls,
                "mi_chunk_calls": a.mi_chunk_calls,
                "sliced_reads": a.sliced_reads,
                "full_reads_indexed": a.full_reads_indexed,
                "full_reads_non_indexed": a.full_reads_non_indexed,
                "mi_fallback_rate_pct": round(a.mi_fallback_rate_pct, 1),
                "flags": a.flags,
            }
            for a in sorted(report.sessions, key=lambda x: x.est_cost_usd, reverse=True)
        ],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def export_batch_csv(report: BatchAuditReport, out_path: Path) -> None:
    """Write per-session audit metrics to a CSV file."""
    fieldnames = [
        "conv_id",
        "project",
        "verdict",
        "requests",
        "peak_context",
        "cache_hit_pct",
        "mi_adoption_pct",
        "est_cost_usd",
        "output_cost_usd",
        "high_ctx_80k_usd",
        "reset_waste_usd",
        "mi_search_calls",
        "mi_chunk_calls",
        "sliced_reads",
        "full_reads_indexed",
        "full_reads_non_indexed",
        "mi_fallback_rate_pct",
        "flags",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for a in sorted(report.sessions, key=lambda x: x.est_cost_usd, reverse=True):
            writer.writerow(
                {
                    "conv_id": a.stats.conv_id,
                    "project": a.stats.project_name,
                    "verdict": a.verdict_label,
                    "requests": a.stats.requests,
                    "peak_context": a.stats.peak_context_tokens,
                    "cache_hit_pct": round(a.stats.cache_hit_pct, 2),
                    "mi_adoption_pct": round(a.stats.microindex_adoption_pct, 2),
                    "est_cost_usd": round(a.est_cost_usd, 4),
                    "output_cost_usd": round(a.output_cost_usd, 4),
                    "high_ctx_80k_usd": round(a.high_ctx_80k_usd, 4),
                    "reset_waste_usd": round(a.total_reset_waste_usd, 4),
                    "mi_search_calls": a.mi_search_calls,
                    "mi_chunk_calls": a.mi_chunk_calls,
                    "sliced_reads": a.sliced_reads,
                    "full_reads_indexed": a.full_reads_indexed,
                    "full_reads_non_indexed": a.full_reads_non_indexed,
                    "mi_fallback_rate_pct": round(a.mi_fallback_rate_pct, 1),
                    "flags": "; ".join(a.flags),
                }
            )


_EXIT_CODE_RE = re.compile(r"Command exited with code (\d+)")


def _shorten_path(raw_path: str, workspace_dir: str) -> str:
    if not raw_path:
        return ""
    if workspace_dir and raw_path.startswith(workspace_dir.rstrip("/") + "/"):
        return raw_path[len(workspace_dir.rstrip("/")) + 1 :]
    return raw_path


def generate_handoff(conv_id_or_path: str, max_lines: int = 30) -> str:
    """Deterministically build a compact (<500 tok, <=30 lines) handoff block from transcript.jsonl."""
    transcript_path = resolve_transcript_path(conv_id_or_path, prefer_full=False)
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    conv_id = transcript_path.parts[-4] if ".system_generated" in transcript_path.parts else transcript_path.stem
    workspace_dir = ""
    project_name = "unknown"
    latest_goal = ""
    latest_model = "unknown"
    modified_files: list[str] = []
    seen_files: set[str] = set()
    commands: list[list[str]] = []  # [cmd, status]
    pending_queue: list[list[str] | None] = []
    latest_steps: list[dict[str, str]] = []

    with transcript_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            row_type = row.get("type")
            if row_type == "USER_INPUT":
                content = str(row.get("content") or "")
                ws_match = _WORKSPACE_LINE_RE.search(content)
                if ws_match and not workspace_dir:
                    workspace_dir = ws_match.group(1).strip().rstrip("/")
                    project_name = Path(workspace_dir).name or project_name
                req_match = _USER_REQ_RE.search(content)
                raw_goal = req_match.group(1) if req_match else content
                goal_clean = " ".join(raw_goal.split())
                if goal_clean:
                    latest_goal = goal_clean[:180] + ("..." if len(goal_clean) > 180 else "")

            elif row_type == "PLANNER_RESPONSE":
                raw_model = str(row.get("model") or "")
                if raw_model:
                    latest_model = normalize_model_name(raw_model) or raw_model
                pending_queue.clear()
                for tc in row.get("tool_calls") or []:
                    name = str(tc.get("name") or "")
                    args = _extract_args_dict(tc)
                    if name in EDIT_TOOL_NAMES or name == "write_file":
                        fp = _unwrap_str(_get_ci(args, "Path", "TargetFile", "file_path", "path"))
                        if fp:
                            if project_name == "unknown":
                                proj = _extract_project_from_path(fp)
                                if proj:
                                    project_name = proj
                            short_fp = _shorten_path(fp, workspace_dir)
                            if short_fp not in seen_files:
                                seen_files.add(short_fp)
                                modified_files.append(short_fp)
                        pending_queue.append(None)
                    elif name == "run_command":
                        cmd_line = _unwrap_str(_get_ci(args, "CommandLine", "command"))
                        cmd_clean = " ".join(cmd_line.split())
                        if len(cmd_clean) > 72:
                            cmd_clean = cmd_clean[:69] + "..."
                        entry = [cmd_clean or "(empty)", "pending"]
                        commands.append(entry)
                        pending_queue.append(entry)
                    elif name == "update_steps":
                        raw_steps = _unwrap_json_value(args.get("steps"))
                        if isinstance(raw_steps, list):
                            latest_steps = [
                                {
                                    "status": str(st.get("status") or "pending"),
                                    "title": str(st.get("title") or "").strip(),
                                }
                                for st in raw_steps
                                if isinstance(st, dict) and st.get("title")
                            ]
                        pending_queue.append(None)
                    else:
                        pending_queue.append(None)

            elif row_type == "GENERIC":
                if pending_queue:
                    entry = pending_queue.pop(0)
                    if entry is not None:
                        content = str(row.get("content") or "")
                        m = _EXIT_CODE_RE.search(content)
                        if m:
                            entry[1] = f"exit {m.group(1)}"
                        elif "still running" in content.lower() or "background" in content.lower():
                            entry[1] = "running"
                        else:
                            entry[1] = "done"

    lines: list[str] = [
        f"=== HANDOFF ({conv_id[:8]}) ===",
        f"Project: {project_name}" + (f" ({workspace_dir})" if workspace_dir else ""),
        f"Model: {latest_model} — DO NOT switch model mid-session (avoids cache reset!)",
        f"Goal: {latest_goal or '(none)'}",
    ]

    if modified_files:
        lines.append(f"Modified files ({len(modified_files)}):")
        for fp in modified_files[:8]:
            lines.append(f"  - {fp}")
        if len(modified_files) > 8:
            lines.append(f"  ... +{len(modified_files) - 8} more")
    else:
        lines.append("Modified files: none")

    recent_cmds = commands[-4:]
    if recent_cmds:
        lines.append("Recent commands:")
        for cmd_str, status in recent_cmds:
            lines.append(f"  - [{status}] {cmd_str}")
    else:
        lines.append("Recent commands: none")

    open_steps = [st for st in latest_steps if st["status"] in ("in_progress", "pending")]
    if open_steps:
        lines.append(f"Open steps ({len(open_steps)}):")
        for st in open_steps[:6]:
            lines.append(f"  - [{st['status']}] {st['title']}")
    else:
        lines.append("Open steps: none")

    lines.append("=== END HANDOFF ===")
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + ["=== END HANDOFF ==="]
    return "\n".join(lines)


def print_rule_regression_report(
    before_label: str,
    before: dict[str, float],
    after_label: str,
    after: dict[str, float],
) -> None:
    """Print a 4-metric AGENT_RULES.md regression comparison table."""
    specs = [
        ("mi_adoption_pct", "mi_adoption_pct", "%", True),
        ("mi_chunk_calls (>0%)", "mi_chunk_calls_pct", "%", True),
        ("full_reads_indexed / chat", "full_reads_indexed_per_session", "", False),
        ("high_ctx (>80k) spend %", "high_ctx_80k_share_pct", "%", False),
    ]
    print(colorize("\n=== AGENT_RULES REGRESSION CHECK ===", "1;36"))
    print(
        f"Before: {before_label} (n={int(before['sessions'])})  vs  "
        f"After: {after_label} (n={int(after['sessions'])})"
    )
    print(f"{'METRIC':<28} {'BEFORE':>9} {'AFTER':>9} {'DELTA':>9}  STATUS")
    print("-" * 68)
    for label, key, unit, higher_is_better in specs:
        b_val = before.get(key, 0.0)
        a_val = after.get(key, 0.0)
        delta = a_val - b_val
        if abs(delta) < 0.05:
            status = "UNCHANGED"
        elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
            status = "IMPROVED"
        else:
            status = "REGRESSED"
        b_str = f"{b_val:.1f}{unit}"
        a_str = f"{a_val:.1f}{unit}"
        d_str = f"{delta:+.1f}{unit}"
        status_str = colorize(status, status_color_code(status))
        print(f"{label:<28} {b_str:>9} {a_str:>9} {d_str:>9}  {status_str}")
    print()


def compare_with_baseline(report: BatchAuditReport, baseline_path: Path) -> None:
    """Compare current BatchAuditReport against a saved chats.audit.json baseline."""
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    before = compute_rule_regression_metrics_from_json(payload)
    after = compute_rule_regression_metrics(report)
    print_rule_regression_report(baseline_path.name, before, "current", after)


def compare_before_date(all_stats: list[ConversationStats], cutoff_date: date) -> None:
    """Split sessions around cutoff_date (YYYY-MM-DD) and compare the 4 rule metrics."""
    before_stats: list[ConversationStats] = []
    after_stats: list[ConversationStats] = []
    for st in all_stats:
        if not st.has_telemetry:
            continue
        ts = st.last_ts or st.first_ts
        if ts is None:
            continue
        if ts.date() < cutoff_date:
            before_stats.append(st)
        else:
            after_stats.append(st)
    before_report = aggregate_batch(before_stats)
    after_report = aggregate_batch(after_stats)
    print_rule_regression_report(
        f"< {cutoff_date.isoformat()}",
        compute_rule_regression_metrics(before_report),
        f">= {cutoff_date.isoformat()}",
        compute_rule_regression_metrics(after_report),
    )
