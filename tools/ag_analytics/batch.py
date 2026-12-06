"""Terminal reporting and JSON/CSV export for single-session and batch audits."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .html_report import fmt_duration, fmt_int
from .metrics import BatchAuditReport
from .parser import INDEXED_CODE_EXTENSIONS, ConversationStats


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
            f"[{verdict_label}] {models_str}"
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
