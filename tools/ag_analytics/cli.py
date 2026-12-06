"""CLI entry point for Antigravity session & fleet analytics."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .batch import (
    compare_before_date,
    compare_with_baseline,
    export_batch_csv,
    export_batch_json,
    generate_handoff,
    print_batch_terminal_report,
    print_session_terminal_report,
)
from .html_report import render_batch_html_report, render_session_html_report
from .metrics import aggregate_batch, check_active_threshold, colorize, status_color_code
from .parser import (
    BRAIN_DIR,
    ConversationStats,
    list_recent_conv_ids,
    load_chat_titles,
    parse_conversation,
    resolve_chat_title,
)
from .pricing import normalize_model_name

MAX_CHECK_ACTIVE_CHATS = 10


def _filter_stats(
    items: list[ConversationStats],
    project: str | None,
    model: str | None,
    since_days: int | None,
) -> list[ConversationStats]:
    cutoff = None
    if since_days is not None and since_days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=since_days)

    out: list[ConversationStats] = []
    for s in items:
        if project and project.lower() not in s.project_name.lower():
            continue
        if model:
            target_m = normalize_model_name(model)
            if not any(target_m in normalize_model_name(m) for m in s.model_counts):
                continue
        if cutoff and s.last_ts:
            ts_utc = s.last_ts if s.last_ts.tzinfo else s.last_ts.replace(tzinfo=timezone.utc)
            if ts_utc < cutoff:
                continue
        out.append(s)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ag_analytics",
        description="Antigravity conversation analytics: single-session drill-down and fleet-wide leak audit.",
    )
    parser.add_argument("conv_ids", nargs="*", help="Conversation IDs or paths to transcript.jsonl")
    parser.add_argument("--audit", action="store_true", help="Run fleet-wide batch audit across transcripts")
    parser.add_argument("--latest", "--recent", "--limit", type=int, default=0, help="Inspect N most recent conversations")
    parser.add_argument(
        "--check-active",
        action="store_true",
        help="Quick health check of the active or up to 10 most recent chats (use with --latest/--limit N)",
    )
    parser.add_argument("--handoff", action="store_true", help="Generate compact deterministic handoff block for a new chat")
    parser.add_argument("--full-sizes", action="store_true", help="Read transcript_full.jsonl for exact tool response sizes")
    parser.add_argument("--project", type=str, default=None, help="Filter batch audit by project/workspace substring")
    parser.add_argument("--model", type=str, default=None, help="Filter batch audit by model substring")
    parser.add_argument("--since-days", type=int, default=None, help="Filter batch audit to last N days")
    parser.add_argument("--baseline", metavar="PATH", help="Compare batch audit against baseline chats.audit.json")
    parser.add_argument("--compare-before", metavar="YYYY-MM-DD", help="Compare 4 rule metrics before vs on/after date")
    parser.add_argument("--steps", action="store_true", help="Print per-step breakdown in single-session mode")
    parser.add_argument("--html", metavar="PATH", help="Write interactive HTML dashboard to PATH")
    parser.add_argument("--json-out", metavar="PATH", help="Save batch audit summary as JSON")
    parser.add_argument("--csv-out", metavar="PATH", help="Save batch audit sessions as CSV")
    parser.add_argument("--drilldown", type=int, default=8, help="Number of top expensive sessions in batch HTML")
    parser.add_argument("--open", action="store_true", help="Open generated HTML report with xdg-open")
    args = parser.parse_args(argv)

    if args.handoff:
        active_ids = list(args.conv_ids)[:1] or list_recent_conv_ids(1, BRAIN_DIR)
        if not active_ids:
            print("No conversations found.")
            return 1
        try:
            print(generate_handoff(active_ids[0]))
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.check_active:
        if args.conv_ids:
            if args.latest > MAX_CHECK_ACTIVE_CHATS:
                print(
                    f"Note: --check-active shows up to {MAX_CHECK_ACTIVE_CHATS} chats; limiting to {MAX_CHECK_ACTIVE_CHATS}.",
                    file=sys.stderr,
                )
            limit = min(args.latest, MAX_CHECK_ACTIVE_CHATS) if args.latest > 0 else MAX_CHECK_ACTIVE_CHATS
            active_ids = list(args.conv_ids)[:limit]
        else:
            requested = args.latest if args.latest > 0 else 1
            if requested > MAX_CHECK_ACTIVE_CHATS:
                print(
                    f"Note: --check-active shows up to {MAX_CHECK_ACTIVE_CHATS} recent chats; limiting to {MAX_CHECK_ACTIVE_CHATS}.",
                    file=sys.stderr,
                )
                requested = MAX_CHECK_ACTIVE_CHATS
            active_ids = list_recent_conv_ids(requested, BRAIN_DIR)

        if not active_ids:
            print("No conversations found.")
            return 1

        parsed_sessions: list[ConversationStats] = []
        for target in active_ids:
            try:
                parsed_sessions.append(parse_conversation(target, prefer_full=args.full_sizes))
            except FileNotFoundError as exc:
                print(f"Warning: {exc}", file=sys.stderr)

        if not parsed_sessions:
            print("No conversations found.")
            return 1

        titles = load_chat_titles(
            [s.conv_id for s in parsed_sessions],
            db_path=BRAIN_DIR.parent / "conversation_summaries.db",
        )
        max_exit_code = 0
        for idx, s in enumerate(parsed_sessions):
            if idx > 0:
                print()
            res = check_active_threshold(s)
            max_exit_code = max(max_exit_code, res.exit_code)
            badge = colorize(f"[{res.label}]", status_color_code(res.exit_code))
            chat_title = resolve_chat_title(s, titles)
            print(
                f"{badge} {s.conv_id[:8]} ({s.project_name}) — Context at {s.peak_context_tokens // 1000}k "
                f"({s.requests} reqs, ${s.est_cost_usd:.2f}, MI {s.microindex_adoption_pct:.0f}%): {res.advice}"
            )
            print(f"  Chat: {chat_title}")
            print(f"  Reasons: {'; '.join(res.reasons)}")
            est_cost_str = colorize(f"~${res.next_10_reqs_est_usd:.3f}", status_color_code(res.exit_code))
            print(
                f"  Next 10 reqs est. @ ~{res.current_context_tokens // 1000}k ctx ({res.model}): "
                f"{est_cost_str}"
            )
        return max_exit_code

    if args.audit:
        limit = args.latest or 200
        targets = list(args.conv_ids) or list_recent_conv_ids(limit, BRAIN_DIR)
        parsed: list[ConversationStats] = []
        for target in targets:
            try:
                parsed.append(parse_conversation(target, prefer_full=args.full_sizes))
            except FileNotFoundError as exc:
                print(f"Warning: {exc}", file=sys.stderr)
        filtered = _filter_stats(parsed, args.project, args.model, args.since_days)
        if not filtered:
            print("No matching transcripts found.")
            return 1
        report = aggregate_batch(filtered)
        print_batch_terminal_report(report)

        if args.baseline:
            bp = Path(args.baseline).expanduser().resolve()
            if not bp.is_file():
                print(f"Error: Baseline file not found: {bp}", file=sys.stderr)
                return 1
            compare_with_baseline(report, bp)
        if args.compare_before:
            try:
                cutoff_date = date.fromisoformat(args.compare_before)
            except ValueError:
                print(f"Error: Invalid --compare-before date '{args.compare_before}' (expected YYYY-MM-DD)", file=sys.stderr)
                return 1
            compare_before_date(filtered, cutoff_date)

        if args.json_out:
            jp = Path(args.json_out).expanduser().resolve()
            export_batch_json(report, jp)
            print(f"JSON audit saved to: {jp}")
        if args.csv_out:
            cp = Path(args.csv_out).expanduser().resolve()
            export_batch_csv(report, cp)
            print(f"CSV audit saved to: {cp}")
        if args.html:
            hp = Path(args.html).expanduser().resolve()
            render_batch_html_report(report, hp, drilldown_limit=args.drilldown)
            print(f"HTML audit dashboard saved to: {hp}")
            if args.open:
                subprocess.Popen(["xdg-open", str(hp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return 0

    targets = list(args.conv_ids)
    if args.latest > 0 or not targets:
        targets.extend(list_recent_conv_ids(args.latest or 1, BRAIN_DIR))

    all_stats: list[ConversationStats] = []
    for target in targets:
        try:
            all_stats.append(parse_conversation(target, prefer_full=args.full_sizes))
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print_session_terminal_report(all_stats, show_steps=args.steps)
    if args.html:
        out_path = Path(args.html).expanduser().resolve()
        render_session_html_report(all_stats, out_path)
        print(f"HTML report saved to: {out_path}")
        if args.open:
            subprocess.Popen(["xdg-open", str(out_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
