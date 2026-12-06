"""Self-contained HTML dashboard for fleet-wide audit and per-session drill-down."""

from __future__ import annotations

import html
from pathlib import Path

from .metrics import BatchAuditReport, SessionAudit
from .parser import INDEXED_CODE_EXTENSIONS, ConversationStats, StepMetric
from .pricing import CACHE_READ_MULTIPLIER, OUTPUT_WEIGHT_MULTIPLIER


def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {rem}s"
    return f"{minutes}m {rem}s"


def _build_svg_single_mode(steps: list[StepMetric], weighted: bool) -> str:
    """Render an inline SVG bar chart with Cost-Weighted / Raw mode and reset markers."""
    width = max(680, len(steps) * 24 + 60)
    height = 236
    pad_left, pad_bottom, pad_top = 56, 30, 26
    plot_h = height - pad_bottom - pad_top

    def _vals(st: StepMetric) -> tuple[float, float, float]:
        if weighted:
            return (
                st.cache_read_tokens * CACHE_READ_MULTIPLIER,
                float(st.uncached_input_tokens),
                st.output_tokens * OUTPUT_WEIGHT_MULTIPLIER,
            )
        return (
            float(st.cache_read_tokens),
            float(st.uncached_input_tokens),
            float(st.output_tokens),
        )

    max_val = max((sum(_vals(s)) for s in steps), default=1.0) or 1.0
    bar_w = max(8, min(28, (width - pad_left - 20) // max(len(steps), 1) - 4))

    bars: list[str] = []
    markers: list[str] = []
    for idx, st in enumerate(steps):
        x = pad_left + idx * (bar_w + 4)
        v_cache, v_uncached, v_out = _vals(st)
        cache_h = v_cache / max_val * plot_h
        uncached_h = v_uncached / max_val * plot_h
        out_h = v_out / max_val * plot_h

        y_cache = pad_top + plot_h - cache_h
        y_uncached = y_cache - uncached_h
        y_out = y_uncached - out_h

        tooltip = (
            f"Step {st.step_index} ({st.model}) | eff_cost: {fmt_int(st.effective_cost_tokens)} "
            f"(${st.est_cost_usd:.4f}) | raw in: {fmt_int(st.total_input_tokens)} "
            f"(uncached: {fmt_int(st.uncached_input_tokens)}, cache: {fmt_int(st.cache_read_tokens)}) "
            f"| out: {fmt_int(st.output_tokens)}"
        )
        bars.append(
            f"<g><title>{html.escape(tooltip)}</title>"
            f"<rect x='{x}' y='{y_cache:.1f}' width='{bar_w}' height='{cache_h:.1f}' fill='#22c55e' rx='2'/>"
            f"<rect x='{x}' y='{y_uncached:.1f}' width='{bar_w}' height='{uncached_h:.1f}' fill='#3b82f6' rx='2'/>"
            f"<rect x='{x}' y='{y_out:.1f}' width='{bar_w}' height='{out_h:.1f}' fill='#f59e0b' rx='2'/>"
            f"<text x='{x + bar_w / 2:.1f}' y='{height - 10}' text-anchor='middle' font-size='10' fill='#94a3b8'>{st.step_index}</text>"
            f"</g>"
        )

        # Draw vertical marker between this step and the next if cache reset / model switch occurred
        if st.next_step_cache_flag and idx + 1 < len(steps):
            mx = x + bar_w + 2
            is_switch = "MODEL SWITCH" in st.next_step_cache_flag
            color = "#a855f7" if is_switch else "#ef4444"
            short_lbl = "SW" if is_switch else "CR"
            markers.append(
                f"<g><title>{html.escape(st.next_step_cache_flag)}</title>"
                f"<line x1='{mx:.1f}' y1='{pad_top - 4}' x2='{mx:.1f}' y2='{pad_top + plot_h}' "
                f"stroke='{color}' stroke-width='1.5' stroke-dasharray='3,2'/>"
                f"<text x='{mx:.1f}' y='{pad_top - 8}' text-anchor='middle' font-size='9' font-weight='700' fill='{color}'>{short_lbl}</text>"
                f"</g>"
            )

    return (
        f"<div class='chart-scroll'>"
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' xmlns='http://www.w3.org/2000/svg'>"
        f"<line x1='{pad_left}' y1='{pad_top}' x2='{pad_left}' y2='{pad_top + plot_h}' stroke='#334155'/>"
        f"<line x1='{pad_left}' y1='{pad_top + plot_h}' x2='{width - 10}' y2='{pad_top + plot_h}' stroke='#334155'/>"
        f"<text x='{pad_left - 6}' y='{pad_top + 10}' text-anchor='end' font-size='10' fill='#94a3b8'>{fmt_int(round(max_val))}</text>"
        f"<text x='{pad_left - 6}' y='{pad_top + plot_h}' text-anchor='end' font-size='10' fill='#94a3b8'>0</text>"
        + "".join(bars)
        + "".join(markers)
        + "</svg></div>"
    )


def build_svg_bar_chart(steps: list[StepMetric]) -> str:
    """Generate a self-contained chart block with Cost-Weighted / Raw Tokens toggle."""
    if not steps:
        return "<p class='muted'>No PLANNER_RESPONSE steps recorded.</p>"

    weighted_svg = _build_svg_single_mode(steps, weighted=True)
    raw_svg = _build_svg_single_mode(steps, weighted=False)
    return (
        "<div class='chart-container'>"
        "<div class='chart-toolbar'>"
        "<div class='legend'>"
        "<span class='dot cache'></span> Cache Read "
        "<span class='dot uncached'></span> Uncached Input "
        "<span class='dot output'></span> Output "
        "<span class='dot cr'></span> CR = Cache Reset "
        "<span class='dot sw'></span> SW = Model Switch"
        "</div>"
        "<div class='mode-toggle'>"
        "<button type='button' class='mode-btn active' data-mode='weighted'>Cost-Weighted (0.1x Cache / 1x In / 5x Out)</button>"
        "<button type='button' class='mode-btn' data-mode='raw'>Raw Tokens</button>"
        "</div>"
        "</div>"
        f"<div class='chart-view active' data-view='weighted'>{weighted_svg}</div>"
        f"<div class='chart-view' data-view='raw'>{raw_svg}</div>"
        "</div>"
    )


def _render_session_card(s: ConversationStats) -> str:
    models_str = ", ".join(f"{m} ({c})" for m, c in s.model_counts.most_common()) or "-"
    active_dur = fmt_duration(s.active_duration_seconds())
    wall_dur = fmt_duration(s.wall_duration_seconds)
    v_level, v_label, v_reasons = s.health_verdict()
    verdict_badge = f"<span class='verdict verdict-{v_level}'>{html.escape(v_label)}</span>"
    resets = s.cache_reset_events()
    total_waste = sum(w for _, _, w in resets)

    waste_rows = "".join(
        f"<tr><td>{st.step_index} &rarr; {nxt.step_index}</td>"
        f"<td><span class='flag'>{html.escape(st.next_step_cache_flag)}</span></td>"
        f"<td>{fmt_int(nxt.uncached_input_tokens)}</td>"
        f"<td><b>${wasted:.4f}</b></td>"
        f"<td><code>{html.escape(', '.join(st.tool_names) or '-')}</code></td></tr>"
        for st, nxt, wasted in resets
    )
    tool_badges = "".join(
        f"<span class='badge'>{html.escape(name)}: <b>{cnt}</b></span>"
        for name, cnt in s.tool_counts.most_common()
    ) or "<span class='muted'>No tool calls</span>"

    bloat_steps = sorted(
        [st for st in s.steps if st.tool_names and st.next_step_net_context_added > 0],
        key=lambda st: st.next_step_net_context_added,
        reverse=True,
    )[:10]
    bloat_rows = "".join(
        f"<tr><td>{st.step_index}</td><td><code>{html.escape(', '.join(st.tool_names))}</code></td>"
        f"<td><b>+{fmt_int(st.next_step_net_context_added)}</b></td>"
        f"<td>+{fmt_int(st.next_step_uncached_added)}"
        f"{f' <span class=flag>{html.escape(st.next_step_cache_flag)}</span>' if st.next_step_cache_flag else ''}</td>"
        f"<td>{fmt_int(st.total_input_tokens)}</td></tr>"
        for st in bloat_steps
    )

    heaviest = [h for h in sorted(s.invocations, key=lambda i: i.response_chars, reverse=True) if h.response_chars > 0][:8]
    offender_rows = "".join(
        f"<tr><td>{h.step_index}</td><td>~{fmt_int(h.est_response_tokens)}"
        f"{' (trunc)' if h.response_truncated else ''}</td>"
        f"<td><code>{html.escape(h.resolved_name)}</code></td>"
        f"<td><code>{html.escape(h.target_preview)}</code></td></tr>"
        for h in heaviest
    )

    prompt_html = f"<div class='muted' style='margin-bottom:8px'>{html.escape(s.prompt_preview)}</div>" if s.prompt_preview else ""
    return (
        f"<section class='card' id='conv-{html.escape(s.conv_id)}'>"
        f"<div class='card-header'><h2>[{html.escape(s.project_name)}] <code>{html.escape(s.conv_id[:12])}</code></h2>{verdict_badge}</div>"
        f"{prompt_html}"
        f"<div class='verdict-reasons verdict-{v_level}-text'>{html.escape(' · '.join(v_reasons))}</div>"
        f"<div class='kpis'>"
        f"<div><span>Requests</span><b>{s.requests}</b></div>"
        f"<div><span>Peak Ctx</span><b>{s.peak_context_tokens // 1000}k</b></div>"
        f"<div><span>Cache Hit</span><b>{s.cache_hit_pct:.1f}%</b></div>"
        f"<div><span>MI Adoption</span><b>{s.microindex_adoption_pct:.1f}%</b></div>"
        f"<div><span>Output Tok</span><b>{fmt_int(s.output_tokens)}</b></div>"
        f"<div><span>Est. USD</span><b>${s.est_cost_usd:.4f}</b></div>"
        f"<div><span>Active / Wall</span><b>{active_dur} / {wall_dur}</b></div>"
        f"<div><span>Models</span><b style='font-size:13px'>{html.escape(models_str)}</b></div>"
        f"</div>"
        f"{build_svg_bar_chart(s.steps)}"
        f"<h3>Tool Calls ({sum(s.tool_counts.values())})</h3>"
        f"<div class='badges'>{tool_badges}</div>"
        f"<h3>Top Context Bloat Steps (Net Context Added = &Delta; Total In)</h3>"
        f"<table><thead><tr><th>Step</th><th>Tools Executed</th><th>Net Added</th><th>Uncached Spike</th><th>Step Total In</th></tr></thead>"
        f"<tbody>{bloat_rows or '<tr><td colspan=5 class=muted>No multi-step tool deltas recorded</td></tr>'}</tbody></table>"
        f"<h3>Top Tool Response Offenders</h3>"
        f"<table><thead><tr><th>Step</th><th>Est. Resp Tok</th><th>Tool</th><th>Target</th></tr></thead>"
        f"<tbody>{offender_rows or '<tr><td colspan=4 class=muted>No tool responses recorded</td></tr>'}</tbody></table>"
        f"<h3>Cache Reset &amp; Model Switch Waste ({len(resets)} events, ~${total_waste:.4f} wasted)</h3>"
        f"<table><thead><tr><th>Transition</th><th>Reason</th><th>Uncached Re-processed</th><th>Est. Waste</th><th>Tools</th></tr></thead>"
        f"<tbody>{waste_rows or '<tr><td colspan=5 class=muted>No cache resets or model switches detected</td></tr>'}</tbody></table>"
        f"</section>"
    )


_BASE_CSS = """
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
  h1, h2, h3 { margin: 0 0 12px; font-weight: 600; }
  h3 { margin-top: 16px; }
  a { color: #38bdf8; text-decoration: none; }
  a:hover { text-decoration: underline; }
  code { background: #0f172a; padding: 2px 6px; border-radius: 4px; font-size: 0.88em; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 20px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 12px; margin: 14px 0; }
  .kpis div { background: #0f172a; padding: 12px; border-radius: 8px; border: 1px solid #334155; }
  .kpis span { display: block; font-size: 12px; color: #94a3b8; }
  .kpis b { font-size: 19px; color: #f8fafc; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }
  th { color: #94a3b8; font-weight: 600; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .badge { background: #0f172a; border: 1px solid #334155; border-radius: 999px; padding: 4px 10px; font-size: 12px; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 12px; color: #cbd5e1; margin: 8px 0; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; }
  .dot.cache { background: #22c55e; }
  .dot.uncached { background: #3b82f6; }
  .dot.output { background: #f59e0b; }
  .dot.cr { background: #ef4444; }
  .dot.sw { background: #a855f7; }
  .chart-scroll { overflow-x: auto; background: #0f172a; border-radius: 8px; padding: 10px; border: 1px solid #334155; margin-bottom: 14px; }
  .chart-toolbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin: 8px 0; }
  .mode-toggle { display: inline-flex; background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 2px; gap: 2px; }
  .mode-btn { background: transparent; color: #94a3b8; border: 0; border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  .mode-btn.active { background: #334155; color: #f8fafc; font-weight: 600; }
  .chart-view { display: none; }
  .chart-view.active { display: block; }
  .flag { display: inline-block; background: #7c2d12; color: #fdba74; border: 1px solid #ea580c; border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 600; margin-left: 4px; }
  .card-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .verdict { display: inline-block; border-radius: 999px; padding: 3px 10px; font-size: 11px; font-weight: 700; letter-spacing: 0.03em; }
  .verdict-green { background: #14532d; color: #86efac; border: 1px solid #22c55e; }
  .verdict-yellow { background: #713f12; color: #fde047; border: 1px solid #eab308; }
  .verdict-red { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
  .verdict-reasons { font-size: 12px; margin-bottom: 10px; }
  .verdict-green-text { color: #86efac; }
  .verdict-yellow-text { color: #fde047; }
  .verdict-red-text { color: #fca5a5; }
  .muted { color: #94a3b8; font-size: 13px; }
  .bar-bg { background: #0f172a; border: 1px solid #334155; border-radius: 6px; height: 10px; overflow: hidden; width: 100%; }
  .bar-fill { height: 100%; border-radius: 6px; }
  .filter-bar { display: flex; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .filter-bar input, .filter-bar select { background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  ul.rec-list { margin: 8px 0; padding-left: 20px; }
  ul.rec-list li { margin-bottom: 6px; font-size: 13px; line-height: 1.45; }
"""

_CHART_JS = """
  document.querySelectorAll('.chart-container').forEach(function (container) {
    container.querySelectorAll('.mode-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var mode = btn.getAttribute('data-mode');
        container.querySelectorAll('.mode-btn').forEach(function (b) {
          b.classList.toggle('active', b === btn);
        });
        container.querySelectorAll('.chart-view').forEach(function (view) {
          view.classList.toggle('active', view.getAttribute('data-view') === mode);
        });
      });
    });
  });
  var filterInput = document.getElementById('session-filter');
  var verdictSelect = document.getElementById('verdict-filter');
  function applySessionFilter() {
    if (!filterInput || !verdictSelect) return;
    var q = filterInput.value.toLowerCase();
    var v = verdictSelect.value;
    document.querySelectorAll('#sessions-table tbody tr').forEach(function (tr) {
      var txt = tr.textContent.toLowerCase();
      var tv = tr.getAttribute('data-verdict') || '';
      var show = (!q || txt.indexOf(q) !== -1) && (!v || tv === v);
      tr.style.display = show ? '' : 'none';
    });
  }
  if (filterInput) filterInput.addEventListener('input', applySessionFilter);
  if (verdictSelect) verdictSelect.addEventListener('change', applySessionFilter);
"""


def render_session_html_report(all_stats: list[ConversationStats], output_path: Path) -> None:
    """Write a self-contained HTML dashboard for 1..N selected conversations."""
    summary_rows = []
    sections = []
    for s in all_stats:
        models_str = ", ".join(f"{m} ({c})" for m, c in s.model_counts.most_common()) or "-"
        v_level, v_label, _ = s.health_verdict()
        verdict_badge = f"<span class='verdict verdict-{v_level}'>{html.escape(v_label)}</span>"
        summary_rows.append(
            f"<tr>"
            f"<td><a href='#conv-{html.escape(s.conv_id)}'><code>{html.escape(s.conv_id[:12])}</code></a></td>"
            f"<td>{html.escape(s.project_name)}</td>"
            f"<td>{verdict_badge}</td>"
            f"<td>{s.requests}</td>"
            f"<td>{s.peak_context_tokens // 1000}k</td>"
            f"<td>{s.cache_hit_pct:.1f}%</td>"
            f"<td>{s.microindex_adoption_pct:.1f}%</td>"
            f"<td>${s.est_cost_usd:.4f}</td>"
            f"<td>{html.escape(models_str)}</td>"
            f"</tr>"
        )
        sections.append(_render_session_card(s))

    doc = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Antigravity Conversation Statistics</title><style>{_BASE_CSS}</style></head><body>"
        f"<h1>Antigravity Conversation Statistics</h1>"
        f"<section class='card'><h2>Comparison Summary</h2>"
        f"<table><thead><tr><th>Conv ID</th><th>Project</th><th>Verdict</th><th>Reqs</th>"
        f"<th>Peak Ctx</th><th>Hit%</th><th>MI%</th><th>Est. USD</th><th>Models</th></tr></thead>"
        f"<tbody>{''.join(summary_rows)}</tbody></table></section>"
        f"{''.join(sections)}<script>{_CHART_JS}</script></body></html>"
    )
    output_path.write_text(doc, encoding="utf-8")


def render_batch_html_report(
    report: BatchAuditReport,
    output_path: Path,
    drilldown_limit: int = 8,
) -> None:
    """Write a unified Fleet Audit + Top-Anomalies Drill-Down HTML dashboard."""
    denom_usd = max(report.total_usd, 1e-9)

    leak_items = [
        ("Output Tokens Cost", report.output_cost_usd, "#f59e0b"),
        ("High-Context Carry (>80k)", report.high_ctx_80k_usd, "#3b82f6"),
        ("Bloat Context Carry (>120k)", report.high_ctx_120k_usd, "#6366f1"),
        ("Idle Cache Resets (>=3m)", report.idle_reset_usd, "#ef4444"),
        ("Model Switch Cache Resets", report.model_switch_usd, "#a855f7"),
        ("Other Cache Resets", report.other_reset_usd, "#ec4899"),
    ]
    leak_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td><b>${usd:.2f}</b></td>"
        f"<td>{usd / denom_usd * 100:.1f}%</td>"
        f"<td style='width:40%'><div class='bar-bg'><div class='bar-fill' style='width:{min(100.0, usd / denom_usd * 100):.1f}%;background:{color}'></div></div></td></tr>"
        for name, usd, color in leak_items
    )

    model_rows = "".join(
        f"<tr><td><code>{html.escape(m.model)}</code></td><td>{m.sessions}</td><td>{m.steps}</td>"
        f"<td>{m.avg_ctx // 1000}k</td><td>{m.cache_hit_pct:.1f}%</td>"
        f"<td><b>${m.total_usd:.2f}</b></td><td>{m.total_usd / denom_usd * 100:.1f}%</td></tr>"
        for m in report.by_model
    )

    project_rows = "".join(
        f"<tr><td><b>{html.escape(p.project)}</b></td><td>{p.sessions}</td><td>{p.steps}</td>"
        f"<td>{p.avg_peak_ctx // 1000}k</td><td>{p.cache_hit_pct:.1f}%</td>"
        f"<td>{p.mi_adoption_pct:.1f}%</td><td>${p.avg_usd_per_session:.3f}</td>"
        f"<td><b>${p.total_usd:.2f}</b></td></tr>"
        for p in report.by_project
    )

    ext_rows = "".join(
        f"<tr><td><code>{html.escape(ext)}</code></td>"
        f"<td>{'Indexed' if ext in INDEXED_CODE_EXTENSIONS else '<span class=flag>Unindexed</span>'}</td>"
        f"<td>{cnt}</td></tr>"
        for ext, cnt in report.full_read_ext_counts.most_common(10)
    )

    workflow_li = "".join(f"<li>{html.escape(x)}</li>" for x in report.workflow_fixes)
    indexer_li = "".join(f"<li>{html.escape(x)}</li>" for x in report.indexer_opportunities)

    sorted_audits: list[SessionAudit] = sorted(report.sessions, key=lambda a: a.est_cost_usd, reverse=True)
    session_rows = "".join(
        f"<tr data-verdict='{a.verdict_level}'>"
        f"<td><a href='#conv-{html.escape(a.stats.conv_id)}'><code>{html.escape(a.stats.conv_id[:12])}</code></a></td>"
        f"<td>{html.escape(a.stats.project_name)}</td>"
        f"<td><span class='verdict verdict-{a.verdict_level}'>{html.escape(a.verdict_label)}</span></td>"
        f"<td>{a.stats.requests}</td>"
        f"<td>{a.stats.peak_context_tokens // 1000}k</td>"
        f"<td>{a.stats.cache_hit_pct:.1f}%</td>"
        f"<td>{a.stats.microindex_adoption_pct:.1f}%</td>"
        f"<td><b>${a.est_cost_usd:.3f}</b></td>"
        f"<td>{html.escape(', '.join(a.flags) or 'OK')}</td>"
        f"</tr>"
        for a in sorted_audits
    )

    drilldown_cards = "".join(_render_session_card(a.stats) for a in sorted_audits[:drilldown_limit])

    hi = report.high_mi_cohort
    lo = report.low_mi_cohort
    ab_html = (
        f"<table><thead><tr><th>Cohort (discovery &ge; 4)</th><th>Sessions</th><th>Avg USD/Session</th>"
        f"<th>Avg USD/Step</th><th>Avg Peak Ctx</th><th>Avg &Delta; Total In</th></tr></thead><tbody>"
        f"<tr><td><b>{html.escape(hi.label)}</b></td><td>{hi.sessions}</td><td>${hi.avg_usd_per_session:.3f}</td>"
        f"<td>${hi.avg_usd_per_step:.4f}</td><td>{hi.avg_peak_ctx // 1000}k</td><td>+{fmt_int(hi.avg_net_delta)}</td></tr>"
        f"<tr><td><b>{html.escape(lo.label)}</b></td><td>{lo.sessions}</td><td>${lo.avg_usd_per_session:.3f}</td>"
        f"<td>${lo.avg_usd_per_step:.4f}</td><td>{lo.avg_peak_ctx // 1000}k</td><td>+{fmt_int(lo.avg_net_delta)}</td></tr>"
        f"</tbody></table>"
    )

    doc = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Antigravity Fleet Audit</title><style>{_BASE_CSS}</style></head><body>"
        f"<h1>Antigravity Fleet Audit &amp; MicroIndex Telemetry</h1>"
        f"<section class='card'>"
        f"<div class='kpis'>"
        f"<div><span>Analyzed Chats</span><b>{len(report.sessions)}</b></div>"
        f"<div><span>Skipped Legacy</span><b>{len(report.skipped_no_telemetry)}</b></div>"
        f"<div><span>Total Requests</span><b>{fmt_int(report.total_requests)}</b></div>"
        f"<div><span>Est. Total Spend</span><b>${report.total_usd:.2f}</b></div>"
        f"<div><span>Fleet Cache Hit</span><b>{report.cache_hit_pct:.1f}%</b></div>"
        f"<div><span>Reset Waste</span><b>${report.total_reset_waste_usd:.2f}</b></div>"
        f"<div><span>&gt;80k Context Spend</span><b>${report.high_ctx_80k_usd:.2f}</b></div>"
        f"</div>"
        f"<h2>Cost Leak Attribution</h2>"
        f"<table><thead><tr><th>Leak Driver</th><th>Est. USD</th><th>Share of Spend</th><th>Distribution</th></tr></thead>"
        f"<tbody>{leak_rows}</tbody></table>"
        f"</section>"
        f"<div class='grid-2'>"
        f"<section class='card'><h2>Actionable Workflow Fixes</h2><ul class='rec-list'>{workflow_li}</ul></section>"
        f"<section class='card'><h2>MicroIndex Evolution Signals</h2><ul class='rec-list'>{indexer_li}</ul></section>"
        f"</div>"
        f"<div class='grid-2'>"
        f"<section class='card'><h2>Spend by Model</h2>"
        f"<table><thead><tr><th>Model</th><th>Chats</th><th>Steps</th><th>Avg Ctx</th><th>Hit%</th><th>USD</th><th>Share</th></tr></thead>"
        f"<tbody>{model_rows}</tbody></table></section>"
        f"<section class='card'><h2>Spend &amp; MI Adoption by Project</h2>"
        f"<table><thead><tr><th>Project</th><th>Chats</th><th>Steps</th><th>Avg Peak</th><th>Hit%</th><th>MI%</th><th>Avg/Chat</th><th>USD</th></tr></thead>"
        f"<tbody>{project_rows}</tbody></table></section>"
        f"</div>"
        f"<div class='grid-2'>"
        f"<section class='card'><h2>Observational A/B: MicroIndex Adoption</h2>{ab_html}</section>"
        f"<section class='card'><h2>Top Full-Read Extensions</h2>"
        f"<table><thead><tr><th>Extension</th><th>Indexer Status</th><th>Full Reads</th></tr></thead>"
        f"<tbody>{ext_rows or '<tr><td colspan=3 class=muted>None</td></tr>'}</tbody></table></section>"
        f"</div>"
        f"<section class='card'><h2>All Analyzed Sessions ({len(sorted_audits)})</h2>"
        f"<div class='filter-bar'>"
        f"<input id='session-filter' type='search' placeholder='Filter by conv ID, project, or flag...'>"
        f"<select id='verdict-filter'><option value=''>All Verdicts</option>"
        f"<option value='red'>CLOSE CHAT NOW</option><option value='yellow'>WRAP UP SOON</option>"
        f"<option value='green'>HEALTHY</option></select></div>"
        f"<table id='sessions-table'><thead><tr><th>Conv ID</th><th>Project</th><th>Verdict</th><th>Reqs</th>"
        f"<th>Peak Ctx</th><th>Hit%</th><th>MI%</th><th>USD</th><th>Flags</th></tr></thead>"
        f"<tbody>{session_rows}</tbody></table></section>"
        f"<h2>Top {min(drilldown_limit, len(sorted_audits))} Most Expensive Sessions (Drill-Down)</h2>"
        f"{drilldown_cards}"
        f"<script>{_CHART_JS}</script></body></html>"
    )
    output_path.write_text(doc, encoding="utf-8")
