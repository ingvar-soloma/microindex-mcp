"""Cost-leak attribution, agent behavior metrics, and fleet-wide aggregation."""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .parser import (
    BLIND_SEARCH_TOOL_NAMES,
    EDIT_TOOL_NAMES,
    INDEXED_CODE_EXTENSIONS,
    READ_TOOL_NAMES,
    ConversationStats,
    ToolInvocation,
)
from .pricing import estimate_step_cost_usd, get_model_pricing, is_known_model, normalize_model_name


@dataclass
class SessionAudit:
    """Computed leak and behavior metrics for a single conversation."""

    stats: ConversationStats
    verdict_level: str
    verdict_label: str
    verdict_reasons: list[str]
    flags: list[str]
    est_cost_usd: float
    output_cost_usd: float
    high_ctx_80k_usd: float
    high_ctx_120k_usd: float
    idle_reset_usd: float
    model_switch_usd: float
    other_reset_usd: float
    cache_resets: int
    model_switches: int
    multi_edit_steps: int
    mi_search_calls: int
    mi_chunk_calls: int
    mi_update_calls: int
    sliced_reads: int
    full_reads_indexed: int
    full_reads_non_indexed: int
    shell_search_calls: int
    blind_search_calls: int
    mi_fallback_count: int
    mi_fallback_rate_pct: float
    avg_net_delta_per_tool_step: float
    unpriced_models: set[str] = field(default_factory=set)

    @property
    def total_reset_waste_usd(self) -> float:
        return self.idle_reset_usd + self.model_switch_usd + self.other_reset_usd


@dataclass
class ModelAggregate:
    model: str
    sessions: int = 0
    steps: int = 0
    uncached_in: int = 0
    cache_read: int = 0
    output_tok: int = 0
    total_usd: float = 0.0
    ctx_sum: int = 0

    @property
    def cache_hit_pct(self) -> float:
        tot = self.uncached_in + self.cache_read
        return (self.cache_read / tot * 100.0) if tot else 0.0

    @property
    def avg_ctx(self) -> int:
        return round(self.ctx_sum / self.steps) if self.steps else 0


@dataclass
class ProjectAggregate:
    project: str
    sessions: int = 0
    steps: int = 0
    total_usd: float = 0.0
    peak_ctx_sum: int = 0
    uncached_in: int = 0
    cache_read: int = 0
    mi_discovery: int = 0
    blind_discovery: int = 0

    @property
    def avg_usd_per_session(self) -> float:
        return self.total_usd / self.sessions if self.sessions else 0.0

    @property
    def avg_peak_ctx(self) -> int:
        return round(self.peak_ctx_sum / self.sessions) if self.sessions else 0

    @property
    def cache_hit_pct(self) -> float:
        tot = self.uncached_in + self.cache_read
        return (self.cache_read / tot * 100.0) if tot else 0.0

    @property
    def mi_adoption_pct(self) -> float:
        denom = self.mi_discovery + self.blind_discovery
        return (self.mi_discovery / denom * 100.0) if denom else 0.0


@dataclass
class CohortSummary:
    label: str
    sessions: int = 0
    total_usd: float = 0.0
    total_steps: int = 0
    peak_ctx_sum: int = 0
    avg_delta_sum: float = 0.0

    @property
    def avg_usd_per_session(self) -> float:
        return self.total_usd / self.sessions if self.sessions else 0.0

    @property
    def avg_usd_per_step(self) -> float:
        return self.total_usd / self.total_steps if self.total_steps else 0.0

    @property
    def avg_peak_ctx(self) -> int:
        return round(self.peak_ctx_sum / self.sessions) if self.sessions else 0

    @property
    def avg_net_delta(self) -> int:
        return round(self.avg_delta_sum / self.sessions) if self.sessions else 0


@dataclass
class BatchAuditReport:
    """Fleet-wide summary across all analyzed conversations."""

    sessions: list[SessionAudit]
    skipped_no_telemetry: list[ConversationStats]
    total_usd: float
    total_eff_units: float
    total_requests: int
    total_uncached_in: int
    total_cache_read: int
    total_output_tok: int
    output_cost_usd: float
    high_ctx_80k_usd: float
    high_ctx_120k_usd: float
    idle_reset_usd: float
    model_switch_usd: float
    other_reset_usd: float
    flag_counts: Counter[str]
    by_model: list[ModelAggregate]
    by_project: list[ProjectAggregate]
    high_mi_cohort: CohortSummary
    low_mi_cohort: CohortSummary
    full_read_ext_counts: Counter[str]
    full_read_file_counts: Counter[str]
    tool_response_tok_by_name: Counter[str]
    unpriced_models: set[str]
    workflow_fixes: list[str]
    indexer_opportunities: list[str]

    @property
    def cache_hit_pct(self) -> float:
        tot = self.total_uncached_in + self.total_cache_read
        return (self.total_cache_read / tot * 100.0) if tot else 0.0

    @property
    def total_reset_waste_usd(self) -> float:
        return self.idle_reset_usd + self.model_switch_usd + self.other_reset_usd


def audit_session(stats: ConversationStats) -> SessionAudit:
    """Compute leak attribution and behavioral metrics for one conversation."""
    level, label, reasons = stats.health_verdict()

    output_cost_usd = 0.0
    high_ctx_80k_usd = 0.0
    high_ctx_120k_usd = 0.0
    unpriced: set[str] = set()

    for st in stats.steps:
        if not st.has_token_data:
            continue
        if st.model != "unknown" and not is_known_model(st.model):
            unpriced.add(normalize_model_name(st.model) or st.model)
        on_date = st._ts.date() if st._ts else None
        _, out_rate = get_model_pricing(st.model, on_date=on_date, prompt_tokens=st.total_input_tokens)
        output_cost_usd += (st.output_tokens * out_rate) / 1_000_000.0
        if st.total_input_tokens > 80_000:
            high_ctx_80k_usd += st.est_cost_usd
        if st.total_input_tokens > 120_000:
            high_ctx_120k_usd += st.est_cost_usd

    idle_reset_usd = 0.0
    model_switch_usd = 0.0
    other_reset_usd = 0.0
    cache_resets = 0
    model_switches = 0
    for st, nxt, wasted in stats.cache_reset_events():
        flag = st.next_step_cache_flag
        if "MODEL SWITCH" in flag:
            model_switches += 1
            model_switch_usd += wasted
        elif "IDLE CACHE RESET" in flag:
            cache_resets += 1
            idle_reset_usd += wasted
        else:
            cache_resets += 1
            other_reset_usd += wasted

    multi_edit_steps = sum(
        1
        for st in stats.steps
        if sum(1 for t in st.tool_names if t in EDIT_TOOL_NAMES) >= 4
    )

    mi_search = 0
    mi_chunk = 0
    mi_update = 0
    sliced_reads = 0
    full_indexed = 0
    full_non_indexed = 0
    shell_search = 0
    blind_search = 0

    for inv in stats.invocations:
        if inv.is_microindex_discovery:
            if inv.resolved_name.endswith("/get_code_chunk"):
                mi_chunk += 1
            else:
                mi_search += 1
        elif inv.is_microindex_other:
            mi_update += 1
        elif inv.raw_name in READ_TOOL_NAMES:
            if inv.read_kind == "sliced":
                sliced_reads += 1
            elif inv.file_ext in INDEXED_CODE_EXTENSIONS:
                full_indexed += 1
            else:
                full_non_indexed += 1
        elif inv.is_shell_search:
            shell_search += 1
        elif inv.raw_name in BLIND_SEARCH_TOOL_NAMES:
            blind_search += 1

    # Fallback rate: search_code followed within 1-2 steps by blind full code read or grep/rg
    mi_fallback_count = 0
    for idx, st in enumerate(stats.steps):
        has_mi_search = any(
            inv.is_microindex_discovery and not inv.resolved_name.endswith("/get_code_chunk")
            for inv in st.invocations
        )
        if not has_mi_search:
            continue
        window = stats.steps[idx + 1 : idx + 3]
        fell_back = any(
            (inv.raw_name in READ_TOOL_NAMES and inv.read_kind == "full" and inv.file_ext in INDEXED_CODE_EXTENSIONS)
            or inv.raw_name in BLIND_SEARCH_TOOL_NAMES
            or inv.is_shell_search
            for w_st in window
            for inv in w_st.invocations
        )
        if fell_back:
            mi_fallback_count += 1

    fallback_rate = (mi_fallback_count / mi_search * 100.0) if mi_search else 0.0

    deltas = [
        st.next_step_net_context_added
        for st in stats.steps
        if st.tool_names and st.next_step_net_context_added > 0
    ]
    avg_delta = (sum(deltas) / len(deltas)) if deltas else 0.0

    flags: list[str] = []
    if stats.has_telemetry:
        if stats.peak_context_tokens > 120_000:
            flags.append(f"HIGH_PEAK_CTX({stats.peak_context_tokens // 1000}k)")
        if stats.requests > 60:
            flags.append(f"LONG_SESSION({stats.requests} reqs)")
        if (cache_resets + model_switches) >= 2:
            flags.append(f"CACHE_RESETS({cache_resets + model_switches})")
        if (stats.mi_discovery_calls + stats.blind_discovery_calls) >= 4 and stats.microindex_adoption_pct < 35.0:
            flags.append(f"LOW_MI_ADOPTION({stats.microindex_adoption_pct:.0f}%)")
        if multi_edit_steps >= 2:
            flags.append(f"MULTI_EDIT_BURSTS({multi_edit_steps})")

    return SessionAudit(
        stats=stats,
        verdict_level=level,
        verdict_label=label,
        verdict_reasons=reasons,
        flags=flags,
        est_cost_usd=stats.est_cost_usd,
        output_cost_usd=output_cost_usd,
        high_ctx_80k_usd=high_ctx_80k_usd,
        high_ctx_120k_usd=high_ctx_120k_usd,
        idle_reset_usd=idle_reset_usd,
        model_switch_usd=model_switch_usd,
        other_reset_usd=other_reset_usd,
        cache_resets=cache_resets,
        model_switches=model_switches,
        multi_edit_steps=multi_edit_steps,
        mi_search_calls=mi_search,
        mi_chunk_calls=mi_chunk,
        mi_update_calls=mi_update,
        sliced_reads=sliced_reads,
        full_reads_indexed=full_indexed,
        full_reads_non_indexed=full_non_indexed,
        shell_search_calls=shell_search,
        blind_search_calls=blind_search,
        mi_fallback_count=mi_fallback_count,
        mi_fallback_rate_pct=fallback_rate,
        avg_net_delta_per_tool_step=avg_delta,
        unpriced_models=unpriced,
    )


def _build_recommendations(
    audits: list[SessionAudit],
    total_usd: float,
    output_usd: float,
    high_ctx_80k_usd: float,
    reset_waste_usd: float,
    flag_counts: Counter[str],
    ext_counts: Counter[str],
    tool_resp_tok: Counter[str],
) -> tuple[list[str], list[str]]:
    workflow: list[str] = []
    indexer: list[str] = []
    n = max(1, len(audits))
    denom_usd = max(total_usd, 1e-9)

    if high_ctx_80k_usd / denom_usd >= 0.25 or flag_counts["HIGH_PEAK_CTX"] >= max(2, n // 4):
        workflow.append(
            f"Hard-cap sessions at ~80k context / 45 reqs: {high_ctx_80k_usd / denom_usd * 100:.1f}% of spend "
            f"(${high_ctx_80k_usd:.2f}) occurs above 80k tokens ({flag_counts['HIGH_PEAK_CTX']}/{n} sessions > 120k)."
        )
    if reset_waste_usd / denom_usd >= 0.08 or flag_counts["CACHE_RESETS"] >= max(2, n // 5):
        workflow.append(
            f"Avoid mid-session idle pauses (>=3m) and model switches: ${reset_waste_usd:.2f} "
            f"({reset_waste_usd / denom_usd * 100:.1f}%) burned on re-processing uncached history."
        )
    if output_usd / denom_usd >= 0.35:
        workflow.append(
            f"Output tokens account for {output_usd / denom_usd * 100:.1f}% (${output_usd:.2f}) of spend: "
            "use targeted edits and concise reasoning for routine tasks."
        )
    if tool_resp_tok.get("run_command", 0) > 20_000:
        workflow.append(
            f"run_command responses added ~{tool_resp_tok['run_command']:,} est. tokens: "
            "pipe verbose CLI output through head/tail or quiet flags."
        )

    non_idx_exts = [(ext, cnt) for ext, cnt in ext_counts.most_common() if ext not in INDEXED_CODE_EXTENSIONS]
    if non_idx_exts:
        top_ext_str = ", ".join(f"{ext} ({cnt}x)" for ext, cnt in non_idx_exts[:4])
        indexer.append(
            f"Unindexed full-file reads dominated by: {top_ext_str} — evaluate adding lightweight "
            "chunking/indexing or config-section extraction for these formats."
        )

    total_mi_search = sum(a.mi_search_calls for a in audits)
    total_fallback = sum(a.mi_fallback_count for a in audits)
    if total_mi_search >= 5 and (total_fallback / total_mi_search) >= 0.20:
        indexer.append(
            f"MicroIndex -> blind read/grep fallback rate is {total_fallback / total_mi_search * 100:.1f}% "
            f"({total_fallback}/{total_mi_search} searches): inspect missed queries to improve symbol/hybrid ranking."
        )

    total_full_idx = sum(a.full_reads_indexed for a in audits)
    if total_full_idx >= 10:
        indexer.append(
            f"Agents still performed {total_full_idx} full-file reads on already-indexed code extensions — "
            "strengthen AGENT_RULES / get_code_chunk adoption or return fuller class/method signatures."
        )

    if not workflow:
        workflow.append("Session hygiene looks healthy across inspected transcripts.")
    if not indexer:
        indexer.append("No major MicroIndex coverage gaps detected in inspected transcripts.")
    return workflow, indexer


def aggregate_batch(all_stats: list[ConversationStats]) -> BatchAuditReport:
    """Aggregate metrics across a fleet of parsed conversations."""
    audits: list[SessionAudit] = []
    skipped: list[ConversationStats] = []

    for st in all_stats:
        if not st.has_telemetry:
            skipped.append(st)
            continue
        audits.append(audit_session(st))

    flag_counts: Counter[str] = Counter()
    model_map: dict[str, ModelAggregate] = {}
    project_map: dict[str, ProjectAggregate] = {}
    full_ext_counts: Counter[str] = Counter()
    full_file_counts: Counter[str] = Counter()
    tool_resp_tok: Counter[str] = Counter()
    unpriced: set[str] = set()

    high_mi = CohortSummary(label="High MI (>=50%)")
    low_mi = CohortSummary(label="Low MI (<35%)")

    for a in audits:
        s = a.stats
        unpriced.update(a.unpriced_models)
        for fl in a.flags:
            flag_counts[fl.split("(")[0]] += 1

        # Project aggregate
        proj = project_map.setdefault(s.project_name, ProjectAggregate(project=s.project_name))
        proj.sessions += 1
        proj.steps += s.requests
        proj.total_usd += a.est_cost_usd
        proj.peak_ctx_sum += s.peak_context_tokens
        proj.uncached_in += s.uncached_input_tokens
        proj.cache_read += s.cache_read_tokens
        proj.mi_discovery += s.mi_discovery_calls
        proj.blind_discovery += s.blind_discovery_calls

        # Model aggregate (per-step attribution, session count once per model)
        seen_models_in_session: set[str] = set()
        for step in s.steps:
            if not step.has_token_data:
                continue
            m_norm = normalize_model_name(step.model) or "unknown"
            m_agg = model_map.setdefault(m_norm, ModelAggregate(model=m_norm))
            if m_norm not in seen_models_in_session:
                m_agg.sessions += 1
                seen_models_in_session.add(m_norm)
            m_agg.steps += 1
            m_agg.uncached_in += step.uncached_input_tokens
            m_agg.cache_read += step.cache_read_tokens
            m_agg.output_tok += step.output_tokens
            m_agg.total_usd += step.est_cost_usd
            m_agg.ctx_sum += step.total_input_tokens

        # Cohort A/B (only sessions with meaningful code discovery)
        disc_total = s.mi_discovery_calls + s.blind_discovery_calls
        if disc_total >= 4:
            cohort = high_mi if s.microindex_adoption_pct >= 50.0 else (low_mi if s.microindex_adoption_pct < 35.0 else None)
            if cohort is not None:
                cohort.sessions += 1
                cohort.total_usd += a.est_cost_usd
                cohort.total_steps += s.requests
                cohort.peak_ctx_sum += s.peak_context_tokens
                cohort.avg_delta_sum += a.avg_net_delta_per_tool_step

        # Full-file reads & tool response bloat
        for inv in s.invocations:
            if inv.raw_name in READ_TOOL_NAMES and inv.read_kind == "full":
                if inv.file_ext:
                    full_ext_counts[inv.file_ext] += 1
                if inv.file_path:
                    full_file_counts[inv.file_path] += 1
            if inv.response_chars > 0:
                tool_resp_tok[inv.resolved_name] += inv.est_response_tokens

    total_usd = sum(a.est_cost_usd for a in audits)
    total_eff = sum(a.stats.effective_cost_tokens for a in audits)
    total_reqs = sum(a.stats.requests for a in audits)
    total_uncached = sum(a.stats.uncached_input_tokens for a in audits)
    total_cache = sum(a.stats.cache_read_tokens for a in audits)
    total_out = sum(a.stats.output_tokens for a in audits)
    output_usd = sum(a.output_cost_usd for a in audits)
    high_ctx_80k = sum(a.high_ctx_80k_usd for a in audits)
    high_ctx_120k = sum(a.high_ctx_120k_usd for a in audits)
    idle_usd = sum(a.idle_reset_usd for a in audits)
    switch_usd = sum(a.model_switch_usd for a in audits)
    other_reset_usd = sum(a.other_reset_usd for a in audits)

    workflow_fixes, indexer_opps = _build_recommendations(
        audits=audits,
        total_usd=total_usd,
        output_usd=output_usd,
        high_ctx_80k_usd=high_ctx_80k,
        reset_waste_usd=idle_usd + switch_usd + other_reset_usd,
        flag_counts=flag_counts,
        ext_counts=full_ext_counts,
        tool_resp_tok=tool_resp_tok,
    )

    return BatchAuditReport(
        sessions=audits,
        skipped_no_telemetry=skipped,
        total_usd=total_usd,
        total_eff_units=float(total_eff),
        total_requests=total_reqs,
        total_uncached_in=total_uncached,
        total_cache_read=total_cache,
        total_output_tok=total_out,
        output_cost_usd=output_usd,
        high_ctx_80k_usd=high_ctx_80k,
        high_ctx_120k_usd=high_ctx_120k,
        idle_reset_usd=idle_usd,
        model_switch_usd=switch_usd,
        other_reset_usd=other_reset_usd,
        flag_counts=flag_counts,
        by_model=sorted(model_map.values(), key=lambda m: m.total_usd, reverse=True),
        by_project=sorted(project_map.values(), key=lambda p: p.total_usd, reverse=True),
        high_mi_cohort=high_mi,
        low_mi_cohort=low_mi,
        full_read_ext_counts=full_ext_counts,
        full_read_file_counts=full_file_counts,
        tool_response_tok_by_name=tool_resp_tok,
        unpriced_models=unpriced,
        workflow_fixes=workflow_fixes,
        indexer_opportunities=indexer_opps,
    )


@dataclass
class ActiveCheckResult:
    """Result of the hard threshold check for an active conversation."""

    exit_code: int
    label: str
    advice: str
    reasons: list[str]
    current_context_tokens: int
    model: str
    next_10_reqs_est_usd: float


def check_active_threshold(stats: ConversationStats) -> ActiveCheckResult:
    """Evaluate hard context/request thresholds (0=OK, 2=WARN, 3=CLOSE CHAT NOW) + next-10-req cost."""
    peak = stats.peak_context_tokens
    reqs = stats.requests

    reasons: list[str] = []
    if peak >= 80_000:
        reasons.append(f"Peak context {peak // 1000}k >= 80k")
    elif peak >= 65_000:
        reasons.append(f"Peak context {peak // 1000}k >= 65k")

    if reqs >= 45:
        reasons.append(f"{reqs} reqs >= 45")
    elif reqs >= 35:
        reasons.append(f"{reqs} reqs >= 35")

    if peak >= 80_000 or reqs >= 45:
        exit_code = 3
        label = "CLOSE CHAT NOW"
        advice = "Context/request limit reached. Run 'make ag-handoff' and open a fresh chat now."
    elif peak >= 65_000 or reqs >= 35:
        exit_code = 2
        label = "WARN"
        advice = "Approaching limit. Wrap up current sub-task and run 'make ag-handoff'."
    else:
        exit_code = 0
        label = "OK"
        advice = "Within optimal context & request limits."
        if not reasons:
            reasons.append("Context < 65k and requests < 35")

    tok_steps = [st for st in stats.steps if st.has_token_data]
    if tok_steps:
        last_st = tok_steps[-1]
        current_ctx = last_st.total_input_tokens
        model = normalize_model_name(last_st.model) or last_st.model
        on_date = last_st._ts.date() if last_st._ts else None
        est_out = round(stats.output_tokens / max(1, reqs))
        est_uncached = (
            last_st.uncached_input_tokens
            if last_st.cache_read_tokens > 0
            else min(last_st.uncached_input_tokens, 2000)
        )
        per_req_usd = estimate_step_cost_usd(
            last_st.model,
            uncached_input_tokens=est_uncached,
            cache_read_tokens=current_ctx,
            output_tokens=est_out,
            on_date=on_date,
        )
        next_10_usd = per_req_usd * 10
    else:
        current_ctx = peak
        model = next(iter(stats.model_counts), "unknown")
        next_10_usd = 0.0

    return ActiveCheckResult(
        exit_code=exit_code,
        label=label,
        advice=advice,
        reasons=reasons,
        current_context_tokens=current_ctx,
        model=model,
        next_10_reqs_est_usd=next_10_usd,
    )


def compute_rule_regression_metrics(report: BatchAuditReport) -> dict[str, float]:
    """Compute the 4 AGENT_RULES regression metrics from a BatchAuditReport."""
    n = len(report.sessions)
    if n == 0:
        return {
            "sessions": 0.0,
            "mi_adoption_pct": 0.0,
            "mi_chunk_calls_pct": 0.0,
            "full_reads_indexed_per_session": 0.0,
            "high_ctx_80k_share_pct": 0.0,
        }
    mi_adoption = sum(a.stats.microindex_adoption_pct for a in report.sessions) / n
    mi_chunk_sessions = sum(1 for a in report.sessions if a.mi_chunk_calls > 0)
    full_reads_idx = sum(a.full_reads_indexed for a in report.sessions) / n
    high_ctx_share = (report.high_ctx_80k_usd / report.total_usd * 100.0) if report.total_usd > 0 else 0.0
    return {
        "sessions": float(n),
        "mi_adoption_pct": mi_adoption,
        "mi_chunk_calls_pct": mi_chunk_sessions / n * 100.0,
        "full_reads_indexed_per_session": full_reads_idx,
        "high_ctx_80k_share_pct": high_ctx_share,
    }


def colorize(text: str, code: str) -> str:
    """Wrap text in ANSI escape codes when stdout is a TTY and NO_COLOR is unset."""
    if os.getenv("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def status_color_code(status: str | int) -> str:
    """Return ANSI color code for health levels, exit codes, or regression statuses."""
    s = str(status).upper()
    if s in ("0", "GREEN", "OK", "HEALTHY", "IMPROVED"):
        return "1;32"
    if s in ("2", "YELLOW", "WARN", "WRAP UP SOON"):
        return "1;33"
    if s in ("3", "RED", "CLOSE CHAT NOW", "REGRESSED"):
        return "1;31"
    return "0"


def compute_rule_regression_metrics_from_json(payload: dict) -> dict[str, float]:
    """Compute the 4 AGENT_RULES regression metrics from an exported chats.audit.json dict."""
    sessions = payload.get("sessions") or []
    summary = payload.get("summary") or {}
    n = len(sessions)
    if n == 0:
        return {
            "sessions": 0.0,
            "mi_adoption_pct": 0.0,
            "mi_chunk_calls_pct": 0.0,
            "full_reads_indexed_per_session": 0.0,
            "high_ctx_80k_share_pct": 0.0,
        }
    mi_adoption = sum(float(s.get("mi_adoption_pct", 0.0)) for s in sessions) / n
    mi_chunk_sessions = sum(1 for s in sessions if int(s.get("mi_chunk_calls", 0)) > 0)
    full_reads_idx = sum(int(s.get("full_reads_indexed", 0)) for s in sessions) / n
    total_usd = float(summary.get("total_usd") or sum(float(s.get("est_cost_usd", 0.0)) for s in sessions))
    high_80k_usd = float(summary.get("high_ctx_80k_usd") or sum(float(s.get("high_ctx_80k_usd", 0.0)) for s in sessions))
    high_ctx_share = (high_80k_usd / total_usd * 100.0) if total_usd > 0 else 0.0
    return {
        "sessions": float(n),
        "mi_adoption_pct": mi_adoption,
        "mi_chunk_calls_pct": mi_chunk_sessions / n * 100.0,
        "full_reads_indexed_per_session": full_reads_idx,
        "high_ctx_80k_share_pct": high_ctx_share,
    }


def colorize(text: str, code: str) -> str:
    """Wrap text in ANSI escape codes when stdout is a TTY and NO_COLOR is unset."""
    if os.getenv("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def status_color_code(status: str | int) -> str:
    """Return ANSI color code for health levels, exit codes, or regression statuses."""
    s = str(status).upper()
    if s in ("0", "GREEN", "OK", "HEALTHY", "IMPROVED"):
        return "1;32"
    if s in ("2", "YELLOW", "WARN", "WRAP UP SOON"):
        return "1;33"
    if s in ("3", "RED", "CLOSE CHAT NOW", "REGRESSED"):
        return "1;31"
    return "0"
