"""Parse Antigravity transcript.jsonl / transcript_full.jsonl into structured metrics."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .pricing import CACHE_READ_MULTIPLIER, OUTPUT_WEIGHT_MULTIPLIER, estimate_step_cost_usd, get_model_pricing

BRAIN_DIR = Path.home() / ".gemini" / "antigravity" / "brain"

INDEXED_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".php",
        ".phtml",
        ".vue",
    }
)

EDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {"edit_file", "replace_file_content", "multi_replace_file_content"}
)
READ_TOOL_NAMES: frozenset[str] = frozenset({"read_file", "view_file"})
BLIND_SEARCH_TOOL_NAMES: frozenset[str] = frozenset(
    {"grep_search", "find_by_name", "list_dir", "list_directory"}
)
MICROINDEX_DISCOVERY_TOOLS: frozenset[str] = frozenset({"search_code", "get_code_chunk"})

_SHELL_SEARCH_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:rg|ripgrep|grep|egrep|fgrep|ag|find|cat|head|tail|sed)\b"
)
_WORKSPACE_LINE_RE = re.compile(
    r"(?:Active Workspaces:\s*\n-\s*|Command Working Directory:\s*)([^\n]+)"
)
_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_META_BLOCK_RE = re.compile(r"<ADDITIONAL_METADATA>\s*(.*?)\s*</ADDITIONAL_METADATA>", re.DOTALL)
_ABS_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^\s\"'<>`\])},;]+")
_CONTAINER_DIRS: frozenset[str] = frozenset(
    {
        "phpstormprojects",
        "projects",
        "workspace",
        "workspaces",
        "repos",
        "code",
        "dev",
        "src",
        "документи",
        "documents",
        "desktop",
        "work",
    }
)
_BARE_FILE_EXTS: frozenset[str] = frozenset(
    {
        ".md",
        ".json",
        ".py",
        ".php",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".vue",
        ".yml",
        ".yaml",
        ".xml",
        ".txt",
        ".sh",
        ".env",
        ".toml",
        ".png",
        ".jpg",
        ".log",
    }
)


def parse_iso_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a datetime object."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _unwrap_json_value(val: Any) -> Any:
    """Unwrap double-encoded JSON strings commonly found in Antigravity tool args."""
    if isinstance(val, str):
        stripped = val.strip()
        if (stripped.startswith('"') and stripped.endswith('"')) or (
            stripped.startswith("{") and stripped.endswith("}")
        ) or (stripped.startswith("[") and stripped.endswith("]")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return val
    return val


def _unwrap_str(val: Any) -> str:
    unwrapped = _unwrap_json_value(val)
    if unwrapped is None:
        return ""
    return str(unwrapped).strip()


def _get_ci(d: dict[str, Any], *keys: str) -> Any:
    """Lookup keys in dict, falling back to case-insensitive match."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    lower_map = {str(k).lower(): v for k, v in d.items() if v is not None}
    for k in keys:
        lk = k.lower()
        if lk in lower_map:
            return lower_map[lk]
    return None


def _extract_args_dict(call: dict[str, Any]) -> dict[str, Any]:
    raw_args = _get_ci(call, "arguments", "args", "input") or {}
    unwrapped = _unwrap_json_value(raw_args)
    if isinstance(unwrapped, dict):
        return unwrapped
    if isinstance(unwrapped, str):
        return {"raw": unwrapped}
    return {}


def _file_extension(file_path: str) -> str:
    if not file_path:
        return ""
    p = Path(file_path)
    if p.suffix:
        return p.suffix.lower()
    return p.name


@dataclass
class ToolInvocation:
    """Normalized record of a single tool call and its response footprint."""

    step_index: int
    raw_name: str
    resolved_name: str
    target_preview: str = ""
    file_path: str = ""
    project_dir: str = ""
    file_ext: str = ""
    read_kind: str = ""  # "sliced", "full", or ""
    is_microindex_discovery: bool = False
    is_microindex_other: bool = False
    is_shell_search: bool = False
    response_chars: int = 0
    response_truncated: bool = False

    @property
    def est_response_tokens(self) -> int:
        return self.response_chars // 4


@dataclass
class StepMetric:
    """Metrics for a single PLANNER_RESPONSE LLM call."""

    step_index: int
    created_at: str
    model: str
    uncached_input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    has_token_data: bool = True
    tool_names: list[str] = field(default_factory=list)
    invocations: list[ToolInvocation] = field(default_factory=list)
    delta_seconds: float | None = None
    next_step_uncached_added: int = 0
    next_step_net_context_added: int = 0
    next_step_cache_flag: str = ""
    _ts: datetime | None = field(default=None, repr=False)

    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens

    @property
    def effective_cost_tokens(self) -> int:
        return round(
            self.cache_read_tokens * CACHE_READ_MULTIPLIER
            + self.uncached_input_tokens
            + self.output_tokens * OUTPUT_WEIGHT_MULTIPLIER
        )

    @property
    def est_cost_usd(self) -> float:
        if not self.has_token_data:
            return 0.0
        on_date = self._ts.date() if self._ts else None
        return estimate_step_cost_usd(
            self.model,
            self.uncached_input_tokens,
            self.cache_read_tokens,
            self.output_tokens,
            on_date=on_date,
        )


@dataclass
class ConversationStats:
    """Aggregated statistics for a single conversation."""

    conv_id: str
    transcript_path: Path
    project_name: str = "unknown"
    prompt_preview: str = ""
    has_telemetry: bool = False
    used_full_transcript: bool = False
    steps: list[StepMetric] = field(default_factory=list)
    invocations: list[ToolInvocation] = field(default_factory=list)
    total_events: int = 0
    user_turns: int = 0
    tool_counts: Counter[str] = field(default_factory=Counter)
    tool_response_chars: Counter[str] = field(default_factory=Counter)
    model_counts: Counter[str] = field(default_factory=Counter)
    first_ts: datetime | None = None
    last_ts: datetime | None = None

    @property
    def requests(self) -> int:
        return len(self.steps)

    @property
    def uncached_input_tokens(self) -> int:
        return sum(s.uncached_input_tokens for s in self.steps)

    @property
    def cache_read_tokens(self) -> int:
        return sum(s.cache_read_tokens for s in self.steps)

    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_read_tokens

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    @property
    def effective_cost_tokens(self) -> int:
        return sum(s.effective_cost_tokens for s in self.steps)

    @property
    def est_cost_usd(self) -> float:
        return sum(s.est_cost_usd for s in self.steps)

    @property
    def peak_context_tokens(self) -> int:
        return max((s.total_input_tokens for s in self.steps), default=0)

    @property
    def cache_hit_pct(self) -> float:
        total_in = self.total_input_tokens
        return (self.cache_read_tokens / total_in * 100.0) if total_in else 0.0

    @property
    def max_idle_seconds(self) -> float:
        return max((s.delta_seconds or 0.0 for s in self.steps), default=0.0)

    @property
    def wall_duration_seconds(self) -> float | None:
        if self.first_ts and self.last_ts:
            return (self.last_ts - self.first_ts).total_seconds()
        return None

    def active_duration_seconds(self, idle_threshold: float = 300.0) -> float:
        return sum(
            s.delta_seconds
            for s in self.steps
            if s.delta_seconds is not None and 0.0 <= s.delta_seconds <= idle_threshold
        )

    @property
    def mi_discovery_calls(self) -> int:
        return sum(1 for inv in self.invocations if inv.is_microindex_discovery)

    @property
    def blind_discovery_calls(self) -> int:
        """Full reads of indexed code + grep/find/list_dir + shell search commands."""
        cnt = 0
        for inv in self.invocations:
            if inv.raw_name in BLIND_SEARCH_TOOL_NAMES or inv.is_shell_search:
                cnt += 1
            elif inv.raw_name in READ_TOOL_NAMES and inv.read_kind == "full" and inv.file_ext in INDEXED_CODE_EXTENSIONS:
                cnt += 1
        return cnt

    @property
    def microindex_adoption_pct(self) -> float:
        """Clean MicroIndex discovery share vs blind code discovery/full-file reads."""
        mi = self.mi_discovery_calls
        blind = self.blind_discovery_calls
        denom = mi + blind
        return (mi / denom * 100.0) if denom else 0.0

    def cache_reset_events(self) -> list[tuple[StepMetric, StepMetric, float]]:
        """Return (step, next_step, wasted_usd) for steps with cache reset or model switch."""
        events: list[tuple[StepMetric, StepMetric, float]] = []
        for idx, st in enumerate(self.steps[:-1]):
            if not st.next_step_cache_flag:
                continue
            nxt = self.steps[idx + 1]
            on_date = nxt._ts.date() if nxt._ts else None
            in_rate, _ = get_model_pricing(
                nxt.model,
                on_date=on_date,
                prompt_tokens=nxt.total_input_tokens,
            )
            reprocessed = min(st.total_input_tokens, nxt.uncached_input_tokens)
            wasted_usd = (reprocessed * (1.0 - CACHE_READ_MULTIPLIER) * in_rate) / 1_000_000.0
            events.append((st, nxt, wasted_usd))
        return events

    def health_verdict(self) -> tuple[str, str, list[str]]:
        """Evaluate session health against cost/quality red-flag thresholds."""
        if not self.has_telemetry:
            return "yellow", "NO TELEMETRY", ["Legacy transcript without token usage fields"]

        red_reasons: list[str] = []
        yellow_reasons: list[str] = []

        peak = self.peak_context_tokens
        if peak > 120_000:
            red_reasons.append(f"Peak context {peak // 1000}k > 120k")
        elif peak > 80_000:
            yellow_reasons.append(f"Peak context {peak // 1000}k > 80k")

        if self.requests > 60:
            red_reasons.append(f"{self.requests} reqs > 60")
        elif self.requests > 45:
            yellow_reasons.append(f"{self.requests} reqs > 45")

        resets = self.cache_reset_events()
        total_waste = sum(w for _, _, w in resets)
        if len(resets) >= 2:
            red_reasons.append(f"{len(resets)} cache resets/switches (${total_waste:.2f} wasted)")
        elif len(resets) == 1:
            yellow_reasons.append(f"1 cache reset/switch (${total_waste:.2f} wasted)")

        discovery_total = self.mi_discovery_calls + self.blind_discovery_calls
        if discovery_total >= 4 and self.microindex_adoption_pct < 35.0:
            yellow_reasons.append(f"Low MicroIndex adoption ({self.microindex_adoption_pct:.1f}% < 35%)")

        max_serial_edits = max(
            (sum(1 for t in st.tool_names if t in EDIT_TOOL_NAMES) for st in self.steps),
            default=0,
        )
        if max_serial_edits >= 4:
            yellow_reasons.append(f"Serial edit_file ({max_serial_edits}x in 1 step)")

        if red_reasons:
            return "red", "CLOSE CHAT NOW", red_reasons + yellow_reasons
        if yellow_reasons:
            return "yellow", "WRAP UP SOON", yellow_reasons
        return "green", "HEALTHY", ["Within optimal context & request limits"]


def resolve_transcript_path(conv_id_or_path: str, prefer_full: bool = False) -> Path:
    """Resolve a conversation ID or direct file path to transcript.jsonl (or transcript_full.jsonl)."""
    candidate = Path(conv_id_or_path).expanduser()
    if candidate.is_file():
        if prefer_full and candidate.name == "transcript.jsonl":
            full = candidate.with_name("transcript_full.jsonl")
            if full.is_file():
                return full
        return candidate
    logs_dir = BRAIN_DIR / conv_id_or_path / ".system_generated" / "logs"
    if prefer_full:
        full = logs_dir / "transcript_full.jsonl"
        if full.is_file():
            return full
    return logs_dir / "transcript.jsonl"


def list_recent_conv_ids(limit: int, brain_dir: Path = BRAIN_DIR) -> list[str]:
    """Return the most recently updated conversation IDs."""
    files = list(brain_dir.glob("*/.system_generated/logs/transcript.jsonl"))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [f.parts[-4] for f in files[:limit]]


def _truncate_single_line(text: str, max_len: int = 100) -> str:
    """Collapse internal whitespace to a single line and truncate with ellipsis."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    if max_len >= 4:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned[:max_len]


def load_chat_titles(
    conv_ids: Sequence[str],
    db_path: Path | None = None,
    max_len: int = 100,
) -> dict[str, str]:
    """Batch-load human-readable chat titles from Antigravity's conversation_summaries.db."""
    unique_ids = list(dict.fromkeys(cid for cid in conv_ids if cid))
    if not unique_ids:
        return {}

    target_db = db_path if db_path is not None else (BRAIN_DIR.parent / "conversation_summaries.db")
    if not target_db.is_file():
        return {}

    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{target_db.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        placeholders = ",".join("?" for _ in unique_ids)
        rows = con.execute(
            f"SELECT conversation_id, title, preview FROM conversation_summaries "
            f"WHERE conversation_id IN ({placeholders})",
            unique_ids,
        ).fetchall()
    except (sqlite3.Error, OSError):
        return {}
    finally:
        if con is not None:
            con.close()

    titles: dict[str, str] = {}
    for conv_id, title, preview in rows:
        raw = str(title or "").strip() or str(preview or "").strip()
        if raw:
            titles[str(conv_id)] = _truncate_single_line(raw, max_len=max_len)
    return titles


def resolve_chat_title(
    stats: ConversationStats,
    titles: Mapping[str, str] | None = None,
    max_len: int = 100,
) -> str:
    """Resolve chat title from summaries DB, falling back to prompt_preview or '(untitled)'."""
    candidate = (titles or {}).get(stats.conv_id, "").strip() or stats.prompt_preview.strip()
    if candidate:
        return _truncate_single_line(candidate, max_len=max_len)
    return "(untitled)"


def resolve_tool_invocation(call: dict[str, Any], step_index: int) -> ToolInvocation:
    """Normalize a raw tool_call dict into a ToolInvocation."""
    raw_name = str(call.get("name") or "unknown")
    args = _extract_args_dict(call)

    if raw_name == "call_mcp_tool":
        server = _unwrap_str(_get_ci(args, "ServerName", "server_name", "server", "mcp_server"))
        tool = _unwrap_str(_get_ci(args, "ToolName", "tool_name", "tool", "name"))
        if server and tool:
            resolved = f"mcp:{server}/{tool}"
        elif tool:
            resolved = f"mcp:{tool}"
        else:
            resolved = "call_mcp_tool"

        inner = _unwrap_json_value(_get_ci(args, "Arguments", "arguments", "args"))
        if not isinstance(inner, dict):
            inner = args
        query = _unwrap_str(_get_ci(inner, "query"))
        fpath = _unwrap_str(_get_ci(inner, "file_path", "path"))
        proj_dir = _unwrap_str(_get_ci(inner, "project_dir"))
        target = query or fpath
        is_mi = "microindex" in server.lower()
        return ToolInvocation(
            step_index=step_index,
            raw_name=raw_name,
            resolved_name=resolved,
            target_preview=target[:80],
            file_path=fpath,
            project_dir=proj_dir,
            file_ext=_file_extension(fpath),
            is_microindex_discovery=is_mi and tool in MICROINDEX_DISCOVERY_TOOLS,
            is_microindex_other=is_mi and tool not in MICROINDEX_DISCOVERY_TOOLS,
        )

    # Direct MCP tool exposure (e.g. "MicroIndex-neuro42:search_code")
    if ":" in raw_name:
        server_part, tool_part = raw_name.split(":", 1)
        if "microindex" in server_part.lower():
            query = _unwrap_str(_get_ci(args, "query"))
            fpath = _unwrap_str(_get_ci(args, "file_path", "path"))
            proj_dir = _unwrap_str(_get_ci(args, "project_dir"))
            return ToolInvocation(
                step_index=step_index,
                raw_name=raw_name,
                resolved_name=f"mcp:{server_part}/{tool_part}",
                target_preview=(query or fpath)[:80],
                file_path=fpath,
                project_dir=proj_dir,
                file_ext=_file_extension(fpath),
                is_microindex_discovery=tool_part in MICROINDEX_DISCOVERY_TOOLS,
                is_microindex_other=tool_part not in MICROINDEX_DISCOVERY_TOOLS,
            )

    if raw_name in READ_TOOL_NAMES:
        fpath = _unwrap_str(_get_ci(args, "Path", "AbsolutePath", "file_path", "path", "target_file"))
        start_l = _unwrap_str(_get_ci(args, "StartLine", "start_line"))
        end_l = _unwrap_str(_get_ci(args, "EndLine", "end_line"))
        if start_l or end_l:
            read_kind = "sliced"
            preview = f"{fpath}:{start_l}..{end_l}"
        else:
            read_kind = "full"
            preview = f"{fpath} (FULL)" if fpath else "(FULL)"
        return ToolInvocation(
            step_index=step_index,
            raw_name=raw_name,
            resolved_name=raw_name,
            target_preview=preview[:80],
            file_path=fpath,
            file_ext=_file_extension(fpath),
            read_kind=read_kind,
        )

    if raw_name == "run_command":
        cmd = _unwrap_str(_get_ci(args, "CommandLine", "command", "cmd"))
        is_search = bool(_SHELL_SEARCH_RE.search(cmd))
        return ToolInvocation(
            step_index=step_index,
            raw_name=raw_name,
            resolved_name=raw_name,
            target_preview=cmd[:80],
            is_shell_search=is_search,
        )

    fpath = _unwrap_str(_get_ci(args, "Path", "file_path", "path", "target_file", "TargetFile"))
    preview = fpath or _unwrap_str(_get_ci(args, "Query", "query", "SearchPath", "DirectoryPath"))
    return ToolInvocation(
        step_index=step_index,
        raw_name=raw_name,
        resolved_name=raw_name,
        target_preview=preview[:80],
        file_path=fpath,
        file_ext=_file_extension(fpath),
    )


def _measure_payload_chars(row: dict[str, Any]) -> int:
    for key in ("output", "result", "response", "content", "text", "tool_output"):
        val = row.get(key)
        if val is not None:
            return len(val) if isinstance(val, str) else len(json.dumps(val, ensure_ascii=False))
    return len(json.dumps(row, ensure_ascii=False))


def _extract_project_from_path(raw_path: str) -> str:
    """Extract a project directory name from a filesystem path, ignoring internal/system paths."""
    cleaned = raw_path.strip(" \t\r\n\"'`()[]{}<>,;:")
    if not cleaned:
        return ""
    if "/.gemini/" in cleaned or "/.antigravity/" in cleaned:
        return ""
    if cleaned.startswith(("/tmp/", "/usr/", "/etc/", "/var/")):
        return ""

    m = re.match(r"^/(?:home|Users)/([^/]+)/(.+)$", cleaned)
    if not m:
        return ""
    rest_parts = [p for p in m.group(2).split("/") if p]
    if not rest_parts:
        return ""

    first = rest_parts[0]
    if first.startswith("."):
        return ""

    if first.lower() in _CONTAINER_DIRS:
        if len(rest_parts) < 2:
            return ""
        cand = rest_parts[1]
        if cand.startswith("."):
            return ""
        if len(rest_parts) == 2 and Path(cand).suffix.lower() in _BARE_FILE_EXTS:
            return ""
        return cand

    if len(rest_parts) >= 2:
        return first
    return ""


def _extract_workspace_and_prompt(content: str) -> tuple[str, str, list[str]]:
    """Extract (metadata_project, prompt_preview, request_body_project_candidates)."""
    project = ""
    ws_match = _WORKSPACE_LINE_RE.search(content)
    if ws_match:
        ws_path = ws_match.group(1).strip(" \t\r\n\"'`()[]{}<>,;:/")
        if ws_path and "/.gemini" not in ws_path and "/.antigravity" not in ws_path:
            project = Path(ws_path).name

    if not project:
        meta_match = _META_BLOCK_RE.search(content)
        if meta_match:
            meta_counts: Counter[str] = Counter()
            for raw_p in _ABS_HOME_PATH_RE.findall(meta_match.group(1)):
                proj = _extract_project_from_path(raw_p)
                if proj:
                    meta_counts[proj] += 1
            if meta_counts:
                project = meta_counts.most_common(1)[0][0]

    prompt_preview = ""
    req_candidates: list[str] = []
    req_match = _USER_REQ_RE.search(content)
    if req_match:
        req_body = req_match.group(1)
        prompt_preview = " ".join(req_body.split())[:100]
        for raw_p in _ABS_HOME_PATH_RE.findall(req_body):
            proj = _extract_project_from_path(raw_p)
            if proj:
                req_candidates.append(proj)
    elif content:
        prompt_preview = " ".join(content.split())[:100]
        for raw_p in _ABS_HOME_PATH_RE.findall(content):
            proj = _extract_project_from_path(raw_p)
            if proj:
                req_candidates.append(proj)

    return project, prompt_preview, req_candidates


def parse_conversation(conv_id_or_path: str, prefer_full: bool = False) -> ConversationStats:
    """Parse transcript.jsonl (or transcript_full.jsonl) into a ConversationStats summary."""
    transcript_path = resolve_transcript_path(conv_id_or_path, prefer_full=prefer_full)
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    conv_id = transcript_path.parts[-4] if ".system_generated" in transcript_path.parts else transcript_path.stem
    stats = ConversationStats(
        conv_id=conv_id,
        transcript_path=transcript_path,
        used_full_transcript=transcript_path.name == "transcript_full.jsonl",
    )
    pending_by_id: dict[str, ToolInvocation] = {}
    pending_queue: list[ToolInvocation] = []
    tool_project_candidates: Counter[str] = Counter()
    prompt_project_candidates: Counter[str] = Counter()

    with transcript_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                row: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError:
                continue

            stats.total_events += 1
            ts = parse_iso_timestamp(row.get("created_at"))
            if ts:
                if stats.first_ts is None or ts < stats.first_ts:
                    stats.first_ts = ts
                if stats.last_ts is None or ts > stats.last_ts:
                    stats.last_ts = ts

            row_type = row.get("type")
            if row_type == "USER_INPUT":
                stats.user_turns += 1
                if stats.project_name == "unknown" or not stats.prompt_preview:
                    proj, preview, req_cands = _extract_workspace_and_prompt(str(row.get("content") or ""))
                    if stats.project_name == "unknown" and proj:
                        stats.project_name = proj
                    if not stats.prompt_preview and preview:
                        stats.prompt_preview = preview
                    prompt_project_candidates.update(req_cands)
            elif row_type == "PLANNER_RESPONSE":
                has_tok = row.get("input_tokens") is not None or row.get("cache_read_tokens") is not None
                if has_tok:
                    stats.has_telemetry = True
                model = str(row.get("model") or "unknown")
                uncached_in = int(row.get("input_tokens") or 0)
                cache_tok = int(row.get("cache_read_tokens") or 0)
                out_tok = int(row.get("output_tokens") or 0)
                step_idx = int(row.get("step_index") or 0)

                pending_queue.clear()
                resolved_calls: list[str] = []
                step_invs: list[ToolInvocation] = []
                for c in row.get("tool_calls") or []:
                    inv = resolve_tool_invocation(c, step_idx)
                    resolved_calls.append(inv.resolved_name)
                    step_invs.append(inv)
                    stats.invocations.append(inv)
                    if inv.project_dir:
                        proj_name = Path(inv.project_dir.rstrip("/")).name
                        if proj_name and "/.gemini/" not in inv.project_dir:
                            tool_project_candidates[proj_name] += 1
                    elif inv.file_path:
                        proj_name = _extract_project_from_path(inv.file_path)
                        if proj_name:
                            tool_project_candidates[proj_name] += 1
                    call_id = c.get("id") or c.get("tool_call_id")
                    if call_id:
                        pending_by_id[str(call_id)] = inv
                    pending_queue.append(inv)

                if has_tok:
                    stats.model_counts[model] += 1
                stats.tool_counts.update(resolved_calls)
                stats.steps.append(
                    StepMetric(
                        step_index=step_idx,
                        created_at=str(row.get("created_at") or ""),
                        model=model,
                        uncached_input_tokens=uncached_in,
                        cache_read_tokens=cache_tok,
                        output_tokens=out_tok,
                        has_token_data=has_tok,
                        tool_names=resolved_calls,
                        invocations=step_invs,
                        _ts=ts,
                    )
                )
            elif row_type in {"GENERIC", "TOOL_RESPONSE", "TOOL_RESULT", "FUNCTION_RESPONSE"}:
                resp_chars = _measure_payload_chars(row)
                is_trunc = bool(row.get("truncated_fields"))
                call_id = row.get("tool_call_id") or row.get("id")
                matched_inv: ToolInvocation | None = None
                if call_id and str(call_id) in pending_by_id:
                    matched_inv = pending_by_id.pop(str(call_id))
                elif pending_queue:
                    matched_inv = pending_queue.pop(0)

                if matched_inv:
                    matched_inv.response_chars = resp_chars
                    matched_inv.response_truncated = is_trunc
                    stats.tool_response_chars[matched_inv.resolved_name] += resp_chars

    if stats.project_name == "unknown":
        if tool_project_candidates:
            stats.project_name = tool_project_candidates.most_common(1)[0][0]
        elif prompt_project_candidates:
            stats.project_name = prompt_project_candidates.most_common(1)[0][0]

    stats.steps.sort(key=lambda s: (s._ts.timestamp() if s._ts else 0.0, s.step_index))
    prev_ts: datetime | None = None
    for st in stats.steps:
        if st._ts and prev_ts:
            st.delta_seconds = max(0.0, (st._ts - prev_ts).total_seconds())
        if st._ts:
            prev_ts = st._ts

    for idx, st in enumerate(stats.steps[:-1]):
        nxt = stats.steps[idx + 1]
        if not (st.has_token_data and nxt.has_token_data):
            continue

        st.next_step_uncached_added = nxt.uncached_input_tokens
        st.next_step_net_context_added = nxt.total_input_tokens - st.total_input_tokens

        flags: list[str] = []
        if nxt.model != st.model and st.model != "unknown" and nxt.model != "unknown":
            flags.append("MODEL SWITCH")

        cache_dropped = (
            st.cache_read_tokens > 10_000
            and nxt.cache_read_tokens < st.cache_read_tokens * 0.5
            and nxt.uncached_input_tokens > st.total_input_tokens * 0.4
        )
        idle_reset = (nxt.delta_seconds or 0.0) >= 180.0 and nxt.uncached_input_tokens > max(
            20_000, st.total_input_tokens * 0.4
        )
        if cache_dropped or idle_reset:
            flags.append("IDLE CACHE RESET" if (nxt.delta_seconds or 0.0) >= 180.0 else "CACHE RESET")

        st.next_step_cache_flag = " / ".join(flags)

    return stats
