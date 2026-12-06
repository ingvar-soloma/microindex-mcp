"""Safe documentation, configuration, and .env indexer with zero-trust secret redaction."""

from __future__ import annotations

import bisect
import json
import math
import re
from pathlib import Path

from src.languages import CodeChunk

REDACTED = "***REDACTED***"
MAX_CONFIG_BYTES = 256 * 1024  # 256 KB guard against large JSON datasets / lockfiles

_SAFE_ENV_TEMPLATES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.template",
        ".env.sample",
    }
)

_SAFE_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yml",
        "compose.yaml",
        "pyproject.toml",
        "package.json",
        "tsconfig.json",
        "makefile",
        "gnumakefile",
    }
)

_DOC_AND_STRUCTURED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".json",
        ".yml",
        ".yaml",
        ".mk",
    }
)

_CONFIG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".toml",
        ".ini",
        ".conf",
    }
)

_IGNORED_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "npm-shrinkwrap.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "poetry.lock",
        "uv.lock",
        "composer.lock",
        "cargo.lock",
        "gemfile.lock",
        "chats.audit.json",
        "index_state.json",
    }
)

_IGNORED_CONFIG_SUFFIXES: tuple[str, ...] = (
    ".min.json",
    ".audit.json",
    "-lock.json",
    "-lock.yaml",
    ".lock",
)

_NON_SECRET_LITERALS: frozenset[str] = frozenset(
    {
        "true",
        "false",
        "null",
        "none",
        "~",
        "{",
        "[",
        "{}",
        "[]",
    }
)

_MAKE_SPECIAL_TARGETS: frozenset[str] = frozenset(
    {
        ".PHONY",
        ".DEFAULT_GOAL",
        ".SUFFIXES",
        ".ONESHELL",
        ".SILENT",
        ".EXPORT_ALL_VARIABLES",
        ".NOTPARALLEL",
        ".DELETE_ON_ERROR",
        ".PRECIOUS",
        ".INTERMEDIATE",
        ".SECONDARY",
    }
)

_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_|-)(?:key|secret|password|passwd|pwd|token|auth|credential|private|dsn|cert|signature|webhook|salt|seed)s?(?:$|_|-)",
    re.IGNORECASE,
)

_ENV_LINE_RE = re.compile(r"^(\s*(?:-\s+)?(?:export\s+)?([A-Za-z_][A-Za-z0-9_.]*)\s*=)(.*)$")
_KV_JSON_RE = re.compile(r'^(\s*"([^"]+)"\s*:\s*)(.+?)\s*$')
_KV_YAML_TOML_RE = re.compile(
    r'^(\s*(?:-\s+)?["\']?([A-Za-z0-9_.-]+)["\']?\s*[:=]\s*)(.+?)(\s*(?:#.*)?)$'
)
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:/\s]+:[^@/\s]+@)")
_KNOWN_SECRET_PREFIX_RE = re.compile(
    r"^(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{12,}|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
)

_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_YAML_TOP_KEY_RE = re.compile(r'^["\']?([A-Za-z0-9_.-]+)["\']?\s*:(?:\s|$)')
_YAML_INDENT_KEY_RE = re.compile(r'^(\s+)["\']?([A-Za-z0-9_.-]+)["\']?\s*:(?:\s|$)')
_MAKE_TARGET_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*:(?!=)")


def is_env_file(path: Path) -> bool:
    """Return True for real .env files (excluding .env.example/.env.template/.env.sample)."""
    name = path.name.lower()
    if name in _SAFE_ENV_TEMPLATES:
        return False
    return name == ".env" or name.startswith(".env.")


def is_ignored_config_file(path: Path) -> bool:
    """Return True for noisy lockfiles, minified JSON, or auto-generated audit files."""
    name = path.name.lower()
    if name in _IGNORED_CONFIG_FILENAMES:
        return True
    return name.endswith(_IGNORED_CONFIG_SUFFIXES)


def is_safe_config_file(
    path: Path,
    rel_path: Path | None = None,
    *,
    max_bytes: int = MAX_CONFIG_BYTES,
) -> bool:
    """Return True if path is an allowlisted doc, config, Makefile, or template file."""
    if is_env_file(path) or is_ignored_config_file(path):
        return False

    try:
        if path.is_file() and path.stat().st_size > max_bytes:
            return False
    except OSError:
        return False

    name = path.name.lower()
    suffix = path.suffix.lower()
    if name in _SAFE_ENV_TEMPLATES or name in _SAFE_CONFIG_FILENAMES:
        return True
    if name.startswith("."):
        return False
    if suffix in _DOC_AND_STRUCTURED_EXTENSIONS:
        return True
    if suffix in _CONFIG_EXTENSIONS:
        rel = rel_path or path
        if len(rel.parts) == 1:
            return True
        if any(part.lower() in ("config", "configs", "conf", "deploy", "infra") for part in rel.parts[:-1]):
            return True
    return False


def _is_sensitive_key(key: str) -> bool:
    normalized = _CAMEL_SPLIT_RE.sub(
        lambda m: f"{m.group(1) or m.group(3)}_{m.group(2) or m.group(4)}",
        key,
    )
    return bool(_SENSITIVE_KEY_RE.search(normalized))


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _looks_like_secret_value(raw_value: str) -> bool:
    stripped = raw_value.strip().strip("\"'").rstrip(",").strip()
    if not stripped or stripped.lower() in _NON_SECRET_LITERALS:
        return False
    if stripped.startswith("${") or stripped.startswith("{{") or stripped in (REDACTED, "changeme", "your-key-here"):
        return False
    if _URL_CREDS_RE.search(stripped) or _KNOWN_SECRET_PREFIX_RE.match(stripped):
        return True
    if " " not in stripped and len(stripped) >= 24 and _shannon_entropy(stripped) >= 3.8:
        return True
    return False


def _format_redacted_value(raw_value: str) -> str:
    """Format ***REDACTED*** while preserving surrounding quotes and trailing comma."""
    rstripped = raw_value.rstrip()
    trailing_comma = "," if rstripped.endswith(",") else ""
    core = rstripped[:-1].strip() if trailing_comma else rstripped.strip()
    if len(core) >= 2 and core[0] == '"' and core[-1] == '"':
        return f'"{REDACTED}"{trailing_comma}'
    if len(core) >= 2 and core[0] == "'" and core[-1] == "'":
        return f"'{REDACTED}'{trailing_comma}"
    return f"{REDACTED}{trailing_comma}"


def redact_config_content(source: str, file_path: str = "", *, is_real_env: bool = False) -> str:
    """Mask secret values before indexing. Real .env files redact all values (zero-trust)."""
    is_json = file_path.lower().endswith(".json")
    out_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            out_lines.append(line)
            continue

        if is_json:
            json_match = _KV_JSON_RE.match(line)
            if json_match:
                prefix, key, value = json_match.groups()
                clean_val = value.strip().rstrip(",").strip()
                if is_real_env or (
                    clean_val.lower() not in _NON_SECRET_LITERALS
                    and (_is_sensitive_key(key) or _looks_like_secret_value(value))
                ):
                    out_lines.append(f"{prefix}{_format_redacted_value(value)}")
                    continue
            if _URL_CREDS_RE.search(line):
                out_lines.append(_URL_CREDS_RE.sub(rf"\1{REDACTED}@", line))
                continue
            out_lines.append(line)
            continue

        env_match = _ENV_LINE_RE.match(line)
        if env_match:
            prefix, key, value = env_match.groups()
            if is_real_env:
                out_lines.append(f"{prefix}{REDACTED}")
                continue
            if value.strip() and (_is_sensitive_key(key) or _looks_like_secret_value(value)):
                out_lines.append(f"{prefix}{REDACTED}")
                continue

        kv_match = _KV_YAML_TOML_RE.match(line)
        if kv_match:
            prefix, key, value, suffix = kv_match.groups()
            clean_val = value.strip().rstrip(",").strip()
            if is_real_env or (
                clean_val.lower() not in _NON_SECRET_LITERALS
                and (_is_sensitive_key(key) or _looks_like_secret_value(value))
            ):
                out_lines.append(f"{prefix}{_format_redacted_value(value)}{suffix}")
                continue

        if _URL_CREDS_RE.search(line):
            out_lines.append(_URL_CREDS_RE.sub(rf"\1{REDACTED}@", line))
            continue

        out_lines.append(line)
    return "\n".join(out_lines)


def _trim_line_range(lines: list[str], start_line: int, end_line: int) -> tuple[int, int, str] | None:
    """Trim leading and trailing blank lines while keeping 1-indexed line bounds exact."""
    s = max(1, start_line)
    e = min(len(lines), end_line)
    while s <= e and not lines[s - 1].strip():
        s += 1
    while e >= s and not lines[e - 1].strip():
        e -= 1
    if s > e:
        return None
    return s, e, "\n".join(lines[s - 1 : e])


def _split_lines_bounded(
    lines: list[str],
    start_line: int,
    end_line: int,
    *,
    file_path: str,
    node_type: str,
    scope: str,
    max_chars: int,
) -> list[CodeChunk]:
    """Split a line range [start_line..end_line] into max_chars-bounded chunks with exact line numbers."""
    trimmed = _trim_line_range(lines, start_line, end_line)
    if trimmed is None:
        return []
    s, e, full_content = trimmed
    if len(full_content) <= max_chars:
        return [
            CodeChunk(
                file_path=file_path,
                content=full_content,
                node_type=node_type,
                start_line=s,
                end_line=e,
                scope=scope,
            )
        ]

    chunks: list[CodeChunk] = []
    chunk_start = s
    buf_len = 0
    for line_no in range(s, e + 1):
        line_len = len(lines[line_no - 1]) + 1
        if line_no > chunk_start and buf_len + line_len > max_chars:
            part = _trim_line_range(lines, chunk_start, line_no - 1)
            if part is not None:
                ps, pe, pcontent = part
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        content=pcontent,
                        node_type=node_type,
                        start_line=ps,
                        end_line=pe,
                        scope=scope,
                    )
                )
            chunk_start = line_no
            buf_len = line_len
        else:
            buf_len += line_len

    part = _trim_line_range(lines, chunk_start, e)
    if part is not None:
        ps, pe, pcontent = part
        chunks.append(
            CodeChunk(
                file_path=file_path,
                content=pcontent,
                node_type=node_type,
                start_line=ps,
                end_line=pe,
                scope=scope,
            )
        )
    return chunks


def _split_markdown_section_blocks(
    lines: list[str],
    start_line: int,
    end_line: int,
) -> list[tuple[int, int, bool]]:
    """Partition a Markdown section into atomic (start_line, end_line, is_fenced) blocks."""
    blocks: list[tuple[int, int, bool]] = []
    idx = start_line
    while idx <= end_line:
        if not lines[idx - 1].strip():
            idx += 1
            continue

        fence_match = _MD_FENCE_RE.match(lines[idx - 1])
        if fence_match:
            fence_token = fence_match.group(1)
            fence_char = fence_token[0]
            fence_len = len(fence_token)
            block_start = idx
            idx += 1
            while idx <= end_line:
                close_match = _MD_FENCE_RE.match(lines[idx - 1])
                if (
                    close_match
                    and close_match.group(1)[0] == fence_char
                    and len(close_match.group(1)) >= fence_len
                    and not lines[idx - 1].strip()[len(close_match.group(1)) :].strip()
                ):
                    idx += 1
                    break
                idx += 1
            blocks.append((block_start, idx - 1, True))
            continue

        block_start = idx
        idx += 1
        while idx <= end_line and lines[idx - 1].strip() and not _MD_FENCE_RE.match(lines[idx - 1]):
            idx += 1
        blocks.append((block_start, idx - 1, False))
    return blocks


def _extract_markdown_chunks(
    source: str,
    file_path: str,
    max_chars: int = 1500,
) -> list[CodeChunk]:
    """Chunk Markdown deterministically by # / ## / ### headings without splitting fenced code blocks."""
    lines = source.splitlines()
    if not lines:
        return []

    sections: list[tuple[int, int, str]] = []
    heading_stack: list[tuple[int, str]] = []
    sec_start = 1
    sec_scope = file_path

    in_fence = False
    fence_char = ""
    fence_len = 0

    for line_no, line in enumerate(lines, start=1):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match:
            token = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = token[0]
                fence_len = len(token)
            elif token[0] == fence_char and len(token) >= fence_len and not line.strip()[len(token) :].strip():
                in_fence = False
            continue

        if in_fence:
            continue

        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            if line_no > sec_start:
                sections.append((sec_start, line_no - 1, sec_scope))
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            sec_scope = " > ".join([file_path, *(h_title for _, h_title in heading_stack)])
            sec_start = line_no

    if sec_start <= len(lines):
        sections.append((sec_start, len(lines), sec_scope))

    chunks: list[CodeChunk] = []
    for s_start, s_end, scope in sections:
        trimmed = _trim_line_range(lines, s_start, s_end)
        if trimmed is None:
            continue
        ts, te, content = trimmed
        if len(content) <= max_chars:
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    content=content,
                    node_type="md_section",
                    start_line=ts,
                    end_line=te,
                    scope=scope,
                )
            )
            continue

        # Oversized section: pack paragraphs and fenced code blocks without breaking fences.
        blocks = _split_markdown_section_blocks(lines, ts, te)
        buf_start: int | None = None
        buf_end: int | None = None

        def _flush_buf() -> None:
            nonlocal buf_start, buf_end
            if buf_start is None or buf_end is None:
                return
            part = _trim_line_range(lines, buf_start, buf_end)
            if part is not None:
                ps, pe, pcontent = part
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        content=pcontent,
                        node_type="md_section",
                        start_line=ps,
                        end_line=pe,
                        scope=scope,
                    )
                )
            buf_start = None
            buf_end = None

        for b_start, b_end, is_fenced in blocks:
            block_text = "\n".join(lines[b_start - 1 : b_end])
            if buf_start is not None and buf_end is not None:
                candidate = "\n".join(lines[buf_start - 1 : b_end])
                if len(candidate) <= max_chars:
                    buf_end = b_end
                    continue
                _flush_buf()

            if len(block_text) > max_chars:
                if is_fenced:
                    # Keep fenced code block intact even if larger than max_chars.
                    chunks.append(
                        CodeChunk(
                            file_path=file_path,
                            content=block_text,
                            node_type="md_section",
                            start_line=b_start,
                            end_line=b_end,
                            scope=scope,
                        )
                    )
                else:
                    chunks.extend(
                        _split_lines_bounded(
                            lines,
                            b_start,
                            b_end,
                            file_path=file_path,
                            node_type="md_section",
                            scope=scope,
                            max_chars=max_chars,
                        )
                    )
            else:
                buf_start = b_start
                buf_end = b_end

        _flush_buf()

    return chunks


def _build_line_offsets(text: str) -> list[int]:
    """Return 0-based character start offset for each 1-indexed line."""
    offsets = [0]
    pos = 0
    while True:
        nl = text.find("\n", pos)
        if nl == -1:
            break
        offsets.append(nl + 1)
        pos = nl + 1
    return offsets


def _offset_to_line(line_offsets: list[int], offset: int) -> int:
    return bisect.bisect_right(line_offsets, max(0, offset))


def _skip_ws(text: str, idx: int) -> int:
    n = len(text)
    while idx < n and text[idx] in " \t\r\n":
        idx += 1
    return idx


def _extract_json_chunks(
    source: str,
    file_path: str,
    max_chars: int = 1500,
) -> list[CodeChunk]:
    """Redact secrets and chunk JSON by top-level object keys or array element batches."""
    redacted = redact_config_content(source, file_path=file_path, is_real_env=False)
    lines = redacted.splitlines()
    if not lines:
        return []

    line_offsets = _build_line_offsets(redacted)
    decoder = json.JSONDecoder()
    n = len(redacted)
    idx = _skip_ws(redacted, 0)
    if idx >= n:
        return []

    first_char = redacted[idx]
    if first_char == "{":
        entries: list[tuple[str, int, int]] = []
        idx = _skip_ws(redacted, idx + 1)
        try:
            while idx < n and redacted[idx] != "}":
                entry_start = idx
                key, after_key = decoder.raw_decode(redacted, idx)
                if not isinstance(key, str):
                    raise json.JSONDecodeError("Expected string key", redacted, idx)
                idx = _skip_ws(redacted, after_key)
                if idx >= n or redacted[idx] != ":":
                    raise json.JSONDecodeError("Expected ':'", redacted, idx)
                val_start = _skip_ws(redacted, idx + 1)
                _, after_val = decoder.raw_decode(redacted, val_start)
                s_line = _offset_to_line(line_offsets, entry_start)
                e_line = _offset_to_line(line_offsets, max(entry_start, after_val - 1))
                entries.append((key, s_line, e_line))
                idx = _skip_ws(redacted, after_val)
                if idx < n and redacted[idx] == ",":
                    idx = _skip_ws(redacted, idx + 1)
        except json.JSONDecodeError:
            entries = []

        if entries:
            chunks: list[CodeChunk] = []
            if len(entries) <= 50:
                for key, s_line, e_line in entries:
                    chunks.extend(
                        _split_lines_bounded(
                            lines,
                            s_line,
                            e_line,
                            file_path=file_path,
                            node_type="json_section",
                            scope=f"{file_path} > {key}",
                            max_chars=max_chars,
                        )
                    )
                return chunks

            # Large object (>50 top-level keys): batch consecutive keys up to max_chars.
            batch_keys: list[str] = []
            batch_start: int | None = None
            batch_end: int | None = None

            def _flush_obj_batch() -> None:
                nonlocal batch_keys, batch_start, batch_end
                if not batch_keys or batch_start is None or batch_end is None:
                    return
                scope_label = (
                    batch_keys[0] if len(batch_keys) == 1 else f"{batch_keys[0]}..{batch_keys[-1]}"
                )
                chunks.extend(
                    _split_lines_bounded(
                        lines,
                        batch_start,
                        batch_end,
                        file_path=file_path,
                        node_type="json_section",
                        scope=f"{file_path} > {scope_label}",
                        max_chars=max_chars,
                    )
                )
                batch_keys = []
                batch_start = None
                batch_end = None

            for key, s_line, e_line in entries:
                if batch_start is not None:
                    candidate = "\n".join(lines[batch_start - 1 : e_line])
                    if len(candidate) <= max_chars:
                        batch_keys.append(key)
                        batch_end = e_line
                        continue
                    _flush_obj_batch()
                batch_keys = [key]
                batch_start = s_line
                batch_end = e_line
            _flush_obj_batch()
            return chunks

    elif first_char == "[":
        elem_spans: list[tuple[int, int, int]] = []
        idx = _skip_ws(redacted, idx + 1)
        elem_idx = 0
        try:
            while idx < n and redacted[idx] != "]":
                elem_start = idx
                _, after_elem = decoder.raw_decode(redacted, idx)
                s_line = _offset_to_line(line_offsets, elem_start)
                e_line = _offset_to_line(line_offsets, max(elem_start, after_elem - 1))
                elem_spans.append((elem_idx, s_line, e_line))
                elem_idx += 1
                idx = _skip_ws(redacted, after_elem)
                if idx < n and redacted[idx] == ",":
                    idx = _skip_ws(redacted, idx + 1)
        except json.JSONDecodeError:
            elem_spans = []

        if elem_spans:
            chunks = []
            first_i: int | None = None
            last_i: int | None = None
            batch_start = None
            batch_end = None

            def _flush_arr_batch() -> None:
                nonlocal first_i, last_i, batch_start, batch_end
                if first_i is None or last_i is None or batch_start is None or batch_end is None:
                    return
                label = f"[{first_i}]" if first_i == last_i else f"[{first_i}..{last_i}]"
                chunks.extend(
                    _split_lines_bounded(
                        lines,
                        batch_start,
                        batch_end,
                        file_path=file_path,
                        node_type="json_section",
                        scope=f"{file_path} > {label}",
                        max_chars=max_chars,
                    )
                )
                first_i = None
                last_i = None
                batch_start = None
                batch_end = None

            for e_idx, s_line, e_line in elem_spans:
                if batch_start is not None:
                    candidate = "\n".join(lines[batch_start - 1 : e_line])
                    if len(candidate) <= max_chars:
                        last_i = e_idx
                        batch_end = e_line
                        continue
                    _flush_arr_batch()
                first_i = e_idx
                last_i = e_idx
                batch_start = s_line
                batch_end = e_line
            _flush_arr_batch()
            return chunks

    # Fallback for JSONC (comments/trailing commas), empty containers, or scalar JSON roots.
    return _split_lines_bounded(
        lines,
        1,
        len(lines),
        file_path=file_path,
        node_type="json_section",
        scope=file_path,
        max_chars=max_chars,
    )


def _split_oversized_yaml_section(
    lines: list[str],
    start_line: int,
    end_line: int,
    *,
    file_path: str,
    top_scope: str,
    max_chars: int,
) -> list[CodeChunk]:
    """Split an oversized YAML top-level section by its immediate indented child keys."""
    sub_indent: int | None = None
    sub_starts: list[tuple[int, str]] = []
    for line_no in range(start_line + 1, end_line + 1):
        line = lines[line_no - 1]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _YAML_INDENT_KEY_RE.match(line)
        if not m:
            continue
        indent_len = len(m.group(1))
        if sub_indent is None:
            sub_indent = indent_len
        if indent_len == sub_indent:
            sub_starts.append((line_no, m.group(2)))

    if not sub_starts:
        return _split_lines_bounded(
            lines,
            start_line,
            end_line,
            file_path=file_path,
            node_type="yaml_section",
            scope=top_scope,
            max_chars=max_chars,
        )

    chunks: list[CodeChunk] = []
    first_sub_line = sub_starts[0][0]
    if first_sub_line > start_line:
        chunks.extend(
            _split_lines_bounded(
                lines,
                start_line,
                first_sub_line - 1,
                file_path=file_path,
                node_type="yaml_section",
                scope=top_scope,
                max_chars=max_chars,
            )
        )

    for idx, (sub_line, sub_key) in enumerate(sub_starts):
        sub_end = (sub_starts[idx + 1][0] - 1) if idx + 1 < len(sub_starts) else end_line
        chunks.extend(
            _split_lines_bounded(
                lines,
                sub_line,
                sub_end,
                file_path=file_path,
                node_type="yaml_section",
                scope=f"{top_scope} > {sub_key}",
                max_chars=max_chars,
            )
        )
    return chunks


def _extract_yaml_chunks(
    source: str,
    file_path: str,
    max_chars: int = 1500,
) -> list[CodeChunk]:
    """Redact secrets and chunk YAML by top-level keys."""
    redacted = redact_config_content(source, file_path=file_path, is_real_env=False)
    lines = redacted.splitlines()
    if not lines:
        return []

    sections: list[tuple[int, int, str]] = []
    sec_start = 1
    sec_scope = file_path
    found_key = False

    for line_no, line in enumerate(lines, start=1):
        if not line or line[0].isspace() or line.startswith("#") or line.strip() in ("---", "..."):
            continue
        m = _YAML_TOP_KEY_RE.match(line)
        if m:
            key = m.group(1)
            if found_key or line_no > sec_start:
                sections.append((sec_start, line_no - 1, sec_scope))
            sec_start = line_no
            sec_scope = f"{file_path} > {key}"
            found_key = True

    if sec_start <= len(lines):
        sections.append((sec_start, len(lines), sec_scope))

    if not found_key:
        return _split_lines_bounded(
            lines,
            1,
            len(lines),
            file_path=file_path,
            node_type="yaml_section",
            scope=file_path,
            max_chars=max_chars,
        )

    chunks: list[CodeChunk] = []
    for s_start, s_end, scope in sections:
        trimmed = _trim_line_range(lines, s_start, s_end)
        if trimmed is None:
            continue
        ts, te, content = trimmed
        if len(content) <= max_chars:
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    content=content,
                    node_type="yaml_section",
                    start_line=ts,
                    end_line=te,
                    scope=scope,
                )
            )
        else:
            chunks.extend(
                _split_oversized_yaml_section(
                    lines,
                    ts,
                    te,
                    file_path=file_path,
                    top_scope=scope,
                    max_chars=max_chars,
                )
            )
    return chunks


def _extract_makefile_chunks(
    source: str,
    file_path: str,
    max_chars: int = 1500,
) -> list[CodeChunk]:
    """Chunk Makefile by targets matching ^[A-Za-z0-9_.-]+:."""
    lines = source.splitlines()
    if not lines:
        return []

    sections: list[tuple[int, int, str]] = []
    sec_start = 1
    sec_scope = file_path
    found_target = False

    for line_no, line in enumerate(lines, start=1):
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        m = _MAKE_TARGET_RE.match(line)
        if m:
            target = m.group(1)
            if target in _MAKE_SPECIAL_TARGETS:
                continue
            if found_target or line_no > sec_start:
                sections.append((sec_start, line_no - 1, sec_scope))
            sec_start = line_no
            sec_scope = f"{file_path} > {target}"
            found_target = True

    if sec_start <= len(lines):
        sections.append((sec_start, len(lines), sec_scope))

    if not found_target:
        return _split_lines_bounded(
            lines,
            1,
            len(lines),
            file_path=file_path,
            node_type="make_target",
            scope=file_path,
            max_chars=max_chars,
        )

    chunks: list[CodeChunk] = []
    for s_start, s_end, scope in sections:
        chunks.extend(
            _split_lines_bounded(
                lines,
                s_start,
                s_end,
                file_path=file_path,
                node_type="make_target",
                scope=scope,
                max_chars=max_chars,
            )
        )
    return chunks


def extract_config_chunks(
    source: str,
    file_path: str,
    max_chars: int = 1500,
    *,
    is_real_env: bool = False,
) -> list[CodeChunk]:
    """Redact secrets and split documentation/configuration files into sectional CodeChunks."""
    if not source.strip():
        return []

    if is_real_env:
        redacted = redact_config_content(source, file_path=file_path, is_real_env=True)
        return _split_lines_bounded(
            redacted.splitlines(),
            1,
            len(redacted.splitlines()),
            file_path=file_path,
            node_type="config:env",
            scope=Path(file_path).name,
            max_chars=max_chars,
        )

    name = Path(file_path).name.lower()
    suffix = Path(file_path).suffix.lower()

    if suffix == ".md":
        return _extract_markdown_chunks(source, file_path=file_path, max_chars=max_chars)
    if suffix == ".json":
        return _extract_json_chunks(source, file_path=file_path, max_chars=max_chars)
    if suffix in (".yml", ".yaml"):
        return _extract_yaml_chunks(source, file_path=file_path, max_chars=max_chars)
    if name in ("makefile", "gnumakefile") or suffix == ".mk":
        return _extract_makefile_chunks(source, file_path=file_path, max_chars=max_chars)

    redacted = redact_config_content(source, file_path=file_path, is_real_env=False)
    ext = suffix.lstrip(".") or "env"
    redacted_lines = redacted.splitlines()
    return _split_lines_bounded(
        redacted_lines,
        1,
        len(redacted_lines),
        file_path=file_path,
        node_type=f"config:{ext}",
        scope=Path(file_path).name,
        max_chars=max_chars,
    )
