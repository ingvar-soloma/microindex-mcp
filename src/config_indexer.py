"""Safe configuration and .env indexer with zero-trust secret redaction."""

from __future__ import annotations

import math
import re
from pathlib import Path

from src.languages import CodeChunk

REDACTED = "***REDACTED***"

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
    }
)

_CONFIG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".yml",
        ".yaml",
        ".toml",
        ".ini",
        ".conf",
    }
)

_IGNORED_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "poetry.lock",
        "uv.lock",
        "composer.lock",
    }
)

_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_|-)(?:key|secret|password|passwd|pwd|token|auth|credential|private|dsn|cert|signature|webhook|salt|seed)(?:$|_|-)",
    re.IGNORECASE,
)

_ENV_LINE_RE = re.compile(r"^(\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_.]*)\s*=)(.*)$")
_KV_YAML_TOML_RE = re.compile(r'^(\s*["\']?([A-Za-z0-9_.-]+)["\']?\s*[:=]\s*)(.+?)(\s*(?:#.*)?)$')
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:/\s]+:[^@/\s]+@)")
_KNOWN_SECRET_PREFIX_RE = re.compile(
    r"^(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{12,}|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
)


def is_env_file(path: Path) -> bool:
    """Return True for real .env files (excluding .env.example/.env.template/.env.sample)."""
    name = path.name.lower()
    if name in _SAFE_ENV_TEMPLATES:
        return False
    return name == ".env" or name.startswith(".env.")


def is_safe_config_file(path: Path, rel_path: Path | None = None) -> bool:
    """Return True if path is an allowlisted non-secret config or template file."""
    name = path.name.lower()
    if name in _IGNORED_CONFIG_FILENAMES:
        return False
    if name in _SAFE_ENV_TEMPLATES or name in _SAFE_CONFIG_FILENAMES:
        return True
    if path.suffix.lower() in _CONFIG_EXTENSIONS:
        rel = rel_path or path
        if len(rel.parts) == 1:
            return True
        if any(part.lower() in ("config", "configs", "conf", "deploy", "infra") for part in rel.parts[:-1]):
            return True
    return False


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
    if not stripped or stripped in ("true", "false", "null", "none", "~", "[]", "{}"):
        return False
    if stripped.startswith("${") or stripped.startswith("{{") or stripped in (REDACTED, "changeme", "your-key-here"):
        return False
    if _URL_CREDS_RE.search(stripped) or _KNOWN_SECRET_PREFIX_RE.match(stripped):
        return True
    if " " not in stripped and len(stripped) >= 24 and _shannon_entropy(stripped) >= 3.8:
        return True
    return False


def redact_config_content(source: str, file_path: str = "", *, is_real_env: bool = False) -> str:
    """Mask secret values before indexing. Real .env files redact all values (zero-trust)."""
    del file_path
    out_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            out_lines.append(line)
            continue

        env_match = _ENV_LINE_RE.match(line)
        if env_match:
            prefix, key, value = env_match.groups()
            if is_real_env:
                out_lines.append(f"{prefix}{REDACTED}")
                continue
            if value.strip() and (_SENSITIVE_KEY_RE.search(key) or _looks_like_secret_value(value)):
                out_lines.append(f"{prefix}{REDACTED}")
                continue

        kv_match = _KV_YAML_TOML_RE.match(line)
        if kv_match:
            prefix, key, value, suffix = kv_match.groups()
            if is_real_env or _SENSITIVE_KEY_RE.search(key) or _looks_like_secret_value(value):
                trailing_comma = "," if value.rstrip().endswith(",") else ""
                out_lines.append(f"{prefix}{REDACTED}{trailing_comma}{suffix}")
                continue

        if _URL_CREDS_RE.search(line):
            out_lines.append(_URL_CREDS_RE.sub(rf"\1{REDACTED}@", line))
            continue

        out_lines.append(line)
    return "\n".join(out_lines)


def extract_config_chunks(
    source: str,
    file_path: str,
    max_chars: int = 1500,
    *,
    is_real_env: bool = False,
) -> list[CodeChunk]:
    """Redact secrets and split configuration files into line-bounded CodeChunks."""
    if not source.strip():
        return []

    redacted = redact_config_content(source, file_path=file_path, is_real_env=is_real_env)
    lines = redacted.splitlines(keepends=True)
    name = Path(file_path).name
    ext = Path(file_path).suffix.lstrip(".").lower() or "env"
    node_type = f"config:{ext}"

    chunks: list[CodeChunk] = []
    buf: list[str] = []
    buf_len = 0
    chunk_start = 1
    current_line = 1

    for line in lines:
        line_len = len(line)
        if buf and buf_len + line_len > max_chars:
            content = "".join(buf).rstrip("\n")
            if content.strip():
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        content=content,
                        node_type=node_type,
                        start_line=chunk_start,
                        end_line=current_line - 1,
                        scope=name,
                    )
                )
            buf = [line]
            buf_len = line_len
            chunk_start = current_line
        else:
            buf.append(line)
            buf_len += line_len
        current_line += 1

    if buf:
        content = "".join(buf).rstrip("\n")
        if content.strip():
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    content=content,
                    node_type=node_type,
                    start_line=chunk_start,
                    end_line=current_line - 1,
                    scope=name,
                )
            )
    return chunks
