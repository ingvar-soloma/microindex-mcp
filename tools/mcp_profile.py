"""Global CLI for switching Antigravity / IDE MCP server profiles.

Supports two profile formats inside ``MCP_PROFILES_DIR`` (default:
``~/.gemini/config/mcp-profiles``):
1. Lightweight toggle JSON (``<name>.json``): sets ``"disabled": false`` for
   listed servers in the live ``mcp_config.json`` and ``"disabled": true`` for
   all others, preserving all existing credentials, env vars, and args.
2. Full-config folder (``<name>/mcp_config.json``): replaces the target
   ``mcp_config.json`` with the profile folder's config (creating a one-time
   ``.bak`` backup first).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path("~/.gemini/antigravity/mcp_config.json")
DEFAULT_PROFILES_DIR = Path("~/.gemini/config/mcp-profiles")

_ANSI = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "cyan": "\033[36m",
    "gray": "\033[90m",
}


def _supports_color(stream: Any) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return bool(getattr(stream, "isatty", lambda: False)())


def _c(text: str, *styles: str, stream: Any = None) -> str:
    target = sys.stdout if stream is None else stream
    if not _supports_color(target):
        return text
    prefix = "".join(_ANSI[s] for s in styles if s in _ANSI)
    return f"{prefix}{text}{_ANSI['reset']}" if prefix else text

DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "coding-minimal": {
        "description": "Щоденний мінімальний профіль (MicroIndex + context7)",
        "enable": ["MicroIndex", "context7"],
    },
    "coding-strict": {
        "description": "Максимальна економія (лише MicroIndex; доки через ctx7 CLI)",
        "enable": ["MicroIndex"],
    },
    "web-debug": {
        "description": "Frontend / UI дебаг (MicroIndex + Chrome DevTools + context7)",
        "enable": ["MicroIndex", "chrome-devtools-mcp", "context7"],
    },
    "db-debug": {
        "description": "Робота з БД (MicroIndex + Postgres + Prisma)",
        "enable": ["MicroIndex", "postgres", "prisma-mcp-server"],
    },
    "full-debug": {
        "description": "Повний дебаг (MicroIndex + Chrome DevTools + Postgres + context7)",
        "enable": ["MicroIndex", "chrome-devtools-mcp", "postgres", "context7"],
    },
    "all": {
        "description": "Увімкнути всі налаштовані MCP-сервери",
        "enable": ["*"],
    },
}

KNOWN_SUBCOMMANDS = {"status", "list", "use", "enable", "disable", "save", "init"}


def resolve_config_path(config_path: Path) -> Path:
    """Expand user and resolve symlinks so atomic writes preserve symlinks."""
    expanded = config_path.expanduser()
    return expanded.resolve() if expanded.exists() or expanded.is_symlink() else expanded


def resolve_profiles_dir(profiles_dir: Path | None) -> Path:
    """Return expanded profiles directory from arg, env, or default."""
    if profiles_dir is not None:
        return profiles_dir.expanduser()
    env_dir = os.environ.get("MCP_PROFILES_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_PROFILES_DIR.expanduser()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _ensure_backup(resolved_config: Path) -> Path | None:
    backup = resolved_config.with_name(f"{resolved_config.name}.bak")
    if resolved_config.exists() and not backup.exists():
        shutil.copy2(resolved_config, backup)
        return backup
    return None


def _get_servers(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    servers = config.get("mcpServers")
    if not isinstance(servers, dict):
        raise ValueError("Target config does not contain a 'mcpServers' object")
    return servers


def _enabled_server_names(servers: dict[str, dict[str, Any]]) -> list[str]:
    return [name for name, cfg in servers.items() if not bool(cfg.get("disabled", False))]


def discover_profiles(profiles_dir: Path) -> dict[str, dict[str, Any]]:
    """Return mapping of profile_name -> metadata dict."""
    found: dict[str, dict[str, Any]] = {}
    if not profiles_dir.exists():
        return found

    for entry in sorted(profiles_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".json":
            try:
                data = _load_json(entry)
            except (OSError, ValueError):
                continue
            found[entry.stem] = {
                "kind": "toggle",
                "path": entry,
                "description": str(data.get("description", "")),
                "enable": list(data.get("enable", [])),
            }
        elif entry.is_dir() and (entry / "mcp_config.json").is_file():
            found[entry.name] = {
                "kind": "folder",
                "path": entry / "mcp_config.json",
                "description": "Повний конфіг (папка)",
                "enable": None,
            }
    return found


def _matching_profile(enabled: list[str], all_names: list[str], profiles: dict[str, dict[str, Any]]) -> str | None:
    enabled_set = set(enabled)
    all_set = set(all_names)
    for name, meta in profiles.items():
        if meta["kind"] != "toggle":
            continue
        target = meta["enable"]
        if "*" in target:
            if enabled_set == all_set:
                return name
        elif enabled_set == (set(target) & all_set):
            return name
    return None


def cmd_init(profiles_dir: Path, dry_run: bool = False) -> int:
    """Create default toggle profiles in ``profiles_dir`` without overwriting."""
    created: list[str] = []
    skipped: list[str] = []
    if not dry_run:
        profiles_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in DEFAULT_PROFILES.items():
        dest = profiles_dir / f"{name}.json"
        if dest.exists():
            skipped.append(name)
            continue
        if not dry_run:
            _atomic_write_json(dest, payload)
        created.append(name)

    print(_c(f"Profiles dir: {profiles_dir}", "cyan"))
    if created:
        print(_c(f"Created ({len(created)}): ", "green", "bold") + ", ".join(created))
    if skipped:
        print(_c(f"Already exist ({len(skipped)}): ", "gray") + ", ".join(skipped))
    return 0


def cmd_status(config_path: Path, profiles_dir: Path) -> int:
    resolved = resolve_config_path(config_path)
    if not resolved.exists():
        print(_c(f"Config not found: {resolved}", "red", stream=sys.stderr), file=sys.stderr)
        return 1

    config = _load_json(resolved)
    servers = _get_servers(config)
    enabled = _enabled_server_names(servers)
    disabled = [name for name in servers if name not in enabled]
    profiles = discover_profiles(profiles_dir)
    active = _matching_profile(enabled, list(servers.keys()), profiles)

    link_note = _c(f" (symlink -> {resolved})", "gray") if config_path.expanduser().is_symlink() else ""
    profile_label = _c(active, "green", "bold") if active else _c("custom", "yellow", "bold")
    enabled_str = _c(", ".join(enabled), "green") if enabled else _c("(none)", "gray")
    disabled_str = _c(", ".join(disabled), "gray") if disabled else _c("(none)", "gray")

    print(f"{_c('Config:', 'bold')}   {_c(str(config_path.expanduser()), 'cyan')}{link_note}")
    print(f"{_c('Profile:', 'bold')}  {profile_label}")
    print(f"{_c(f'Enabled ({len(enabled)}):', 'green', 'bold')}  {enabled_str}")
    print(f"{_c(f'Disabled ({len(disabled)}):', 'gray')} {disabled_str}")
    return 0


def cmd_list(config_path: Path, profiles_dir: Path) -> int:
    profiles = discover_profiles(profiles_dir)
    if not profiles:
        print(_c(f"No profiles found in {profiles_dir}. Run: mi-mcp init", "yellow"))
        return 0

    active: str | None = None
    resolved = resolve_config_path(config_path)
    if resolved.exists():
        try:
            servers = _get_servers(_load_json(resolved))
            active = _matching_profile(
                _enabled_server_names(servers), list(servers.keys()), profiles
            )
        except (OSError, ValueError):
            pass

    print(f"{_c('Profiles in', 'bold')} {_c(str(profiles_dir), 'cyan')}:")
    for name, meta in profiles.items():
        is_active = name == active
        marker = _c("*", "green", "bold") if is_active else " "
        padded_name = f"{name:<16}"
        name_str = _c(padded_name, "green", "bold") if is_active else _c(padded_name, "cyan")
        if meta["kind"] == "folder":
            detail = _c(f"[folder] {meta['path']}", "yellow")
        else:
            enable_list = ", ".join(meta["enable"])
            detail = _c(f"[{enable_list}]", "reset" if is_active else "gray")
        desc = _c(f" — {meta['description']}", "dim") if meta["description"] else ""
        print(f" {marker} {name_str} {detail}{desc}")
    return 0


def cmd_use(name: str, config_path: Path, profiles_dir: Path, dry_run: bool = False) -> int:
    profiles = discover_profiles(profiles_dir)
    if name not in profiles:
        available = ", ".join(profiles.keys()) if profiles else "(none — run 'mi-mcp init')"
        print(_c(f"Unknown profile '{name}'. Available: {available}", "red", stream=sys.stderr), file=sys.stderr)
        return 2

    resolved = resolve_config_path(config_path)
    if not resolved.exists():
        print(_c(f"Config not found: {resolved}", "red", stream=sys.stderr), file=sys.stderr)
        return 1

    meta = profiles[name]
    if meta["kind"] == "folder":
        src_config = _load_json(meta["path"])
        _get_servers(src_config)
        enabled = _enabled_server_names(src_config["mcpServers"])
        if dry_run:
            print(
                f"{_c('[dry-run]', 'yellow')} Would replace {resolved} from {meta['path']} "
                f"(enabled: {_c(', '.join(enabled), 'green')})"
            )
            return 0
        _ensure_backup(resolved)
        _atomic_write_json(resolved, src_config)
        print(
            f"{_c('Switched', 'green', 'bold')} to folder profile {_c(repr(name), 'cyan', 'bold')}. "
            f"Enabled ({len(enabled)}): {_c(', '.join(enabled), 'green')}"
        )
        return 0

    config = _load_json(resolved)
    servers = _get_servers(config)
    target_list: list[str] = meta["enable"]
    enable_all = "*" in target_list
    target_set = set(target_list)

    missing = [srv for srv in target_list if srv != "*" and srv not in servers]
    for srv, srv_cfg in servers.items():
        srv_cfg["disabled"] = False if (enable_all or srv in target_set) else True

    enabled = _enabled_server_names(servers)
    if dry_run:
        print(
            f"{_c('[dry-run]', 'yellow')} Would switch '{resolved}' to {_c(repr(name), 'cyan')}. "
            f"Enabled ({len(enabled)}): {_c(', '.join(enabled), 'green')}"
        )
    else:
        _ensure_backup(resolved)
        _atomic_write_json(resolved, config)
        print(
            f"{_c('Switched', 'green', 'bold')} to {_c(repr(name), 'cyan', 'bold')}. "
            f"Enabled ({len(enabled)}): {_c(', '.join(enabled), 'green')}"
        )

    if missing:
        print(_c(f"Warning: servers not in config: {', '.join(missing)}", "yellow", stream=sys.stderr), file=sys.stderr)
    return 0


def cmd_toggle(
    server_names: list[str],
    disable: bool,
    config_path: Path,
    dry_run: bool = False,
) -> int:
    resolved = resolve_config_path(config_path)
    if not resolved.exists():
        print(_c(f"Config not found: {resolved}", "red", stream=sys.stderr), file=sys.stderr)
        return 1

    config = _load_json(resolved)
    servers = _get_servers(config)
    unknown = [srv for srv in server_names if srv not in servers]
    if unknown:
        print(
            _c(
                f"Unknown server(s): {', '.join(unknown)}. Configured: {', '.join(servers.keys())}",
                "red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return 2

    for srv in server_names:
        servers[srv]["disabled"] = disable

    action = "disable" if disable else "enable"
    enabled = _enabled_server_names(servers)
    if dry_run:
        print(
            f"{_c('[dry-run]', 'yellow')} Would {action} {', '.join(server_names)}. "
            f"Enabled ({len(enabled)}): {_c(', '.join(enabled), 'green')}"
        )
        return 0

    _ensure_backup(resolved)
    _atomic_write_json(resolved, config)
    action_color = "yellow" if disable else "green"
    print(
        f"{_c('Updated', action_color, 'bold')} ({action}: {', '.join(server_names)}). "
        f"Enabled ({len(enabled)}): {_c(', '.join(enabled), 'green')}"
    )
    return 0


def cmd_save(
    name: str,
    config_path: Path,
    profiles_dir: Path,
    full: bool = False,
    description: str = "",
    dry_run: bool = False,
) -> int:
    resolved = resolve_config_path(config_path)
    if not resolved.exists():
        print(_c(f"Config not found: {resolved}", "red", stream=sys.stderr), file=sys.stderr)
        return 1

    config = _load_json(resolved)
    servers = _get_servers(config)

    if full:
        dest = profiles_dir / name / "mcp_config.json"
        if dry_run:
            print(f"{_c('[dry-run]', 'yellow')} Would save full config to {dest}")
            return 0
        _atomic_write_json(dest, config)
        print(f"{_c('Saved', 'green', 'bold')} full folder profile {_c(repr(name), 'cyan')} -> {_c(str(dest), 'gray')}")
        return 0

    enabled = _enabled_server_names(servers)
    dest = profiles_dir / f"{name}.json"
    payload: dict[str, Any] = {
        "description": description or f"Saved profile ({len(enabled)} servers)",
        "enable": enabled,
    }
    if dry_run:
        print(f"{_c('[dry-run]', 'yellow')} Would save toggle profile '{name}' ({', '.join(enabled)}) -> {dest}")
        return 0
    _atomic_write_json(dest, payload)
    print(
        f"{_c('Saved', 'green', 'bold')} profile {_c(repr(name), 'cyan')} "
        f"({_c(', '.join(enabled), 'green')}) -> {_c(str(dest), 'gray')}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mi-mcp",
        description="Switch Antigravity / IDE MCP server profiles quickly.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to mcp_config.json")
    parser.add_argument("--profiles-dir", type=Path, default=None, help="Directory with MCP profiles")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status", help="Show active MCP servers and matching profile")
    sub.add_parser("list", help="List available MCP profiles")
    sub.add_parser("init", help="Create default profiles in profiles-dir")

    p_use = sub.add_parser("use", help="Activate a profile")
    p_use.add_argument("profile", help="Profile name")

    p_en = sub.add_parser("enable", help="Enable one or more servers")
    p_en.add_argument("servers", nargs="+", help="Server names")

    p_dis = sub.add_parser("disable", help="Disable one or more servers")
    p_dis.add_argument("servers", nargs="+", help="Server names")

    p_save = sub.add_parser("save", help="Save current active setup as a profile")
    p_save.add_argument("profile", help="New profile name")
    p_save.add_argument("--full", action="store_true", help="Save full mcp_config.json into a profile folder")
    p_save.add_argument("--description", default="", help="Optional profile description")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # Support shorthand `mi-mcp <profile>` when first positional arg is not a subcommand.
    for idx, tok in enumerate(raw_args):
        if tok.startswith("-"):
            if tok in ("--config", "--profiles-dir") and idx + 1 < len(raw_args):
                continue
            continue
        if idx > 0 and raw_args[idx - 1] in ("--config", "--profiles-dir"):
            continue
        if tok not in KNOWN_SUBCOMMANDS:
            raw_args = raw_args[:idx] + ["use"] + raw_args[idx:]
        break

    parser = build_parser()
    args = parser.parse_args(raw_args)
    profiles_dir = resolve_profiles_dir(args.profiles_dir)

    cmd = args.command or "status"
    if cmd == "status":
        return cmd_status(args.config, profiles_dir)
    if cmd == "list":
        return cmd_list(args.config, profiles_dir)
    if cmd == "init":
        return cmd_init(profiles_dir, dry_run=args.dry_run)
    if cmd == "use":
        return cmd_use(args.profile, args.config, profiles_dir, dry_run=args.dry_run)
    if cmd == "enable":
        return cmd_toggle(args.servers, disable=False, config_path=args.config, dry_run=args.dry_run)
    if cmd == "disable":
        return cmd_toggle(args.servers, disable=True, config_path=args.config, dry_run=args.dry_run)
    if cmd == "save":
        return cmd_save(
            args.profile,
            args.config,
            profiles_dir,
            full=args.full,
            description=args.description,
            dry_run=args.dry_run,
        )
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
