"""Unit tests for tools/mcp_profile.py."""

from __future__ import annotations

import json
from pathlib import Path

from tools.mcp_profile import main


def _write_sample_config(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mcpServers": {
            "MicroIndex": {"command": "python", "args": ["-u", "mcp_server.py"], "disabled": False},
            "context7": {"command": "npx", "args": ["-y", "mcp-remote"], "env": {"API": "secret"}, "disabled": True},
            "chrome-devtools-mcp": {"command": "npx", "args": ["-y", "chrome-devtools-mcp@latest"], "disabled": True},
            "postgres": {"command": "npx", "args": ["postgres://user:pass@localhost/db"], "disabled": True},
        }
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_init_creates_defaults_without_overwriting(tmp_path: Path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    custom = profiles / "coding-minimal.json"
    custom.write_text(json.dumps({"description": "custom", "enable": ["MicroIndex"]}), encoding="utf-8")

    rc = main(["--profiles-dir", str(profiles), "init"])
    assert rc == 0
    assert (profiles / "web-debug.json").exists()
    assert (profiles / "coding-strict.json").exists()
    # Existing profile was preserved
    assert json.loads(custom.read_text(encoding="utf-8"))["description"] == "custom"


def test_use_toggle_profile_preserves_symlink_and_secrets(tmp_path: Path):
    real_cfg = tmp_path / "config" / "mcp_config.json"
    _write_sample_config(real_cfg)
    symlink_cfg = tmp_path / "antigravity" / "mcp_config.json"
    symlink_cfg.parent.mkdir(parents=True)
    symlink_cfg.symlink_to(real_cfg)

    profiles = tmp_path / "profiles"
    main(["--profiles-dir", str(profiles), "init"])

    rc = main(["--config", str(symlink_cfg), "--profiles-dir", str(profiles), "use", "web-debug"])
    assert rc == 0
    assert symlink_cfg.is_symlink()

    updated = json.loads(real_cfg.read_text(encoding="utf-8"))["mcpServers"]
    assert updated["MicroIndex"]["disabled"] is False
    assert updated["context7"]["disabled"] is False
    assert updated["chrome-devtools-mcp"]["disabled"] is False
    assert updated["postgres"]["disabled"] is True
    # Secrets/env preserved
    assert updated["context7"]["env"] == {"API": "secret"}
    # Backup created
    assert (tmp_path / "config" / "mcp_config.json.bak").exists()


def test_shorthand_use_and_all_wildcard(tmp_path: Path):
    cfg = tmp_path / "mcp_config.json"
    _write_sample_config(cfg)
    profiles = tmp_path / "profiles"
    main(["--profiles-dir", str(profiles), "init"])

    rc = main(["--config", str(cfg), "--profiles-dir", str(profiles), "all"])
    assert rc == 0
    servers = json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]
    assert all(not v["disabled"] for v in servers.values())


def test_enable_disable_and_unknown_server(tmp_path: Path):
    cfg = tmp_path / "mcp_config.json"
    _write_sample_config(cfg)
    profiles = tmp_path / "profiles"

    assert main(["--config", str(cfg), "--profiles-dir", str(profiles), "enable", "postgres"]) == 0
    servers = json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]
    assert servers["postgres"]["disabled"] is False

    assert main(["--config", str(cfg), "--profiles-dir", str(profiles), "disable", "postgres"]) == 0
    servers = json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]
    assert servers["postgres"]["disabled"] is True

    assert main(["--config", str(cfg), "--profiles-dir", str(profiles), "enable", "nonexistent"]) == 2


def test_save_lightweight_and_folder_profile(tmp_path: Path):
    cfg = tmp_path / "mcp_config.json"
    _write_sample_config(cfg)
    profiles = tmp_path / "profiles"

    assert main(["--config", str(cfg), "--profiles-dir", str(profiles), "save", "my-setup"]) == 0
    saved = json.loads((profiles / "my-setup.json").read_text(encoding="utf-8"))
    assert saved["enable"] == ["MicroIndex"]

    assert main(["--config", str(cfg), "--profiles-dir", str(profiles), "save", "proj-a", "--full"]) == 0
    folder_cfg = profiles / "proj-a" / "mcp_config.json"
    assert folder_cfg.is_file()

    # Mutate folder config and switch to it
    data = json.loads(folder_cfg.read_text(encoding="utf-8"))
    data["mcpServers"]["postgres"]["disabled"] = False
    folder_cfg.write_text(json.dumps(data), encoding="utf-8")

    assert main(["--config", str(cfg), "--profiles-dir", str(profiles), "use", "proj-a"]) == 0
    live = json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]
    assert live["postgres"]["disabled"] is False


def test_dry_run_does_not_modify_config(tmp_path: Path):
    cfg = tmp_path / "mcp_config.json"
    _write_sample_config(cfg)
    before = cfg.read_text(encoding="utf-8")
    profiles = tmp_path / "profiles"
    main(["--profiles-dir", str(profiles), "init"])

    rc = main(["--config", str(cfg), "--profiles-dir", str(profiles), "--dry-run", "use", "all"])
    assert rc == 0
    assert cfg.read_text(encoding="utf-8") == before
