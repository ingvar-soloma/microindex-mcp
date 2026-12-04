# AI Agent Auto-Setup Protocol for `microindex-mcp`

> **Sharing this with your AI coding assistant?** Paste the prompt below into Claude Code, Cursor, Antigravity, Codex, or Gemini CLI inside your target project — it will set up everything end-to-end.

## Copy-Paste Prompt

```text
Set up microindex-mcp for my current project using <LOCAL | GLOBAL> mode:
1. Clone (or use existing) microindex-mcp at <PATH_TO_MICROINDEX_MCP> and run `make setup` if `.venv` does not exist.
2. Check which programming languages my current project uses. If any language is not yet in `src/languages/registry.py`, follow `templates/ADD_LANGUAGE_PROMPT.md` to add its Tree-sitter extractor first.
3. Index my current project with isolated storage:
   `<PATH_TO_MICROINDEX_MCP>/.venv/bin/python -u -m src.indexer --project "$(pwd)" --db-dir "$(pwd)/.lancedb_data"`
4. Add `.lancedb_data/` to my project's `.gitignore` (if not already present).
5. Configure the MCP server using `templates/mcp_config.example.json` (keep `PYTHONUNBUFFERED=1` and `-u`):
   - LOCAL (per-project): set `INDEXER_DATA_DIR` to `$(pwd)/.lancedb_data` in the project's MCP config (e.g. `.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`).
   - GLOBAL (centralized multi-project, zero bloat): register a single global `MicroIndex` server WITHOUT `INDEXER_DATA_DIR` (`centralized_global_mcp_zero_bloat`) and pass `project_dir="$(pwd)"` to `search_code` / `get_code_chunk`.
6. Install `templates/AGENT_RULES.md` and `templates/SKILL.md` into the appropriate project (local) or user-home (global) rules/skills directory for my IDE/agent.
7. Set up a `post-commit` git hook in `.git/hooks/post-commit` (if `.git/` exists; `chmod +x`) to run incremental re-indexing in the background after each commit.
8. Summarize the indexed file/chunk counts and verify `search_code` is ready.
```

---

## Machine-Actionable Setup Checklist (For AI Agents)

1. **Bootstrap shared runtime once:** if `<microindex_dir>/.venv` does not exist yet, ask the user to run `make -C <microindex_dir> setup` in their terminal (saves agent tokens and shows live download progress), or run it once without polling.
2. **Verify language coverage:** inspect `src/languages/registry.py` (`.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.php`, `.vue`). Add missing Tree-sitter extractors via [`templates/ADD_LANGUAGE_PROMPT.md`](ADD_LANGUAGE_PROMPT.md).
3. **Index target project cleanly:**
   ```bash
   <microindex_dir>/.venv/bin/python -u -m src.indexer \
     --project "<target_project>" \
     --db-dir "<target_project>/.lancedb_data"
   ```
4. **Keep target git clean:** ensure `.lancedb_data/` is in `<target_project>/.gitignore`.
5. **Register MCP stdio server (choose Local or Global):**
   See [`templates/mcp_config.example.json`](mcp_config.example.json) for ready-to-paste snippets (always keep `"PYTHONUNBUFFERED": "1"`, `"HF_HUB_OFFLINE": "1"`, and `"-u"`):
   - **Option A — Local (Per-Project):** register in the project-scoped config (`.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`) or as a named entry (`MicroIndex-<project>`) with `"INDEXER_DATA_DIR": "<target_project>/.lancedb_data"`.
   - **Option B — Global (Centralized Multi-Project, Zero Bloat):** register **one** global `MicroIndex` entry (`centralized_global_mcp_zero_bloat`) **without** `INDEXER_DATA_DIR`. Agents pass `project_dir="<target_project>"` to `search_code` and `get_code_chunk`.
6. **Enforce Agentic Governance (Local or Global):** copy [`templates/AGENT_RULES.md`](AGENT_RULES.md) and [`templates/SKILL.md`](SKILL.md) into the host's rules/skills paths:
   - **Local (per-project):**
     - **Claude Code:** append `AGENT_RULES.md` to `CLAUDE.md` | `.claude/skills/microindex-code-discovery/SKILL.md`
     - **Cursor:** `.cursor/rules/microindex.mdc` | `.cursor/skills/microindex-code-discovery/SKILL.md`
     - **Google Antigravity:** `.agent/rules/microindex.md` | `.agent/skills/microindex-code-discovery/SKILL.md`
     - **VS Code Copilot:** `.github/copilot-instructions.md` | `.github/skills/microindex-code-discovery/SKILL.md`
     - **Codex / Gemini CLI:** append to `AGENTS.md` or `GEMINI.md` | `.agents/skills/microindex-code-discovery/SKILL.md`
   - **Global (user-home, applies across all repos):**
     - **Claude Code:** append `AGENT_RULES.md` to `~/.claude/CLAUDE.md` | `~/.claude/skills/microindex-code-discovery/SKILL.md`
     - **Google Antigravity:** `~/.gemini/GEMINI.md` | `~/.gemini/antigravity/skills/microindex-code-discovery/SKILL.md`
     - **Codex / Gemini CLI:** append to `~/.codex/AGENTS.md` or `~/.gemini/GEMINI.md` | `~/.agents/skills/microindex-code-discovery/SKILL.md`
7. **Automate incremental re-indexing on commit (recommended):** if `<target_project>/.git` exists, create executable `<target_project>/.git/hooks/post-commit` (or append to an existing hook) so every commit refreshes `.lancedb_data` in the background:
   ```bash
   cat <<'EOF' > "<target_project>/.git/hooks/post-commit"
   #!/usr/bin/env bash
   PROJECT_ROOT="$(git rev-parse --show-toplevel)"
   HF_HUB_OFFLINE=1 "<microindex_dir>/.venv/bin/python" -u -m src.indexer \
     --project "$PROJECT_ROOT" \
     --db-dir "$PROJECT_ROOT/.lancedb_data" >/dev/null 2>&1 &
   EOF
   chmod +x "<target_project>/.git/hooks/post-commit"
   ```
