# End-to-End Task Benchmark (`make e2e-eval`)

The E2E evaluation harness ([`benchmarks/run_e2e_eval.py`](../benchmarks/run_e2e_eval.py)) measures real coding-agent task completion in clean, isolated `git worktree` checkouts, comparing **`rg + Targeted (±30L)`** against **`microindex-mcp`** (AST + BM25 hybrid retrieval, `.microindex/REPO_MAP.md`, and sectional doc/config chunks).

---

## Metrics Measured

Each trial runs an autonomous tool-calling loop inside an isolated worktree and evaluates both deterministic Python assertions (`validator_python`) and targeted `pytest` suites (`validator_pytest`). Reports aggregate overall numbers and split them by task group (`multi_file_code` vs. `ast_blindspot`):

- **`pass@1`**: percentage of trials passing all validators and `expected_min_files_changed` without runtime errors.
- **Total Session Tokens**: cumulative input + output tokens across all turns in a trial.
- **Peak Context**: maximum single-turn input token count reached during the session.
- **Turns Count**: number of agent-to-model round trips until completion (capped at `max_turns`).
- **Wall-Clock Time & Index Time**: end-to-end trial runtime and MicroIndex indexing overhead (in seconds).
- **Est. USD**: estimated API cost per trial based on model pricing (with cache-read discounts where applicable).

---

## Quickstart (`make e2e-eval`)

### 1. Offline Dry-Run Smoke Test ($0 API Cost)

Verify the worktree lifecycle, indexing, tool dispatch, and report generation offline using the built-in `mock` provider:

```bash
make e2e-eval E2E_AGENT_PROVIDER=mock E2E_REPEATS=1
```

### 2. Real LLM Evaluation

With `E2E_AGENT_PROVIDER=auto` (the default), the runner checks `GEMINI_API_KEY` / `GOOGLE_API_KEY`, then `OPENAI_API_KEY`, then `ANTHROPIC_API_KEY`. You can also select a provider and model explicitly:

```bash
# Google Gemini (default: gemini-3.8-flash)
GEMINI_API_KEY=... make e2e-eval E2E_AGENT_PROVIDER=gemini

# OpenAI (default: gpt-4o-mini)
OPENAI_API_KEY=... make e2e-eval E2E_AGENT_PROVIDER=openai E2E_AGENT_MODEL=gpt-4o-mini

# Anthropic (default: claude-sonnet-5-5)
ANTHROPIC_API_KEY=... make e2e-eval E2E_AGENT_PROVIDER=anthropic

# Local Ollama (default: qwen2.5-coder:14b)
make e2e-eval E2E_AGENT_PROVIDER=ollama E2E_AGENT_MODEL=qwen2.5-coder:14b
```

### 3. Subset, Single-Mode & Ablation Runs

```bash
# Run specific tasks with 1 repeat
make e2e-eval E2E_TASK_IDS=code_01_pricing_model_tier,blindspot_01_config_ide_profiles E2E_REPEATS=1

# Run only microindex mode without .microindex/REPO_MAP.md injection
make e2e-eval E2E_MODES=microindex E2E_NO_REPO_MAP=1
```

### 4. Direct CLI Invocation (Advanced Flags)

For custom turn caps, sampling settings, pricing overrides, or explicit output paths, invoke [`benchmarks/run_e2e_eval.py`](../benchmarks/run_e2e_eval.py) directly:

```bash
.venv/bin/python -u benchmarks/run_e2e_eval.py \
  --project . \
  --tasks benchmarks/e2e_tasks.json \
  --modes rg,microindex \
  --repeats 2 \
  --agent-provider openai \
  --agent-model gpt-4o-mini \
  --max-turns 12 \
  --temperature 0.0 \
  --timeout 120 \
  --input-price-per-1m 0.15 \
  --output-price-per-1m 0.60 \
  --report-dir benchmarks/reports
```

---

## Supported Agent Providers & Default Models

| Provider (`--agent-provider`) | Default Model | Required / Optional Env Vars | Notes |
| --- | --- | --- | --- |
| `auto` *(default)* | *(depends on key)* | `GEMINI_API_KEY` / `GOOGLE_API_KEY` → `OPENAI_API_KEY` → `ANTHROPIC_API_KEY` | Resolves first available cloud API key |
| `gemini` | `gemini-3.8-flash` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Gemini `generateContent` tool-calling API |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | Works with OpenAI and compatible endpoints |
| `anthropic` | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` | Anthropic Messages tool-use API |
| `ollama` | `qwen2.5-coder:14b` | `OLLAMA_BASE_URL` *(default `http://localhost:11434`)* | Local Ollama `/api/chat` tool-calling |
| `mock` | `mock-sim-v1` | *(none)* | Deterministic offline simulation for dry-runs |

---

## Makefile Variables & CLI Flags

### Makefile Variables (`make e2e-eval`)

| Variable | Default | CLI Equivalent | Description |
| --- | --- | --- | --- |
| `E2E_TASKS` | `benchmarks/e2e_tasks.json` | `--tasks` | Path to E2E task suite JSON |
| `E2E_MODES` | `rg,microindex` | `--modes` | Comma-separated evaluation modes (`rg`, `microindex`) |
| `E2E_REPEATS` | `2` | `--repeats` | Number of repeats per task per mode |
| `E2E_AGENT_PROVIDER` | `auto` | `--agent-provider` | Agent LLM provider (`auto`, `gemini`, `openai`, `anthropic`, `ollama`, `mock`) |
| `E2E_AGENT_MODEL` | *(empty)* | `--agent-model` | Override default model for the selected agent provider |
| `E2E_TASK_IDS` | *(empty)* | `--task-ids` | Optional comma-separated subset of task IDs |
| `E2E_GIT_REF` | `HEAD` | `--git-ref` | Git ref/branch/commit checked out into each worktree |
| `E2E_NO_REPO_MAP` | `0` | `--no-repo-map` | Set to `1` to disable `.microindex/REPO_MAP.md` injection |
| `PROVIDER` | `local` | `--embed-provider` | MicroIndex embedding provider (`local`, `ollama`, `openai`, `gemini`) |
| `MODEL` | *(empty)* | `--embed-model` | Optional MicroIndex embedding model override |

### Additional CLI-Only Flags (`benchmarks/run_e2e_eval.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--project` | `.` | Git repository root to evaluate |
| `--max-turns` | *(per task)* | Override `max_turns` across all tasks |
| `--temperature` | `0.0` | Agent sampling temperature |
| `--timeout` | `120` | HTTP request timeout in seconds |
| `--input-price-per-1m` | *(model default)* | Override input cost in USD per 1M tokens |
| `--output-price-per-1m` | *(model default)* | Override output cost in USD per 1M tokens |
| `--report-dir` | `benchmarks/reports` | Directory where Markdown and JSON reports are saved |
| `--json-out` | *(auto)* | Explicit output path for JSON report |
| `--md-out` | *(auto)* | Explicit output path for Markdown report |
| `--no-save` | `false` | Print summary table without writing report files |

---

## Built-in Task Suite (`benchmarks/e2e_tasks.json`)

The default suite ([`benchmarks/e2e_tasks.json`](../benchmarks/e2e_tasks.json)) contains **7 tasks** split across multi-file code changes and AST blind spots (configs, Markdown docs, and JSON schemas):

| Task ID | Group | Category | Target Files | Max Turns |
| --- | --- | --- | --- | --- |
| `code_01_pricing_model_tier` | `multi_file_code` | `multi_file_code` | `tools/ag_analytics/pricing.py`, `tools/ag_analytics/cli.py`, `tests/test_ag_analytics.py` | `14` |
| `code_02_config_redaction_prefix` | `multi_file_code` | `multi_file_code` | `src/config_indexer.py`, `src/indexer.py`, `tests/test_doc_config_chunking.py` | `14` |
| `code_03_repo_map_stats_footer` | `multi_file_code` | `multi_file_code` | `src/repo_map.py`, `src/indexer.py`, `tests/test_v2_hybrid.py` | `14` |
| `code_04_ag_max_cost_filter` | `multi_file_code` | `multi_file_code` | `tools/ag_analytics/metrics.py`, `tools/ag_analytics/batch.py`, `tools/ag_analytics/cli.py`, `tests/test_ag_analytics.py` | `16` |
| `blindspot_01_config_ide_profiles` | `ast_blindspot` | `ast_blindspot_config` | `templates/ide-configs/antigravity.json`, `templates/ide-configs/claude-code.json`, `templates/ide-configs/cursor.json`, `Makefile` | `12` |
| `blindspot_02_docs_cli_and_ide` | `ast_blindspot` | `ast_blindspot_docs` | `docs/cli-output-compression.md`, `templates/ide-configs/README.md` | `10` |
| `blindspot_03_schema_queries_and_sync` | `ast_blindspot` | `ast_blindspot_schema` | `benchmarks/queries_polyglot.json`, `templates/mcp_config.example.json` | `10` |

### Task JSON Schema

Each entry in a task JSON file defines:

- `id` (string): unique task identifier.
- `category` (string) & `group` (string): reporting category and group (`multi_file_code` or `ast_blindspot`).
- `title` (string) & `prompt` (string): task title and exact instructions sent to the agent.
- `target_files` (list of strings): expected files touched by the task.
- `max_turns` (int): per-task turn budget.
- `expected_min_files_changed` (int): minimum modified/created files required to pass.
- `validator_python` (string): Python snippet executed inside the worktree after the agent finishes.
- `validator_pytest` (list of strings): pytest targets executed inside the worktree after `validator_python`.

---

## Worktree Isolation, Mode Toolsets & Reports

- **Clean `git worktree` isolation**: Every `(task, mode, repeat)` trial checks out `--git-ref` (default `HEAD`) into a temporary detached `git worktree` and removes it once validated. Uncommitted changes in your main working tree are not included unless committed first (or referenced via `--git-ref`).
- **Mode toolsets (`WorktreeToolkit`)**:
  - **`rg` mode**: `list_files`, `rg_search` (repo-wide ripgrep), `read_lines`, `edit_file`, `write_file`, `run_command`.
  - **`microindex` mode**: `search_code` (AST + BM25 hybrid + doc/config sections), `get_code_chunk` (with `summary_only` support), `rg_search` (scoped to a located file/subdirectory), `read_lines`, `edit_file`, `write_file`, `run_command` — plus `.microindex/REPO_MAP.md` injected into the system prompt unless `--no-repo-map` is set.
- **Saved reports**: Unless `--no-save` is passed, reports are written automatically to:
  ```text
  benchmarks/reports/<project>/<version>/e2e_<provider>__<model>_<timestamp>.md
  benchmarks/reports/<project>/<version>/e2e_<provider>__<model>_<timestamp>.json
  ```

---

## Offline Unit Tests

To run the offline unit tests for the E2E evaluation harness and task suite:

```bash
.venv/bin/pytest -v tests/test_e2e_eval.py
```
