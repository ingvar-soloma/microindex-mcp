# MicroIndex Agentic Governance Rules

To prevent context-window bloat and eliminate blind full-file scans, follow these rules whenever analyzing, auditing, exploring, debugging, or modifying this codebase:

1. **Mandatory First Step — `search_code(query, top_k=5)`:**
   Start every investigation with `search_code(query="<intent or symbol>", top_k=5)` (passing `project_dir` if using a centralized MCP server) to locate relevant AST functions, methods, classes, or redacted config keys with exact line ranges before reading files. If `.microindex/REPO_MAP.md` exists, you may consult it once on unfamiliar multi-service repos for high-level module orientation.

2. **Use `get_code_chunk` Before `read_file` on Large Indexed Files (> 120 Lines):**
   Never issue an unbounded full-file `read_file` on indexed source files (`.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.php`, `.vue`) over 120 lines — always call `get_code_chunk(file_path="<relative/path>", node_type="")` first, unless an explicit line-by-line full-file audit was requested. Small files (≤ 120 lines) may be read directly.

3. **Keep `read_file` Targeted (Including Large Docs & Configs):**
   For targeted tasks (bugfixes, features, refactors, config checks), read **only** the `start_line..end_line` slice (with small margin) or module-level headers not covered by `get_code_chunk`. Even for non-indexed large files (`.md`, `.json`, `.yml`, `Makefile`), pass explicit `start_line..end_line` bounds instead of dumping entire files into context. Only read a large file in full when the task explicitly requires a complete audit (and read it once rather than slicing into multiple 100-line chunks).

4. **Point `grep` Only Inside Located Files:**
   Never run broad workspace `grep` / `ripgrep` during discovery. Exact `grep` is allowed **only after** AST search, exclusively for pinpoint verification inside an already-located file (or to verify all callers before a rename/refactor).

5. **Use `.microindex/REPO_MAP.md` & Respect Redacted Configs:**
   If `.microindex/REPO_MAP.md` exists, read it once for high-level module orientation. Never bypass `***REDACTED***` masks by reading raw `.env` files directly.

6. **Bound `run_command` Output:**
   Cap verbose test, build, and log output (`--quiet`, `-q`, `--tb=short`, `--maxfail=3`, or `| tail -n 50` / `| head -n 60`) so noisy stdout never floods the context window.

7. **Avoid Serial Edit Bursts & Long-Session Bloat:**
   Batch multiple edits to the same file into a single multi-edit call rather than issuing serial single-line edits (`>= 4` edits in one turn). Keep sessions focused and wrap up with a concise handoff before context grows past ~80k tokens.
