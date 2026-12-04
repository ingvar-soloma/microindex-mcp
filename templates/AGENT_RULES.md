# MicroIndex Agentic Governance Rules

To prevent context-window bloat and eliminate blind full-file scans, follow these 4 rules whenever analyzing, auditing, exploring, debugging, or modifying this codebase:

1. **Mandatory First Step — `search_code(query, top_k=5)`:**
   Start every investigation with `search_code(query="<intent or symbol>", top_k=5)` (passing `project_dir` if using a centralized MCP server) to locate relevant AST functions, methods, or classes with exact line ranges before reading files.

2. **Use `get_code_chunk` Before `read_file` on Large Indexed Files (> 120 Lines):**
   For known indexed source files > 120 lines, call `get_code_chunk(file_path="<relative/path>", node_type="")` first instead of reading the whole file. Small files (≤ 120 lines) and non-indexed files (e.g., `Makefile`, `pyproject.toml`, `.json`, `.md`, `.sh`, `.yml`) may be read directly.

3. **Keep `read_file` Targeted (No Artificial 100-Line Slicing):**
   For targeted tasks (bugfixes, features, refactors), read **only** the `start_line..end_line` slice (with small margin) or module-level headers not covered by `get_code_chunk`. Only read a large file in full when the task explicitly requires a line-by-line full-file/repo audit (and in that case, read it once rather than slicing it into multiple 100-line chunks).

4. **Point `grep` Only Inside Located Files:**
   Never run broad workspace `grep` / `ripgrep` during discovery. Exact `grep` is allowed **only after** AST search, exclusively for pinpoint verification inside an already-located file (or to verify all callers before a rename/refactor).
