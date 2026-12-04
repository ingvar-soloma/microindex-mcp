# MicroIndex Agentic Governance Rules

To prevent context-window bloat and eliminate blind full-file scans, follow these 4 rules strictly whenever exploring or modifying this codebase:

1. **Ban Broad `grep` and Full `read_file` During Discovery:**
   Never run broad workspace `grep` / `ripgrep` searches or read entire files before locating the relevant AST symbols through MicroIndex.

2. **Mandatory First Step — `search_code(query, top_k=5)`:**
   Start every investigation with `search_code(query="<intent or symbol>", top_k=5)` to retrieve only the top matching AST functions, methods, or classes with exact line ranges.

3. **Targeted Reads for Known Files — `get_code_chunk` or Exact Line Ranges:**
   When you already know the target file, call `get_code_chunk(file_path="<relative/path>", node_type="")` first, or read **only** the `start_line..end_line` range returned by `search_code`.

4. **Point `grep` Only Inside Located Files:**
   Exact `grep` is allowed **only after** AST search, exclusively for pinpoint verification inside an already-located file (or to verify all callers before a rename/refactor).
