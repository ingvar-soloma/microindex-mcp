# Quick AI Prompt: Add a New Tree-sitter Language to `microindex-mcp`

Copy and paste this prompt into your AI coding assistant (Claude Code, Cursor, Antigravity, Codex, etc.), replacing `<LANGUAGE>`, `<EXTENSIONS>`, and `<TREE_SITTER_PACKAGE>`:

```text
Add full AST chunking support for <LANGUAGE> (extensions: <EXTENSIONS>, e.g. `.go` / `.rs` / `.java`) to `microindex-mcp`:

1. Inspect `src/languages/__init__.py`, `src/languages/python_lang.py`, and `src/languages/registry.py` first so you match the exact `TreeSitterExtractor` pattern.
2. Add `<TREE_SITTER_PACKAGE>` (e.g. `tree-sitter-go>=0.23.0`) to `dependencies` in `pyproject.toml`, and install it into `.venv` (`uv pip install --python .venv/bin/python <TREE_SITTER_PACKAGE>`).
3. Create `src/languages/<lang>_lang.py` defining `<Lang>Extractor(TreeSitterExtractor)` using `tree_sitter_<lang>.language()` (check the package's exported `language*()` function if the grammar exposes multiple dialects like Java/C#/Ruby/Rust).
4. Import and register `<Lang>Extractor()` inside `_register_builtin_languages()` in `src/languages/registry.py`.
5. Add a unit check in `tests/test_indexing_gates.py` (or a dedicated test) verifying that a sample `<LANGUAGE>` snippet produces AST chunks (`<= 1500` chars per chunk, accurate `start_line..end_line`, valid `node_type`) and that `get_extractor("sample.<ext>")` resolves it.
6. Verify with a quick Python import/extract smoke command and show me the `pytest` command to run.
```

## Common Tree-sitter PyPI Packages

| Language | PyPI Package | Extensions | Grammar Entrypoint |
|---|---|---|---|
| Go | `tree-sitter-go` | `.go` | `tree_sitter_go.language()` |
| Rust | `tree-sitter-rust` | `.rs` | `tree_sitter_rust.language()` |
| Java | `tree-sitter-java` | `.java` | `tree_sitter_java.language()` |
| C# | `tree-sitter-c-sharp` | `.cs` | `tree_sitter_c_sharp.language()` |
| Ruby | `tree-sitter-ruby` | `.rb` | `tree_sitter_ruby.language()` |
| Kotlin | `tree-sitter-kotlin` | `.kt`, `.kts` | `tree_sitter_kotlin.language()` |
| C / C++ | `tree-sitter-cpp` | `.c`, `.h`, `.cpp`, `.hpp` | `tree_sitter_cpp.language()` |
| SQL | `tree-sitter-sql` | `.sql` | `tree_sitter_sql.language()` |
