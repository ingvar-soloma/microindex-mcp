# Contributing to `microindex-mcp`

Contributions, language extractors, and benchmark suites are welcome! Adding a new language takes ~15 lines of Python thanks to `TreeSitterExtractor`.

---

## Option A: Generate a New Language with an AI Prompt (Fastest)

If you use Claude Code, Cursor, Antigravity, or Codex, copy the ready-to-use prompt from [`templates/ADD_LANGUAGE_PROMPT.md`](templates/ADD_LANGUAGE_PROMPT.md), fill in your language name and Tree-sitter PyPI package, and let your agent scaffold and verify it in seconds.

---

## Option B: Add a New Language Manually (Example: Go)

### 1. Add the Tree-sitter Grammar Dependency
Add the grammar package (e.g. `tree-sitter-go>=0.23.0`) to `dependencies` in `pyproject.toml`, then install it:

```bash
uv pip install --python .venv/bin/python tree-sitter-go
```

### 2. Create `src/languages/go_lang.py`
Subclass `TreeSitterExtractor` and pass the language capsule from `tree_sitter_<lang>.language()`:

```python
"""Go AST extractor using tree-sitter-go."""

from __future__ import annotations

import tree_sitter_go

from src.languages import TreeSitterExtractor


class GoExtractor(TreeSitterExtractor):
    """AST extractor for Go (.go) files."""

    def __init__(self) -> None:
        super().__init__(
            name="go",
            extensions=(".go",),
            language_capsule=tree_sitter_go.language(),
        )
```

> **Tip:** For multi-file-format grammars (like `.vue` or `.svelte`), inspect [`src/languages/vue_lang.py`](src/languages/vue_lang.py) for an example of two-stage parsing with `line_offset`.

### 3. Register the Extractor in `src/languages/registry.py`
Import `GoExtractor` and add it inside `_register_builtin_languages()`:

```python
from src.languages.go_lang import GoExtractor

def _register_builtin_languages() -> None:
    for extractor in (
        PythonExtractor(),
        TypeScriptExtractor(),
        TSXExtractor(),
        PHPExtractor(),
        VueExtractor(),
        GoExtractor(),
    ):
        register_extractor(extractor)
```

### 4. Add a Quality Gate Test in `tests/`
Add a test verifying extension resolution, chunk size bounds (`<= 1500` chars), and accurate 1-indexed `start_line..end_line`:

```python
def test_go_extractor_chunks() -> None:
    extractor = get_extractor("service/billing.go")
    assert extractor is not None
    chunks = extractor.extract(
        "package billing\n\nfunc Charge(amount int) bool {\n\treturn amount > 0\n}\n",
        file_path="service/billing.go",
    )
    assert chunks
    assert all(len(c.content) <= 1500 for c in chunks)
```

### 5. Run Verification
Run the test suite and benchmark before opening a PR:

```bash
make test
make bench
```
