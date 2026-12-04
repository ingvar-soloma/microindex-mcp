"""Python AST extractor using tree-sitter-python."""

from __future__ import annotations

import tree_sitter_python

from src.languages import TreeSitterExtractor


class PythonExtractor(TreeSitterExtractor):
    """AST extractor for Python (.py) files."""

    def __init__(self) -> None:
        super().__init__(
            name="python",
            extensions=(".py",),
            language_capsule=tree_sitter_python.language(),
        )
