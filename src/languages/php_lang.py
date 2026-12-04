"""PHP AST extractor using tree-sitter-php."""

from __future__ import annotations

import tree_sitter_php

from src.languages import TreeSitterExtractor


class PHPExtractor(TreeSitterExtractor):
    """AST extractor for PHP (.php) files."""

    def __init__(self) -> None:
        super().__init__(
            name="php",
            extensions=(".php",),
            language_capsule=tree_sitter_php.language_php(),
        )
