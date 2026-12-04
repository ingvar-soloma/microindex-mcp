"""TypeScript and JavaScript AST extractors using tree-sitter-typescript."""

from __future__ import annotations

import tree_sitter_typescript

from src.languages import TreeSitterExtractor


class TypeScriptExtractor(TreeSitterExtractor):
    """AST extractor for .ts, .js, .mjs, and .cjs files."""

    def __init__(self) -> None:
        super().__init__(
            name="typescript",
            extensions=(".ts", ".js", ".mjs", ".cjs"),
            language_capsule=tree_sitter_typescript.language_typescript(),
        )


class TSXExtractor(TreeSitterExtractor):
    """AST extractor for .tsx and .jsx files."""

    def __init__(self) -> None:
        super().__init__(
            name="tsx",
            extensions=(".tsx", ".jsx"),
            language_capsule=tree_sitter_typescript.language_tsx(),
        )
