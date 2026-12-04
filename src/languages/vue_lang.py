"""Two-stage AST extractor for Vue Single-File Components (.vue)."""

from __future__ import annotations

import tree_sitter_html
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from src.languages import BaseLanguageExtractor, CodeChunk, TreeSitterExtractor


class VueExtractor(BaseLanguageExtractor):
    """Two-stage Vue 3 SFC extractor: tree-sitter-html + tree-sitter-typescript with line_offset."""

    name = "vue"
    extensions = (".vue",)

    def __init__(self) -> None:
        self._html_lang = Language(tree_sitter_html.language())
        self._html_parser = Parser(self._html_lang)
        self._html_helper = TreeSitterExtractor(
            name="vue_html",
            extensions=(".vue",),
            language_capsule=tree_sitter_html.language(),
            node_type_prefix="vue_template",
        )
        self._plain_splitter = TreeSitterExtractor(
            name="vue_plain",
            extensions=(".vue",),
            language_capsule=tree_sitter_html.language(),
        )

    @staticmethod
    def _tag_name(node: Node, source_bytes: bytes) -> str:
        for child in node.children:
            if child.type == "start_tag":
                for sub in child.children:
                    if sub.type == "tag_name":
                        return source_bytes[sub.start_byte : sub.end_byte].decode("utf-8", errors="replace").lower()
        return ""

    @staticmethod
    def _script_lang(node: Node, source_bytes: bytes) -> str:
        for child in node.children:
            if child.type == "start_tag":
                tag_text = source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace").lower()
                if 'lang="tsx"' in tag_text or "lang='tsx'" in tag_text or 'lang="jsx"' in tag_text or "lang='jsx'" in tag_text:
                    return "tsx"
        return "ts"

    def _extract_script_node(self, node: Node, source_bytes: bytes, file_path: str, max_chars: int) -> list[CodeChunk]:
        full_text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        if len(full_text) <= max_chars:
            return [
                CodeChunk(
                    file_path=file_path,
                    content=full_text,
                    node_type="vue_script",
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                )
            ]

        raw_node = next((child for child in node.children if child.type == "raw_text"), None)
        if raw_node is None:
            return self._plain_splitter._split_oversized_leaf(
                text=full_text,
                file_path=file_path,
                node_type="vue_script",
                base_start_line=node.start_point[0] + 1,
                max_chars=max_chars,
            )

        raw_text = source_bytes[raw_node.start_byte : raw_node.end_byte].decode("utf-8", errors="replace")
        line_offset = raw_node.start_point[0]
        lang = self._script_lang(node, source_bytes)
        capsule = (
            tree_sitter_typescript.language_tsx()
            if lang == "tsx"
            else tree_sitter_typescript.language_typescript()
        )
        ts_extractor = TreeSitterExtractor(
            name=f"vue_script_{lang}",
            extensions=(".tsx",) if lang == "tsx" else (".ts",),
            language_capsule=capsule,
            node_type_prefix="vue_script",
            line_offset=line_offset,
        )
        return ts_extractor.extract(raw_text, file_path=file_path, max_chars=max_chars)

    def _extract_template_node(
        self,
        node: Node,
        source_bytes: bytes,
        file_path: str,
        max_chars: int,
    ) -> list[CodeChunk]:
        full_text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        if len(full_text) <= max_chars:
            return [
                CodeChunk(
                    file_path=file_path,
                    content=full_text,
                    node_type="vue_template",
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                )
            ]
        return self._html_helper._collect_chunks_from_nodes(
            list(node.children),
            source_bytes=source_bytes,
            file_path=file_path,
            max_chars=max_chars,
        )

    def extract(self, source: str, file_path: str, max_chars: int = 1500) -> list[CodeChunk]:
        if not source.strip():
            return []
        source_bytes = source.encode("utf-8")
        tree = self._html_parser.parse(source_bytes)
        chunks: list[CodeChunk] = []

        for child in tree.root_node.children:
            if child.type == "script_element" or (child.type == "element" and self._tag_name(child, source_bytes) == "script"):
                chunks.extend(self._extract_script_node(child, source_bytes, file_path, max_chars))
            elif child.type == "template_element" or (
                child.type == "element" and self._tag_name(child, source_bytes) == "template"
            ):
                chunks.extend(self._extract_template_node(child, source_bytes, file_path, max_chars))
            elif child.type in ("style_element", "element"):
                text = source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace")
                if text.strip():
                    tag = self._tag_name(child, source_bytes) or child.type.replace("_element", "")
                    if len(text) <= max_chars:
                        chunks.append(
                            CodeChunk(
                                file_path=file_path,
                                content=text,
                                node_type=f"vue_{tag}",
                                start_line=child.start_point[0] + 1,
                                end_line=child.end_point[0] + 1,
                            )
                        )
                    else:
                        chunks.extend(
                            self._plain_splitter._split_oversized_leaf(
                                text=text,
                                file_path=file_path,
                                node_type=f"vue_{tag}",
                                base_start_line=child.start_point[0] + 1,
                                max_chars=max_chars,
                            )
                        )

        if not chunks and source.strip():
            return self._html_helper.extract(source, file_path=file_path, max_chars=max_chars)
        return chunks
