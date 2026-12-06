"""AST-based code chunking primitives and base Tree-sitter extractor."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from tree_sitter import Language, Node, Parser


@dataclass(frozen=True, slots=True)
class CodeChunk:
    """Represents an AST-aligned snippet of source code."""

    file_path: str
    content: str
    node_type: str
    start_line: int  # 1-indexed inclusive
    end_line: int    # 1-indexed inclusive
    scope: str = ""


class BaseLanguageExtractor(ABC):
    """Interface that every language extractor must implement."""

    name: str = ""
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def extract(self, source: str, file_path: str, max_chars: int = 1500) -> list[CodeChunk]:
        """Split source code into AST-aligned chunks within max_chars."""


_MAJOR_NODE_MARKERS = (
    "function",
    "method",
    "class",
    "interface",
    "struct",
    "enum",
    "trait",
    "impl",
    "module",
    "namespace",
    "export",
    "decorated_definition",
)


def _is_major_definition(node_type: str) -> bool:
    lowered = node_type.lower()
    return any(marker in lowered for marker in _MAJOR_NODE_MARKERS)


class TreeSitterExtractor(BaseLanguageExtractor):
    """Generic recursive AST chunker backed by a Tree-sitter Language capsule."""

    def __init__(
        self,
        name: str,
        extensions: tuple[str, ...],
        language_capsule: Any,
        *,
        node_type_prefix: str = "",
        line_offset: int = 0,
    ) -> None:
        self.name = name
        self.extensions = extensions
        self._language = Language(language_capsule)
        self._parser = Parser(self._language)
        self._node_type_prefix = node_type_prefix
        self._line_offset = line_offset

    def _format_node_type(self, node_type: str) -> str:
        if self._node_type_prefix:
            return f"{self._node_type_prefix}:{node_type}"
        return node_type

    @staticmethod
    def _slice_node_text(source_bytes: bytes, node: Node) -> str:
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def _extract_node_name(source_bytes: bytes, node: Node) -> str:
        """Return the identifier name of a major AST definition node, if present."""
        for field in ("name", "declarator", "definition"):
            child = node.child_by_field_name(field)
            if child is not None:
                if child.type in ("identifier", "type_identifier", "property_identifier", "name"):
                    return source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace").strip()
                nested = child.child_by_field_name("name") or child.child_by_field_name("declarator")
                if nested is not None:
                    text = source_bytes[nested.start_byte : nested.end_byte].decode("utf-8", errors="replace").strip()
                    if text and len(text) <= 80:
                        return text
        for child in node.children:
            if child.type in ("identifier", "type_identifier", "property_identifier", "name"):
                text = source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace").strip()
                if text and len(text) <= 80:
                    return text
        return ""

    def _extract_scope(self, source_bytes: bytes, node: Node) -> str:
        """Build a compact 'Class::method' AST scope passport from enclosing definition nodes."""
        parts: list[str] = []
        current: Node | None = node
        while current is not None:
            if _is_major_definition(current.type):
                name = self._extract_node_name(source_bytes, current)
                if name and (not parts or parts[-1] != name):
                    parts.append(name)
            current = current.parent
        parts.reverse()
        return "::".join(parts)

    def _split_oversized_leaf(
        self,
        text: str,
        file_path: str,
        node_type: str,
        base_start_line: int,
        max_chars: int,
        scope: str = "",
    ) -> list[CodeChunk]:
        """Fallback line-safe splitter for single AST leaves exceeding max_chars."""
        lines = text.splitlines(keepends=True)
        chunks: list[CodeChunk] = []
        buf: list[str] = []
        buf_len = 0
        chunk_start = base_start_line
        current_line = base_start_line

        for line in lines:
            line_len = len(line)
            if line_len > max_chars:
                if buf:
                    content = "".join(buf).rstrip("\n")
                    if content.strip():
                        chunks.append(
                            CodeChunk(
                                file_path=file_path,
                                content=content,
                                node_type=self._format_node_type(node_type),
                                start_line=chunk_start,
                                end_line=current_line - 1,
                                scope=scope,
                            )
                        )
                    buf = []
                    buf_len = 0
                raw_line = line.rstrip("\n")
                for offset in range(0, len(raw_line), max_chars):
                    piece = raw_line[offset : offset + max_chars]
                    if piece.strip():
                        chunks.append(
                            CodeChunk(
                                file_path=file_path,
                                content=piece,
                                node_type=self._format_node_type(node_type),
                                start_line=current_line,
                                end_line=current_line,
                                scope=scope,
                            )
                        )
                current_line += 1
                chunk_start = current_line
                continue

            if buf and buf_len + line_len > max_chars:
                content = "".join(buf).rstrip("\n")
                if content.strip():
                    chunks.append(
                        CodeChunk(
                            file_path=file_path,
                            content=content,
                            node_type=self._format_node_type(node_type),
                            start_line=chunk_start,
                            end_line=current_line - 1,
                            scope=scope,
                        )
                    )
                buf = [line]
                buf_len = line_len
                chunk_start = current_line
            else:
                buf.append(line)
                buf_len += line_len
            current_line += 1

        if buf:
            content = "".join(buf).rstrip("\n")
            if content.strip():
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        content=content,
                        node_type=self._format_node_type(node_type),
                        start_line=chunk_start,
                        end_line=current_line - 1,
                        scope=scope,
                    )
                )
        return chunks

    def _collect_chunks_from_nodes(
        self,
        nodes: list[Node],
        source_bytes: bytes,
        file_path: str,
        max_chars: int,
    ) -> list[CodeChunk]:
        chunks: list[CodeChunk] = []
        buf_nodes: list[Node] = []
        buf_start_byte: int | None = None
        buf_end_byte: int | None = None
        buf_start_line: int = 0
        buf_end_line: int = 0

        def flush_buffer() -> None:
            nonlocal buf_nodes, buf_start_byte, buf_end_byte, buf_start_line, buf_end_line
            if not buf_nodes or buf_start_byte is None or buf_end_byte is None:
                return
            merged_text = source_bytes[buf_start_byte:buf_end_byte].decode("utf-8", errors="replace")
            if merged_text.strip():
                node_type = buf_nodes[0].type if len(buf_nodes) == 1 else f"{buf_nodes[0].type}_group"
                scope = self._extract_scope(source_bytes, buf_nodes[0])
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        content=merged_text,
                        node_type=self._format_node_type(node_type),
                        start_line=buf_start_line + 1 + self._line_offset,
                        end_line=buf_end_line + 1 + self._line_offset,
                        scope=scope,
                    )
                )
            buf_nodes = []
            buf_start_byte = None
            buf_end_byte = None
            buf_start_line = 0
            buf_end_line = 0

        for node in nodes:
            text = self._slice_node_text(source_bytes, node)
            if not text.strip():
                continue
            # Skip standalone punctuation / syntactic delimiters (e.g. '{', '}', ';', '<?php')
            if not node.is_named and len(text.strip()) <= 5:
                continue

            node_len = len(text)
            if node_len > max_chars:
                flush_buffer()
                named_or_meaningful = [
                    c for c in node.children if c.is_named or len(self._slice_node_text(source_bytes, c).strip()) > 5
                ]
                if named_or_meaningful and len(named_or_meaningful) > 1:
                    chunks.extend(
                        self._collect_chunks_from_nodes(
                            list(node.children),
                            source_bytes,
                            file_path,
                            max_chars,
                        )
                    )
                elif len(named_or_meaningful) == 1 and named_or_meaningful[0].children:
                    chunks.extend(
                        self._collect_chunks_from_nodes(
                            list(named_or_meaningful[0].children),
                            source_bytes,
                            file_path,
                            max_chars,
                        )
                    )
                else:
                    chunks.extend(
                        self._split_oversized_leaf(
                            text=text,
                            file_path=file_path,
                            node_type=node.type,
                            base_start_line=node.start_point[0] + 1 + self._line_offset,
                            max_chars=max_chars,
                            scope=self._extract_scope(source_bytes, node),
                        )
                    )
                continue

            # Keep non-trivial semantic definitions standalone so AST node_type stays crisp.
            if _is_major_definition(node.type) and node_len >= 80:
                flush_buffer()
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        content=text,
                        node_type=self._format_node_type(node.type),
                        start_line=node.start_point[0] + 1 + self._line_offset,
                        end_line=node.end_point[0] + 1 + self._line_offset,
                        scope=self._extract_scope(source_bytes, node),
                    )
                )
                continue

            # Merge small adjacent nodes (imports, comments, properties, short statements) up to max_chars.
            if buf_start_byte is not None:
                candidate_text = source_bytes[buf_start_byte : node.end_byte].decode(
                    "utf-8", errors="replace"
                )
                if len(candidate_text) <= max_chars:
                    buf_nodes.append(node)
                    buf_end_byte = node.end_byte
                    buf_end_line = max(buf_end_line, node.end_point[0])
                    continue
                flush_buffer()

            buf_nodes = [node]
            buf_start_byte = node.start_byte
            buf_end_byte = node.end_byte
            buf_start_line = node.start_point[0]
            buf_end_line = node.end_point[0]

        flush_buffer()
        return chunks

    def extract(self, source: str, file_path: str, max_chars: int = 1500) -> list[CodeChunk]:
        if not source.strip():
            return []
        source_bytes = source.encode("utf-8")
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        if len(source) <= max_chars and not root.children:
            return [
                CodeChunk(
                    file_path=file_path,
                    content=source.strip(),
                    node_type=self._format_node_type(root.type),
                    start_line=1 + self._line_offset,
                    end_line=max(1, len(source.splitlines())) + self._line_offset,
                )
            ]

        chunks = self._collect_chunks_from_nodes(
            list(root.children),
            source_bytes=source_bytes,
            file_path=file_path,
            max_chars=max_chars,
        )
        if not chunks and source.strip():
            return self._split_oversized_leaf(
                text=source,
                file_path=file_path,
                node_type=root.type,
                base_start_line=1 + self._line_offset,
                max_chars=max_chars,
            )
        return chunks
