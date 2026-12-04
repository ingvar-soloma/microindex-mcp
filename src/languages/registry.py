"""Extension-to-AST-extractor registry for MicroIndex MCP."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from src.languages import BaseLanguageExtractor
from src.languages.php_lang import PHPExtractor
from src.languages.python_lang import PythonExtractor
from src.languages.ts_js_lang import TSXExtractor, TypeScriptExtractor
from src.languages.vue_lang import VueExtractor

_T = TypeVar("_T", bound=BaseLanguageExtractor)

_EXTENSION_REGISTRY: dict[str, BaseLanguageExtractor] = {}


def register_extractor(extractor: BaseLanguageExtractor) -> BaseLanguageExtractor:
    """Register an instantiated language extractor for all of its declared extensions."""
    for ext in extractor.extensions:
        normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        _EXTENSION_REGISTRY[normalized] = extractor
    return extractor


def register_language(cls: type[_T]) -> type[_T]:
    """Class decorator that instantiates and registers a BaseLanguageExtractor."""
    register_extractor(cls())
    return cls


def get_extractor(file_path: str | Path) -> BaseLanguageExtractor | None:
    """Return the AST extractor matching file_path extension, or None if unsupported."""
    suffix = Path(file_path).suffix.lower()
    return _EXTENSION_REGISTRY.get(suffix)


def get_supported_extensions() -> set[str]:
    """Return all currently registered file extensions."""
    return set(_EXTENSION_REGISTRY.keys())


def list_registered_languages() -> dict[str, list[str]]:
    """Return a mapping of language name -> sorted extensions."""
    grouped: dict[str, list[str]] = {}
    for ext, extractor in sorted(_EXTENSION_REGISTRY.items()):
        grouped.setdefault(extractor.name, []).append(ext)
    return grouped


def _register_builtin_languages() -> None:
    for extractor in (
        PythonExtractor(),
        TypeScriptExtractor(),
        TSXExtractor(),
        PHPExtractor(),
        VueExtractor(),
    ):
        register_extractor(extractor)


_register_builtin_languages()
