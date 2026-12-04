"""Pluggable embedding providers for MicroIndex MCP.

Supports local offline sentence-transformers (default), Ollama, OpenAI / OpenAI-compatible
endpoints (OpenRouter, Azure, LM Studio, vLLM), and Google Gemini Embeddings.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return canonical provider identifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return active embedding model name."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings into normalized float vectors."""


def _is_hf_model_cached(model_name: str) -> bool:
    """Return True when a HuggingFace sentence-transformers model is cached locally."""
    if os.path.isdir(model_name):
        return True
    hub_dir = Path(
        os.getenv("HF_HUB_CACHE")
        or Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    )
    if not hub_dir.is_dir():
        return False
    repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    cache_folder = hub_dir / f"models--{repo_id.replace('/', '--')}"
    return (cache_folder / "snapshots").is_dir()


def _sanitize_url(url: str) -> str:
    """Strip query parameters from a URL before including it in error messages."""
    return url.split("?", 1)[0]


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Perform an HTTP POST with JSON payload using stdlib urllib."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    safe_url = _sanitize_url(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        err = RuntimeError(f"HTTP {exc.code} from {safe_url}: {detail}")
        setattr(err, "status_code", exc.code)
        raise err from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {safe_url}: {exc.reason}") from exc


class LocalEmbeddingProvider(EmbeddingProvider):
    """Local sentence-transformers embedding provider with offline cache support."""

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._model: Any = None
        self._dim: int | None = None

    @property
    def provider_name(self) -> str:
        return "local"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        model = self._load_model()
        if self._dim is None:
            dim = model.get_sentence_embedding_dimension()
            self._dim = int(dim) if dim is not None else len(self.embed(["probe"])[0])
        return self._dim

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        offline_forced = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
        cached = _is_hf_model_cached(self._model_name)
        print(
            f"[microindex] Loading local model '{self._model_name}' (first import may take a few seconds)...",
            file=sys.stderr,
            flush=True,
        )

        # Redirect stdout to stderr during model load so stdio MCP JSON-RPC is never polluted.
        with contextlib.redirect_stdout(sys.stderr):
            from sentence_transformers import SentenceTransformer

            if offline_forced or cached:
                try:
                    self._model = SentenceTransformer(self._model_name, local_files_only=True)
                    return self._model
                except Exception:
                    if offline_forced:
                        raise

            self._model = SentenceTransformer(self._model_name, local_files_only=False)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        with contextlib.redirect_stdout(sys.stderr):
            vectors = model.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        result = vectors.tolist()
        if result and self._dim is None:
            self._dim = len(result[0])
        return result


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Local Ollama HTTP embedding provider."""

    DEFAULT_MODEL = "nomic-embed-text"

    def __init__(self, model_name: str | None = None, base_url: str | None = None) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self._dim: int | None = None

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed(["dimension probe"])[0]
            self._dim = len(vec)
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            data = _http_post_json(
                f"{self._base_url}/api/embed",
                {"model": self._model_name, "input": texts},
            )
            embeddings = data.get("embeddings")
            if isinstance(embeddings, list) and len(embeddings) == len(texts):
                self._dim = len(embeddings[0])
                return [[float(x) for x in vec] for vec in embeddings]
        except RuntimeError as exc:
            # Only fall back to legacy /api/embeddings when /api/embed endpoint is unsupported.
            if getattr(exc, "status_code", None) not in (404, 405):
                raise

        # Fallback for older Ollama servers supporting /api/embeddings single-prompt endpoint.
        results: list[list[float]] = []
        for text in texts:
            data = _http_post_json(
                f"{self._base_url}/api/embeddings",
                {"model": self._model_name, "prompt": text},
            )
            vec = [float(x) for x in data["embedding"]]
            results.append(vec)
        if results:
            self._dim = len(results[0])
        return results


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI and OpenAI-compatible embeddings provider (OpenRouter, LM Studio, vLLM, Azure)."""

    DEFAULT_MODEL = "text-embedding-3-small"

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self._api_key and "api.openai.com" in self._base_url:
            raise ValueError("OPENAI_API_KEY is required when using the OpenAI embedding provider.")
        self._dim: int | None = None

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed(["dimension probe"])[0]
            self._dim = len(vec)
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        all_vectors: list[list[float]] = []
        batch_size = 64
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            data = _http_post_json(
                f"{self._base_url}/embeddings",
                {"model": self._model_name, "input": batch},
                headers=headers,
            )
            items = sorted(data["data"], key=lambda item: item["index"])
            for item in items:
                all_vectors.append([float(x) for x in item["embedding"]])

        if all_vectors:
            self._dim = len(all_vectors[0])
        return all_vectors


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini Embeddings provider via Generative Language REST API."""

    DEFAULT_MODEL = "gemini-embedding-2"

    def __init__(self, model_name: str | None = None, api_key: str | None = None) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        if not self._api_key:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for the Gemini embedding provider.")
        self._dim: int | None = None

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed(["dimension probe"])[0]
            self._dim = len(vec)
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model_path = (
            self._model_name
            if self._model_name.startswith("models/")
            else f"models/{self._model_name}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
        )
        headers = {"x-goog-api-key": self._api_key}

        all_vectors: list[list[float]] = []
        batch_size = 50
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            requests_payload = [
                {
                    "model": model_path,
                    "content": {"parts": [{"text": text}]},
                }
                for text in batch
            ]
            data = _http_post_json(url, {"requests": requests_payload}, headers=headers)
            for emb in data["embeddings"]:
                all_vectors.append([float(x) for x in emb["values"]])

        if all_vectors:
            self._dim = len(all_vectors[0])
        return all_vectors


SUPPORTED_PROVIDERS = ("local", "ollama", "openai", "gemini")


def create_embedding_provider(
    provider: str | None = None,
    model: str | None = None,
) -> EmbeddingProvider:
    """Instantiate an EmbeddingProvider from explicit args or environment variables."""
    resolved_provider = (
        provider
        or os.getenv("MICROINDEX_EMBEDDING_PROVIDER")
        or "local"
    ).strip().lower()
    resolved_model = (
        model
        if model not in (None, "")
        else os.getenv("MICROINDEX_EMBEDDING_MODEL") or None
    )

    if resolved_provider == "local":
        return LocalEmbeddingProvider(model_name=resolved_model)
    if resolved_provider == "ollama":
        return OllamaEmbeddingProvider(model_name=resolved_model)
    if resolved_provider == "openai":
        return OpenAIEmbeddingProvider(model_name=resolved_model)
    if resolved_provider == "gemini":
        return GeminiEmbeddingProvider(model_name=resolved_model)

    raise ValueError(
        f"Unsupported embedding provider '{resolved_provider}'. "
        f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
    )
