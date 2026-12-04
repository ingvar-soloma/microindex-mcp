"""Retrieval candidate fusion, score normalization, and token-budget pruning."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence


@dataclass(slots=True)
class CandidateChunk:
    """Represents a retrieved AST code chunk scored before final context packing."""

    chunk_id: str
    file_path: str
    node_type: str
    content: str
    vector_score: float
    lexical_score: float = 0.0
    estimated_tokens: int = 0
    fused_score: float = 0.0


def normalize_score_distribution(scores: Sequence[float]) -> list[float]:
    """Min-max normalize candidate scores into [0.0, 1.0] without dividing by zero."""
    if not scores:
        return []
    min_val = min(scores)
    max_val = max(scores)
    spread = max_val - min_val
    if math.isclose(spread, 0.0, abs_tol=1e-9):
        return [1.0 if s > 0.0 else 0.0 for s in scores]
    return [(s - min_val) / spread for s in scores]


def compute_lexical_overlap(query: str, content: str, file_path: str) -> float:
    """Compute lightweight identifier overlap score between query tokens and chunk text."""
    query_terms = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
    }
    if not query_terms:
        return 0.0
    haystack = f"{file_path}\n{content}".lower()
    matched = sum(1 for term in query_terms if term in haystack)
    return matched / len(query_terms)


def fuse_retrieval_scores(
    candidates: list[CandidateChunk],
    query: str,
    *,
    vector_weight: float = 0.75,
    lexical_weight: float = 0.25,
) -> list[CandidateChunk]:
    """Combine normalized dense cosine similarity and identifier overlap into fused_score."""
    if not candidates:
        return []

    raw_vec = [c.vector_score for c in candidates]
    raw_lex = [compute_lexical_overlap(query, c.content, c.file_path) for c in candidates]
    norm_vec = normalize_score_distribution(raw_vec)
    norm_lex = normalize_score_distribution(raw_lex)

    for cand, v_norm, l_raw, l_norm in zip(candidates, norm_vec, raw_lex, norm_lex, strict=True):
        cand.lexical_score = round(l_raw, 4)
        cand.fused_score = round(vector_weight * v_norm + lexical_weight * l_norm, 4)

    return sorted(candidates, key=lambda item: item.fused_score, reverse=True)


def trim_chunks_to_token_budget(
    ranked_chunks: Sequence[CandidateChunk],
    max_token_budget: int = 1800,
) -> list[CandidateChunk]:
    """Greedily pack highest-ranked AST chunks without exceeding max_token_budget."""
    selected: list[CandidateChunk] = []
    consumed_tokens = 0

    for chunk in ranked_chunks:
        token_cost = chunk.estimated_tokens or max(1, len(chunk.content) // 4)
        if selected and consumed_tokens + token_cost > max_token_budget:
            continue
        if token_cost > max_token_budget and not selected:
            selected.append(chunk)
            break
        selected.append(chunk)
        consumed_tokens += token_cost

    return selected


class HybridReranker:
    """Reranks AST candidate chunks and enforces strict context-window token budgets."""

    def __init__(self, vector_weight: float = 0.75, lexical_weight: float = 0.25) -> None:
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight

    def rerank_candidates(
        self,
        query: str,
        candidates: list[CandidateChunk],
        *,
        top_k: int = 5,
        max_token_budget: int = 1800,
    ) -> list[CandidateChunk]:
        fused = fuse_retrieval_scores(
            candidates,
            query=query,
            vector_weight=self.vector_weight,
            lexical_weight=self.lexical_weight,
        )
        budgeted = trim_chunks_to_token_budget(fused, max_token_budget=max_token_budget)
        return budgeted[: max(1, top_k)]
