"""Model pricing tables and USD cost estimation for Antigravity transcripts."""

from __future__ import annotations

from datetime import date

# Official Paid Tier pricing in USD per 1M tokens: (input_usd_per_1m, output_usd_per_1m)
# Cache read is billed at 0.10x of the input rate. Output price includes thinking tokens.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-4-carbon": (2.00, 10.00),
    "gemini-4-argon": (2.00, 10.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-3-flash-preview": (0.30, 2.50),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.1-pro-preview-customtools": (2.00, 12.00),
    "gemini-pro-orchestrator-g1-pro": (2.00, 12.00),
    "claude-opus-5-5": (5.00, 25.00),
    "claude-sonnet-5-5": (3.00, 15.00),
}

# Tiered pricing for prompts > threshold tokens: (threshold_tokens, (input_usd_per_1m, output_usd_per_1m))
LONG_CONTEXT_PRICING_PER_1M_USD: dict[str, tuple[int, tuple[float, float]]] = {
    "gemini-3.1-pro-preview": (200_000, (4.00, 18.00)),
    "gemini-3.1-pro-preview-customtools": (200_000, (4.00, 18.00)),
}

# Scheduled price transitions: (effective_date_inclusive, (input_usd_per_1m, output_usd_per_1m))
SCHEDULED_PRICING_UPDATES: dict[str, tuple[date, tuple[float, float]]] = {
    "gemini-4-carbon": (date(2026, 12, 1), (4.00, 20.00)),
    "gemini-4-argon": (date(2026, 12, 1), (4.00, 20.00)),
    "gemini-3.8-flash": (date(2027, 1, 1), (1.50, 7.50)),
    "gemini-3.6-flash": (date(2027, 1, 1), (1.50, 7.50)),
}

DEFAULT_PRICING_PER_1M_USD: tuple[float, float] = (0.75, 3.75)
CACHE_READ_MULTIPLIER = 0.10
OUTPUT_WEIGHT_MULTIPLIER = 5.0

_EFFORT_SUFFIXES = (
    "-tiered-high",
    "-tiered-medium",
    "-tiered-low",
    "-xhigh",
    "-high",
    "-medium",
    "-low",
    "-minimal",
)


def normalize_model_name(model: str) -> str:
    """Normalize a raw transcript model string by stripping prefix and effort suffixes."""
    norm = (model or "").removeprefix("models/").strip().lower()
    for suffix in _EFFORT_SUFFIXES:
        if norm.endswith(suffix):
            norm = norm[: -len(suffix)]
            break
    return norm


def is_known_model(model: str) -> bool:
    """Return True if the normalized model has an explicit pricing entry."""
    norm = normalize_model_name(model)
    return (
        norm in MODEL_PRICING_PER_1M_USD
        or norm in LONG_CONTEXT_PRICING_PER_1M_USD
        or norm in SCHEDULED_PRICING_UPDATES
    )


def get_model_pricing(
    model: str,
    on_date: date | None = None,
    prompt_tokens: int = 0,
) -> tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) for a model."""
    norm = normalize_model_name(model)
    long_ctx = LONG_CONTEXT_PRICING_PER_1M_USD.get(norm)
    if long_ctx is not None and prompt_tokens > long_ctx[0]:
        return long_ctx[1]

    check_date = on_date or date.today()
    scheduled = SCHEDULED_PRICING_UPDATES.get(norm)
    if scheduled is not None and check_date >= scheduled[0]:
        return scheduled[1]
    return MODEL_PRICING_PER_1M_USD.get(norm, DEFAULT_PRICING_PER_1M_USD)


def estimate_step_cost_usd(
    model: str,
    uncached_input_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
    on_date: date | None = None,
) -> float:
    """Estimate USD cost for one LLM call, billing cache reads at 0.10x input rate."""
    total_prompt = max(0, uncached_input_tokens) + max(0, cache_read_tokens)
    in_rate, out_rate = get_model_pricing(model, on_date=on_date, prompt_tokens=total_prompt)
    eff_in = max(0, uncached_input_tokens) + max(0, cache_read_tokens) * CACHE_READ_MULTIPLIER
    return (eff_in * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
