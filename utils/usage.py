"""Token usage helpers shared across all agent nodes."""

from agents.state import AgentState, TokenUsage

# claude-sonnet-4-6 pricing (per 1M tokens, USD)
_INPUT_COST_PER_M = 3.0
_OUTPUT_COST_PER_M = 15.0


def accumulate(state: AgentState, response) -> TokenUsage:
    """Merge token counts from an LLM response into state's running total."""
    meta = getattr(response, "usage_metadata", None) or {}
    prev = state.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    return {
        "input_tokens":  prev["input_tokens"]  + meta.get("input_tokens", 0),
        "output_tokens": prev["output_tokens"] + meta.get("output_tokens", 0),
    }


def cost_usd(usage: TokenUsage) -> float:
    return (
        usage["input_tokens"]  / 1_000_000 * _INPUT_COST_PER_M +
        usage["output_tokens"] / 1_000_000 * _OUTPUT_COST_PER_M
    )
