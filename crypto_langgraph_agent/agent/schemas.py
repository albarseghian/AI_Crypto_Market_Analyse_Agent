"""Pydantic structured-output schemas for ChatOllama synthesis."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RankedBuyRationale(BaseModel):
    """Structured explanation for a validated, ranked BUY opportunity."""

    rank: str = Field(description="Explicit buy rank badge such as '#1', '#2', '#3'.")
    coin: str = Field(description="Ticker symbol such as 'BTC' or 'SOL'.")
    tier: str = Field(description="Conviction tier: 'Strong Buy', 'Moderate Buy', or 'Speculative Buy'.")
    entry_price: float = Field(description="Current spot entry price in USD.")
    rationale: str = Field(
        description="1-2 concise sentences explaining why this coin is ranked here (and why it outranks lower picks)."
    )
    key_catalyst: str = Field(
        description="Key technical indicator or momentum catalyst (e.g., RSI, MACD histogram, EMA trend, or BuyScore)."
    )


class SellRecommendation(BaseModel):
    """Coin flagged for SELL or exposure reduction."""

    coin: str = Field(description="Ticker symbol such as 'XRP' or 'ADA'.")
    reason: str = Field(description="Concise 1-sentence reason to sell or reduce exposure.")


class KeepNote(BaseModel):
    """Coin classified as KEEP (hold / wait for confirmation)."""

    coin: str = Field(description="Ticker symbol such as 'ETH' or 'BNB'.")
    note: str = Field(description="Brief note explaining why holding/waiting is warranted (including any risk guard note).")


class CryptoAdvisoryBrief(BaseModel):
    """Complete structured daily crypto advisory brief synthesized by ChatOllama."""

    market_summary: str = Field(
        description="2-3 sentences summarizing the overall 10-coin crypto market regime, breadth, and volatility."
    )
    ranked_buy_rationale: list[RankedBuyRationale] = Field(
        default_factory=list,
        description="Ordered list matching '#1', '#2', ... validated BUY picks; empty list if 0 validated BUYs.",
    )
    sell_recommendations: list[SellRecommendation] = Field(
        default_factory=list,
        description="Coins recommended to SELL or reduce exposure on and why.",
    )
    keep_list: list[KeepNote] = Field(
        default_factory=list,
        description="Coins recommended to KEEP/hold with brief notes.",
    )
    daily_action_checklist: list[str] = Field(
        description="Exactly 3 concrete, actionable bullet points for today's portfolio execution."
    )
    risk_disclaimer: str = Field(
        description="1 sentence noting that ML and LLM signals are probabilistic estimates, not guaranteed financial returns."
    )
