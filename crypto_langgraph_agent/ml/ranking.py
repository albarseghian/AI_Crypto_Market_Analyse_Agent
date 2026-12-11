"""Composite Buy Opportunity Scorer (0–100) and Market-Wide / Validated BUY Ranker."""

from __future__ import annotations

from typing import Any

import numpy as np

EPSILON_VOL = 0.5  # Minimum volatility floor (%) for risk-adjusted momentum denominator


def assign_buy_tier(buy_score: float, p_buy: float) -> str:
    """Assign human-readable conviction tier to a validated BUY candidate."""
    if buy_score >= 68.0 or (buy_score >= 64.0 and p_buy >= 0.65):
        return "Strong Buy"
    if buy_score >= 55.0:
        return "Moderate Buy"
    return "Speculative Buy"


def score_and_rank_coins(
    predictions: list[dict[str, Any]],
    action_key: str = "final_action",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute Composite BuyScore (0–100), overall 1..10 attractiveness rank, and #1..#N BUY ranks.

    Formula:
        BuyScore = 100 * (0.45 * P(BUY) + 0.35 * norm(r_hat_24h) + 0.20 * RiskAdjustedMomentum)
    where RiskAdjustedMomentum = r_hat_24h / max(sigma_hat_24h, epsilon), penalized if RSI(14) > 72.
    """
    if not predictions:
        return [], []

    enriched = [dict(item) for item in predictions]

    r_hats = np.array([float(c["expected_return_24h"]) for c in enriched], dtype=float)
    sigmas = np.array([max(float(c["expected_volatility"]), EPSILON_VOL) for c in enriched], dtype=float)
    rsis = np.array([float(c["rsi_14"]) for c in enriched], dtype=float)

    # 1. Normalized expected 24h return in [0, 1]:
    #    70% absolute bounded tanh scale (centered at 0%, +/-3.5% scale) + 30% cross-sectional min-max
    abs_norm_r = 0.5 + 0.5 * np.tanh(r_hats / 3.5)
    r_span = float(r_hats.max() - r_hats.min())
    if r_span > 1e-6:
        cs_norm_r = (r_hats - r_hats.min()) / r_span
    else:
        cs_norm_r = np.full_like(r_hats, 0.5)
    norm_r = np.clip(0.70 * abs_norm_r + 0.30 * cs_norm_r, 0.0, 1.0)

    # 2. Risk-Adjusted Momentum = r_hat_24h / max(sigma_hat_24h, epsilon), penalized if RSI(14) > 72
    raw_ram = r_hats / sigmas
    # Map raw Sortino-like ratio into [0, 1] before applying overbought RSI(>72) penalty multiplier
    base_norm_ram = 0.5 + 0.5 * np.tanh(raw_ram / 1.25)
    overbought_excess = np.maximum(0.0, rsis - 72.0)
    rsi_penalty_mult = np.where(rsis > 72.0, np.maximum(0.15, 1.0 - 0.045 * overbought_excess), 1.0)
    norm_ram = np.clip(base_norm_ram * rsi_penalty_mult, 0.0, 1.0)

    for idx, coin in enumerate(enriched):
        p_buy = float(np.clip(coin["p_buy"], 0.0, 1.0))
        buy_score = 100.0 * (0.45 * p_buy + 0.35 * float(norm_r[idx]) + 0.20 * float(norm_ram[idx]))
        coin["norm_expected_return"] = round(float(norm_r[idx]), 4)
        coin["raw_risk_adj_momentum"] = round(float(raw_ram[idx]), 4)
        coin["risk_adj_momentum_norm"] = round(float(norm_ram[idx]), 4)
        coin["rsi_overbought_penalized"] = bool(rsis[idx] > 72.0)
        coin["buy_score"] = round(float(np.clip(buy_score, 0.0, 100.0)), 2)

    # Sort all 10 coins descending by BuyScore for overall market-wide attractiveness rank (1..10)
    enriched.sort(
        key=lambda c: (c["buy_score"], c["p_buy"], c["expected_return_24h"]),
        reverse=True,
    )
    for overall_idx, coin in enumerate(enriched, start=1):
        coin["overall_rank"] = overall_idx
        coin["buy_rank"] = None
        coin["buy_rank_label"] = "-"
        coin["buy_tier"] = None

    # Filter coins whose active decision is BUY, ordered descending by BuyScore
    ranked_buys: list[dict[str, Any]] = []
    buy_counter = 0
    for coin in enriched:
        if coin.get(action_key) == "BUY":
            buy_counter += 1
            rank_label = f"#{buy_counter}"
            tier = assign_buy_tier(coin["buy_score"], coin["p_buy"])
            coin["buy_rank"] = buy_counter
            coin["buy_rank_label"] = rank_label
            coin["buy_tier"] = tier
            ranked_buys.append(dict(coin))

    return enriched, ranked_buys
