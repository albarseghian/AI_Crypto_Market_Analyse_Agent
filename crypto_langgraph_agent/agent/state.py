"""Typed LangGraph state definition for the Crypto Market Analyst Agent."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed across the 5-node LangGraph crypto advisory pipeline."""

    timestamp: str
    market_data: dict[str, Any]
    ml_predictions: list[dict[str, Any]]
    ranked_buys: list[dict[str, Any]]
    risk_flags: list[dict[str, Any]]
    llm_brief: dict[str, Any]
    chart_path: str
    pdf_path: str
    html_path: str
    latest_pdf_path: str
    latest_html_path: str
    history_path: str
    email_status: dict[str, Any]
