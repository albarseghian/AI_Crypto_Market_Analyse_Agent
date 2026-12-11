"""5-Node LangGraph Workflow for the Local AI Crypto Market Analyst & Advisory Agent."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from agent.reporting import (
    ARTIFACTS_DIR,
    BASE_DIR,
    REPORTS_DIR,
    archive_latest_and_log_history,
    deliver_local_smtp_report,
    format_price,
    generate_pdf_report,
    generate_signals_chart,
    render_html_report,
)
from agent.schemas import (
    CryptoAdvisoryBrief,
    KeepNote,
    RankedBuyRationale,
    SellRecommendation,
)
from agent.state import AgentState
from ml.data_fetcher import MarketDataFetcher
from ml.models import CLASSIFIER_PATH, CryptoMLPredictor
from ml.ranking import score_and_rank_coins

load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger(__name__)
DOCS_DIR = BASE_DIR / "docs"


def _local_now() -> datetime:
    tz_name = os.getenv("TIMEZONE", "Asia/Yerevan")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")
    return datetime.now(tz)


# ---------------------------------------------------------------------------
# Node 1: Fetch Live Spot Prices & Incremental OHLCV Candles
# ---------------------------------------------------------------------------
def fetch_data_node(state: AgentState) -> dict[str, Any]:
    logger.info("[Node 1/5] fetch_data_node: Syncing live spot prices & recent 4h/1d candles...")
    now_dt = _local_now()
    fetcher = MarketDataFetcher()
    fetcher.sync_all_ohlcv(timeframes=("4h", "1d"), days=365, incremental=True)
    spot_prices = fetcher.fetch_live_spot_prices()

    sample_spot = next(iter(spot_prices.values()), {})
    exchange_used = sample_spot.get("exchange", "ccxt")

    return {
        "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "market_data": {
            "spot_prices": spot_prices,
            "exchange": exchange_used,
            "symbols": fetcher.symbols,
            "fetched_iso": now_dt.isoformat(),
        },
    }


# ---------------------------------------------------------------------------
# Node 2: ML Inference, Composite BuyScore Ranking & Signal Bar Chart
# ---------------------------------------------------------------------------
def ml_inference_and_rank_node(state: AgentState) -> dict[str, Any]:
    logger.info("[Node 2/5] ml_inference_and_rank_node: Running local ML Classifier & Regressors...")
    if not CLASSIFIER_PATH.exists():
        logger.warning("ML artifacts missing; triggering initial model training automatically...")
        from ml.train import main as train_main

        train_main()

    fetcher = MarketDataFetcher()
    predictor = CryptoMLPredictor(artifacts_dir=ARTIFACTS_DIR)
    spot_prices = state.get("market_data", {}).get("spot_prices", {})

    raw_predictions: list[dict[str, Any]] = []
    for sym in fetcher.symbols:
        df_4h = fetcher.load_ohlcv(sym, timeframe="4h", days=120)
        spot_info = spot_prices.get(sym, {})
        pred = predictor.predict_coin(sym, df_4h, spot_info, timeframe="4h")
        raw_predictions.append(pred)

    scored_all, initial_ranked_buys = score_and_rank_coins(raw_predictions, action_key="raw_ml_action")
    chart_path = generate_signals_chart(
        scored_all,
        initial_ranked_buys,
        output_path=ARTIFACTS_DIR / "latest_signals.png",
    )

    market_data = dict(state.get("market_data", {}))
    market_data["ml_metrics"] = predictor.metrics

    return {
        "market_data": market_data,
        "ml_predictions": scored_all,
        "ranked_buys": initial_ranked_buys,
        "chart_path": str(chart_path),
    }


# ---------------------------------------------------------------------------
# Node 3: Symbolic Deterministic Risk Guard & Post-Guard Re-Ranking
# ---------------------------------------------------------------------------
def deterministic_risk_node(state: AgentState) -> dict[str, Any]:
    logger.info("[Node 3/5] deterministic_risk_node: Applying symbolic volatility & confidence rules...")
    predictions = [dict(p) for p in state.get("ml_predictions", [])]
    risk_flags: list[dict[str, Any]] = []

    for coin in predictions:
        sym = coin["coin"]
        action = coin["raw_ml_action"]
        p_buy = float(coin["p_buy"])
        p_sell = float(coin["p_sell"])
        rsi = float(coin["rsi_14"])
        atr_norm = float(coin["atr_14_norm"])
        exp_vol = float(coin["expected_volatility"])
        exp_ret = float(coin["expected_return_24h"])

        reasons: list[str] = []
        final_action = action

        if action == "BUY":
            if p_buy < 0.55:
                reasons.append(f"Low ML BUY confidence (P(BUY)={p_buy:.2f} < 0.55)")
                final_action = "KEEP"
            if rsi > 75.0:
                reasons.append(f"Overbought extreme (RSI={rsi:.1f} > 75)")
                final_action = "KEEP"
            if exp_ret <= 0.25:
                reasons.append(f"Weak expected 24h return ({exp_ret:+.2f}% <= +0.25%)")
                final_action = "KEEP"

        elif action == "SELL":
            if p_sell < 0.50:
                reasons.append(f"Low ML SELL confidence (P(SELL)={p_sell:.2f} < 0.50)")
                final_action = "KEEP"
            elif rsi < 24.0 and p_sell < 0.62:
                reasons.append(f"Deeply oversold bounce risk (RSI={rsi:.1f} < 24 without high SELL conviction)")
                final_action = "KEEP"

        # Extreme volatility circuit breaker across directional calls
        if atr_norm > 6.5 or exp_vol > 10.0:
            reasons.append(f"Extreme volatility regime (ATR={atr_norm:.2f}%, ExpVol={exp_vol:.2f}%)")
            if final_action in ("BUY", "SELL") and float(coin["confidence"]) < 0.65:
                final_action = "KEEP"

        coin["final_action"] = final_action
        coin["risk_notes"] = reasons
        if reasons or final_action != action:
            risk_flags.append(
                {
                    "coin": sym,
                    "raw_action": action,
                    "final_action": final_action,
                    "downgraded": final_action != action,
                    "reasons": reasons,
                }
            )

    # Re-calculate final #1..#N ranked_buys strictly on post-guard validated BUY coins
    final_scored, final_ranked_buys = score_and_rank_coins(predictions, action_key="final_action")

    # Refresh signal chart so embedded visual matches post-guard validated BUY ranking
    chart_path = generate_signals_chart(
        final_scored,
        final_ranked_buys,
        output_path=ARTIFACTS_DIR / "latest_signals.png",
    )

    logger.info(
        "Risk guard complete: %d risk flags raised, %d validated BUY picks remain.",
        len(risk_flags),
        len(final_ranked_buys),
    )
    return {
        "ml_predictions": final_scored,
        "ranked_buys": final_ranked_buys,
        "risk_flags": risk_flags,
        "chart_path": str(chart_path),
    }


# ---------------------------------------------------------------------------
# Node 4: ChatOllama Structured Advisory Synthesis
# ---------------------------------------------------------------------------
def _build_deterministic_fallback_brief(
    predictions: list[dict[str, Any]],
    ranked_buys: list[dict[str, Any]],
    risk_flags: list[dict[str, Any]],
) -> CryptoAdvisoryBrief:
    """Fallback brief builder used only if local Ollama fails, plus alignment template."""
    avg_chg = sum(float(c["change_24h_pct"]) for c in predictions) / max(1, len(predictions))
    avg_rsi = sum(float(c["rsi_14"]) for c in predictions) / max(1, len(predictions))
    n_buys = len(ranked_buys)
    sells = [c for c in predictions if c["final_action"] == "SELL"]
    keeps = [c for c in predictions if c["final_action"] == "KEEP"]

    regime = "bullish momentum" if avg_chg > 1.5 else ("risk-off corrective" if avg_chg < -1.5 else "mixed range-bound")
    summary = (
        f"The 10-coin major crypto universe is trading in a {regime} regime with an average 24h move of "
        f"{avg_chg:+.2f}% and mean 4h RSI(14) at {avg_rsi:.1f}. "
        f"After symbolic risk filtering, {n_buys} asset(s) qualify as validated BUY setups, "
        f"{len(keeps)} as KEEP, and {len(sells)} as SELL."
    )

    buy_rats: list[RankedBuyRationale] = []
    for idx, b in enumerate(ranked_buys):
        next_coin_clause = (
            f", outranking #{idx + 2} {ranked_buys[idx + 1]['coin']} ({ranked_buys[idx + 1]['buy_score']:.1f})"
            if idx + 1 < len(ranked_buys)
            else " among validated candidates"
        )
        buy_rats.append(
            RankedBuyRationale(
                rank=b["buy_rank_label"],
                coin=b["coin"],
                tier=str(b.get("buy_tier") or "Moderate Buy"),
                entry_price=float(b["price"]),
                rationale=(
                    f"Scores {b['buy_score']:.1f}/100{next_coin_clause} on {b['p_buy']*100:.1f}% BUY probability "
                    f"and {b['expected_return_24h']:+.2f}% projected 24h return."
                ),
                key_catalyst=f"RSI {b['rsi_14']:.1f}, MACD hist {b['macd_hist_norm']:+.3f}%",
            )
        )

    sell_recs = [
        SellRecommendation(
            coin=s["coin"],
            reason=f"Elevated downside probability (P(SELL)={s['p_sell']*100:.0f}%) with {s['expected_return_24h']:+.2f}% 24h forecast and RSI {s['rsi_14']:.1f}.",
        )
        for s in sells
    ]
    keep_notes = [
        KeepNote(
            coin=k["coin"],
            note=(
                f"Hold ({'; '.join(k['risk_notes'])})"
                if k.get("risk_notes")
                else f"Neutral setup (BuyScore {k['buy_score']:.1f}, RSI {k['rsi_14']:.1f}); wait for stronger breakout."
            ),
        )
        for k in keeps
    ]

    if ranked_buys:
        top = ranked_buys[0]
        checklist = [
            f"Prioritize {top['buy_rank_label']} {top['coin']} near {format_price(top['price'])} ({top['buy_tier']}, BuyScore {top['buy_score']:.1f}/100) with staged position sizing.",
            f"Respect symbolic risk guardrails: avoid chasing coins downgraded to KEEP ({len(risk_flags)} risk flag(s) active today).",
            "Set 24h stop-loss buffers using 1.5x ATR(14) volatility and trim any SELL-flagged holdings on intraday bounces.",
        ]
    else:
        top_watch = predictions[0]["coin"] if predictions else "BTC"
        checklist = [
            "Maintain defensive cash/USDT allocation today as 0 coins cleared post-guard BUY conviction (P(BUY) >= 55% & RSI <= 75).",
            f"Monitor top watchlist leader {top_watch} for an RSI pullback and rising volume z-score before deploying fresh capital.",
            "Trim or hedge any SELL-rated positions and review updated signals at the 10:00 PM daily briefing.",
        ]

    return CryptoAdvisoryBrief(
        market_summary=summary,
        ranked_buy_rationale=buy_rats,
        sell_recommendations=sell_recs,
        keep_list=keep_notes,
        daily_action_checklist=checklist,
        risk_disclaimer=(
            "Disclaimer: All ML probabilities, BuyScores, and LLM commentary are probabilistic statistical estimates "
            "and do not constitute financial advice or guaranteed returns."
        ),
    )


def _align_brief_with_ground_truth(
    llm_obj: CryptoAdvisoryBrief,
    predictions: list[dict[str, Any]],
    ranked_buys: list[dict[str, Any]],
    fallback: CryptoAdvisoryBrief,
) -> CryptoAdvisoryBrief:
    """Ensure LLM output strictly matches exact post-guard #1..#N ranks, spot prices, and coin lists."""
    llm_rat_by_coin = {r.coin.upper().replace("/USDT", ""): r for r in llm_obj.ranked_buy_rationale}
    aligned_buys: list[RankedBuyRationale] = []
    for idx, b in enumerate(ranked_buys):
        c_key = b["coin"].upper()
        matched = llm_rat_by_coin.get(c_key)
        fb_item = fallback.ranked_buy_rationale[idx]
        aligned_buys.append(
            RankedBuyRationale(
                rank=b["buy_rank_label"],
                coin=b["coin"],
                tier=str(b.get("buy_tier") or "Moderate Buy"),
                entry_price=float(b["price"]),
                rationale=(matched.rationale.strip() if matched and matched.rationale.strip() else fb_item.rationale),
                key_catalyst=(
                    matched.key_catalyst.strip() if matched and matched.key_catalyst.strip() else fb_item.key_catalyst
                ),
            )
        )

    actual_sells = {c["coin"].upper() for c in predictions if c["final_action"] == "SELL"}
    actual_keeps = {c["coin"].upper() for c in predictions if c["final_action"] == "KEEP"}

    llm_sells = [
        SellRecommendation(coin=s.coin.upper().replace("/USDT", ""), reason=s.reason)
        for s in llm_obj.sell_recommendations
        if s.coin.upper().replace("/USDT", "") in actual_sells and s.reason.strip()
    ]
    seen_sells = {s.coin for s in llm_sells}
    for fb_s in fallback.sell_recommendations:
        if fb_s.coin not in seen_sells:
            llm_sells.append(fb_s)

    llm_keeps = [
        KeepNote(coin=k.coin.upper().replace("/USDT", ""), note=k.note)
        for k in llm_obj.keep_list
        if k.coin.upper().replace("/USDT", "") in actual_keeps and k.note.strip()
    ]
    seen_keeps = {k.coin for k in llm_keeps}
    for fb_k in fallback.keep_list:
        if fb_k.coin not in seen_keeps:
            llm_keeps.append(fb_k)

    checklist = [c.strip() for c in llm_obj.daily_action_checklist if c.strip()][:3]
    while len(checklist) < 3:
        checklist.append(fallback.daily_action_checklist[len(checklist)])

    disclaimer = llm_obj.risk_disclaimer.strip() or fallback.risk_disclaimer
    if "probabilistic" not in disclaimer.lower() and "guarantee" not in disclaimer.lower():
        disclaimer = fallback.risk_disclaimer

    return CryptoAdvisoryBrief(
        market_summary=llm_obj.market_summary.strip() or fallback.market_summary,
        ranked_buy_rationale=aligned_buys,
        sell_recommendations=llm_sells,
        keep_list=llm_keeps,
        daily_action_checklist=checklist,
        risk_disclaimer=disclaimer,
    )


def llm_synthesis_node(state: AgentState) -> dict[str, Any]:
    logger.info("[Node 4/5] llm_synthesis_node: Synthesizing structured brief via ChatOllama...")
    predictions = state.get("ml_predictions", [])
    ranked_buys = state.get("ranked_buys", [])
    risk_flags = state.get("risk_flags", [])

    fallback_brief = _build_deterministic_fallback_brief(predictions, ranked_buys, risk_flags)

    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    compact_payload = {
        "timestamp": state.get("timestamp"),
        "validated_ranked_buys": [
            {
                "rank": b["buy_rank_label"],
                "coin": b["coin"],
                "tier": b["buy_tier"],
                "price": b["price"],
                "buy_score": b["buy_score"],
                "p_buy": b["p_buy"],
                "expected_return_24h_pct": b["expected_return_24h"],
                "rsi_14": b["rsi_14"],
                "macd_hist_norm": b["macd_hist_norm"],
                "ema_21_ratio_pct": b["ema_21_ratio"],
            }
            for b in ranked_buys
        ],
        "all_10_coins_matrix": [
            {
                "overall_rank": c["overall_rank"],
                "coin": c["coin"],
                "price": c["price"],
                "change_24h_pct": c["change_24h_pct"],
                "final_action": c["final_action"],
                "buy_score": c["buy_score"],
                "p_buy": c["p_buy"],
                "p_sell": c["p_sell"],
                "expected_return_24h_pct": c["expected_return_24h"],
                "rsi_14": c["rsi_14"],
            }
            for c in predictions
        ],
        "risk_guard_flags": risk_flags,
    }

    system_prompt = (
        "You are a senior quantitative crypto portfolio strategist. "
        "Synthesize the provided local ML signals and symbolic risk-guard outputs into a concise, "
        "institutional-grade daily advisory brief matching the CryptoAdvisoryBrief JSON schema.\n"
        "Rules:\n"
        "1. Only include coins from `validated_ranked_buys` in `ranked_buy_rationale` in exact #1, #2... order, "
        "explaining why #1 outranks #2, citing exact entry_price and key technical catalyst.\n"
        "2. If `validated_ranked_buys` is empty, return an empty list `[]` for `ranked_buy_rationale`.\n"
        "3. Put SELL coins in `sell_recommendations` and KEEP coins in `keep_list`.\n"
        "4. Provide 3 concrete bullets in `daily_action_checklist` and a 1-sentence `risk_disclaimer` noting "
        "signals are probabilistic estimates, not guaranteed financial returns."
    )

    try:
        llm = ChatOllama(
            model=ollama_model,
            base_url=ollama_url,
            temperature=0.15,
            num_predict=1100,
        )
        structured_llm = llm.with_structured_output(CryptoAdvisoryBrief)
        raw_brief: CryptoAdvisoryBrief = structured_llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=json.dumps(compact_payload, indent=2)),
            ]
        )
        final_brief = _align_brief_with_ground_truth(raw_brief, predictions, ranked_buys, fallback_brief)
        logger.info("ChatOllama (%s) synthesis succeeded.", ollama_model)
    except Exception as exc:
        logger.warning("ChatOllama synthesis failed (%s); using deterministic quantitative brief fallback.", exc)
        final_brief = fallback_brief

    return {"llm_brief": final_brief.model_dump()}


# ---------------------------------------------------------------------------
# Node 5: Local 1-Page PDF/HTML Archiving, History Index & Local Inbox Delivery
# ---------------------------------------------------------------------------
def report_and_deliver_node(state: AgentState) -> dict[str, Any]:
    logger.info("[Node 5/5] report_and_deliver_node: Archiving 1-page PDF/HTML & delivering to local inbox...")
    now_dt = _local_now()
    stamp = now_dt.strftime("%Y%m%d_%H%M")
    pdf_path = REPORTS_DIR / f"crypto_brief_{stamp}.pdf"
    chart_path = Path(state.get("chart_path", ARTIFACTS_DIR / "latest_signals.png"))

    pdf_file, html_file, pdf_engine = generate_pdf_report(dict(state), pdf_path)
    email_html = render_html_report(dict(state), inline_cid=True, font_scale=1.0)

    ranked_buys = state.get("ranked_buys", [])
    if ranked_buys:
        top_str = ", ".join(f"{b['buy_rank_label']} {b['coin']} ({b['buy_score']:.0f})" for b in ranked_buys[:3])
        subject = f"[AI Crypto Brief] Top BUYs: {top_str} | {now_dt.strftime('%Y-%m-%d %H:%M')}"
    else:
        subject = f"[AI Crypto Brief] 0 Validated BUYs (Defensive Hold) | {now_dt.strftime('%Y-%m-%d %H:%M')}"

    email_status = deliver_local_smtp_report(
        subject=subject,
        email_html=email_html,
        chart_path=chart_path,
        pdf_path=pdf_file,
    )
    email_status["pdf_engine"] = pdf_engine

    latest_pdf, latest_html, history_file = archive_latest_and_log_history(
        state=dict(state),
        pdf_path=pdf_file,
        html_path=html_file,
        delivery_status=email_status,
    )

    return {
        "pdf_path": str(pdf_file),
        "html_path": str(html_file),
        "latest_pdf_path": str(latest_pdf),
        "latest_html_path": str(latest_html),
        "history_path": str(history_file),
        "email_status": email_status,
    }


# ---------------------------------------------------------------------------
# Graph Builder & Workflow Diagram Exporter
# ---------------------------------------------------------------------------
def _render_fallback_diagram_png(output_png: Path) -> None:
    """Local Matplotlib PNG diagram fallback if mermaid.ink is unreachable."""
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 2.6), dpi=160)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.2)
    ax.axis("off")

    nodes = [
        ("START", 0.55, "#334155"),
        ("1. fetch_data_node\n(CCXT + SQLite)", 2.1, "#1d4ed8"),
        ("2. ml_inference_and_rank\n(Classifier+Regressor)", 4.15, "#047857"),
        ("3. deterministic_risk\n(Symbolic Guard)", 6.2, "#b45309"),
        ("4. llm_synthesis\n(ChatOllama JSON)", 8.05, "#6d28d9"),
        ("5. report_and_deliver\n(1p PDF + Local Inbox)", 9.65, "#be123c"),
    ]
    for idx, (label, x, color) in enumerate(nodes):
        w = 0.75 if idx == 0 else 1.55
        box = mpatches.FancyBboxPatch(
            (x - w / 2, 0.65),
            w,
            0.9,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor="#0f172a",
            linewidth=1.0,
        )
        ax.add_patch(box)
        ax.text(x, 1.1, label, ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        if idx < len(nodes) - 1:
            next_x = nodes[idx + 1][1]
            next_w = 1.55
            ax.annotate(
                "",
                xy=(next_x - next_w / 2 - 0.04, 1.1),
                xytext=(x + w / 2 + 0.04, 1.1),
                arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.4),
            )

    ax.set_title("LangGraph AI Crypto Market Analyst & Advisory Workflow", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def export_workflow_diagram(compiled_graph: Any, docs_dir: Path = DOCS_DIR) -> tuple[Path, Path]:
    """Export compiled LangGraph Mermaid source (.mmd) and rendered PNG (.png) to docs/."""
    docs_dir = Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    mmd_path = docs_dir / "workflow_diagram.mmd"
    png_path = docs_dir / "workflow_diagram.png"

    drawable = compiled_graph.get_graph()
    mermaid_src = drawable.draw_mermaid()
    mmd_path.write_text(mermaid_src, encoding="utf-8")

    try:
        png_bytes = drawable.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        logger.info("Exported LangGraph diagram to %s and %s", mmd_path, png_path)
    except Exception as exc:
        logger.warning("draw_mermaid_png() remote render failed (%s); rendering local PNG fallback.", exc)
        _render_fallback_diagram_png(png_path)

    return mmd_path, png_path


def build_crypto_graph(export_diagram: bool = True):
    """Compile the 5-node StateGraph(AgentState) and optionally export workflow diagrams."""
    builder = StateGraph(AgentState)

    builder.add_node("fetch_data_node", fetch_data_node)
    builder.add_node("ml_inference_and_rank_node", ml_inference_and_rank_node)
    builder.add_node("deterministic_risk_node", deterministic_risk_node)
    builder.add_node("llm_synthesis_node", llm_synthesis_node)
    builder.add_node("report_and_deliver_node", report_and_deliver_node)

    builder.add_edge(START, "fetch_data_node")
    builder.add_edge("fetch_data_node", "ml_inference_and_rank_node")
    builder.add_edge("ml_inference_and_rank_node", "deterministic_risk_node")
    builder.add_edge("deterministic_risk_node", "llm_synthesis_node")
    builder.add_edge("llm_synthesis_node", "report_and_deliver_node")
    builder.add_edge("report_and_deliver_node", END)

    compiled = builder.compile()
    if export_diagram:
        export_workflow_diagram(compiled, DOCS_DIR)
    return compiled


def main() -> int:
    parser = argparse.ArgumentParser(description="LangGraph Crypto Market Analyst Workflow")
    parser.add_argument("--export-diagram", action="store_true", help="Compile graph and export Mermaid diagrams")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    graph = build_crypto_graph(export_diagram=True)
    if args.export_diagram:
        return 0

    graph.invoke({})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
