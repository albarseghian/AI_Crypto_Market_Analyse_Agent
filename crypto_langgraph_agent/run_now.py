"""Immediate on-demand execution script for the AI Crypto Market Analyst & Advisory Agent."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from agent.graph import build_crypto_graph
from agent.reporting import format_price

logger = logging.getLogger("run_now")


def _open_report_on_desktop(final_state: dict[str, Any]) -> None:
    """Open reports/LATEST_REPORT.pdf (or .html fallback) via xdg-open on Ubuntu desktop."""
    pdf_candidate = Path(final_state.get("latest_pdf_path") or "")
    html_candidate = Path(final_state.get("latest_html_path") or "")
    target = pdf_candidate if pdf_candidate.is_file() else (html_candidate if html_candidate.is_file() else None)

    if target is None:
        return

    xdg_bin = shutil.which("xdg-open")
    has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not xdg_bin or not has_gui:
        logger.info("Non-GUI terminal session; open %s manually to view the 1-page report.", target)
        return

    try:
        subprocess.Popen(
            [xdg_bin, str(target)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        logger.info("Opened %s via xdg-open.", target)
    except Exception as exc:
        logger.warning("Could not auto-open %s via xdg-open (%s).", target, exc)


def _print_terminal_report(final_state: dict[str, Any]) -> None:
    ts = final_state.get("timestamp", "")
    ranked_buys: list[dict[str, Any]] = final_state.get("ranked_buys", [])
    predictions: list[dict[str, Any]] = final_state.get("ml_predictions", [])
    brief: dict[str, Any] = final_state.get("llm_brief", {})
    risk_flags: list[dict[str, Any]] = final_state.get("risk_flags", [])
    metrics: dict[str, Any] = final_state.get("market_data", {}).get("ml_metrics", {})
    email_status: dict[str, Any] = final_state.get("email_status", {})

    oos_acc = float(metrics.get("oos_accuracy", 0.0)) * 100.0
    oos_f1 = float(metrics.get("oos_f1_macro", 0.0))

    bar = "=" * 102
    thin = "-" * 102
    print(f"\n{bar}")
    print(f" AI CRYPTO MARKET ANALYST & ADVISORY AGENT  |  {ts}")
    print(f" Walk-Forward OOS Accuracy: {oos_acc:.2f}%  |  Macro-F1: {oos_f1:.3f}  |  Validated BUYs: {len(ranked_buys)}")
    print(bar)

    # 1. Highlight #1..#N Ranked BUY Opportunities FIRST
    print("\n>>> TOP RANKED VALIDATED BUY OPPORTUNITIES (#1..#N)")
    print(thin)
    if ranked_buys:
        rat_map = {str(r.get("coin", "")).upper(): r for r in brief.get("ranked_buy_rationale", [])}
        header = f"{'Rank':<6} {'Tier':<16} {'Coin':<8} {'Spot Price':>13} {'BuyScore':>10} {'P(BUY)':>9} {'Exp 24h':>10} {'RSI(14)':>8}"
        print(header)
        print(thin)
        for b in ranked_buys:
            print(
                f"{b['buy_rank_label']:<6} "
                f"{str(b.get('buy_tier') or 'Buy'):<16} "
                f"{b['coin']:<8} "
                f"{format_price(b['price']):>13} "
                f"{b['buy_score']:>7.1f}/100 "
                f"{b['p_buy']*100:>8.1f}% "
                f"{b['expected_return_24h']:>+9.2f}% "
                f"{b['rsi_14']:>8.1f}"
            )
            r_obj = rat_map.get(b["coin"].upper(), {})
            if r_obj.get("rationale"):
                print(f"       Rationale: {r_obj['rationale']} [{r_obj.get('key_catalyst', '')}]")
    else:
        print("  [0 Validated BUY Coins Today] Symbolic risk guard held back uncertain/overbought entries")
        print("  (Requires post-guard action == BUY with P(BUY) >= 55%, RSI(14) <= 75, and E[r_24h] > +0.25%).")

    # 2. Full 10-Coin Market Matrix
    print("\n>>> FULL 10-COIN MARKET MATRIX (OVERALL ATTRACTIVENESS #1..#10)")
    print(thin)
    m_hdr = (
        f"{'Ovr':<5} {'BuyRk':<7} {'Pair':<11} {'Spot Price':>13} "
        f"{'24h Chg':>9} {'Action':<7} {'BuyScore':>9} {'Conf.':>8} {'Exp 24h':>9} {'RSI(14)':>8}"
    )
    print(m_hdr)
    print(thin)
    for c in predictions:
        print(
            f"#{c['overall_rank']:<4} "
            f"{str(c.get('buy_rank_label') or '-'):<7} "
            f"{c['symbol']:<11} "
            f"{format_price(c['price']):>13} "
            f"{c['change_24h_pct']:>+8.2f}% "
            f"{c['final_action']:<7} "
            f"{c['buy_score']:>9.2f} "
            f"{c['confidence']*100:>7.1f}% "
            f"{c['expected_return_24h']:>+8.2f}% "
            f"{c['rsi_14']:>8.1f}"
        )

    if risk_flags:
        print(f"\n>>> DETERMINISTIC RISK GUARD FLAGS ({len(risk_flags)})")
        for rf in risk_flags:
            arrow = f"{rf['raw_action']} -> {rf['final_action']}" if rf["downgraded"] else rf["final_action"]
            print(f"  - {rf['coin']:<5} [{arrow}]: {'; '.join(rf['reasons'])}")

    print("\n>>> EXECUTIVE MARKET SUMMARY & ACTION CHECKLIST")
    print(thin)
    print(f"  {brief.get('market_summary', '')}\n")
    for idx, item in enumerate(brief.get("daily_action_checklist", []), start=1):
        print(f"  {idx}. {item}")
    print(f"\n  {brief.get('risk_disclaimer', '')}")

    print(thin)
    print(f"  Signal Chart   : {final_state.get('chart_path')}")
    print(f"  Archived PDF   : {final_state.get('pdf_path')} (engine={email_status.get('pdf_engine')})")
    print(f"  Latest PDF     : {final_state.get('latest_pdf_path')}")
    print(f"  Latest HTML    : {final_state.get('latest_html_path')}")
    print(f"  History Index  : {final_state.get('history_path')}")
    print(f"  Local Delivery : {email_status.get('message')}")
    print(f"{bar}\n")


def run_pipeline_once(open_report: bool = False) -> dict[str, Any]:
    """Compile and execute the 5-node LangGraph pipeline once, returning final AgentState."""
    graph = build_crypto_graph(export_diagram=True)
    final_state: dict[str, Any] = graph.invoke({})
    _print_terminal_report(final_state)
    if open_report:
        _open_report_on_desktop(final_state)
    return final_state


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Local AI Crypto Market Analyst & Advisory Agent immediately."
    )
    parser.add_argument(
        "--open",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically open reports/LATEST_REPORT.pdf via xdg-open after generating (default: --open; disable with --no-open).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    run_pipeline_once(open_report=args.open)
    return 0


if __name__ == "__main__":
    sys.exit(main())
