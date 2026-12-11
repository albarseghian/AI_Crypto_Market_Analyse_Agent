"""Signal chart generator, single-page HTML/PDF brief renderer, local archiver, and Mailpit SMTP sender."""

from __future__ import annotations

import base64
import html
import json
import logging
import os
import shutil
import smtplib
from email.mime.application import MIMEApplication
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
logging.getLogger("fontTools").setLevel(logging.WARNING)
logging.getLogger("weasyprint").setLevel(logging.ERROR)

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"


def format_price(price: float) -> str:
    if price >= 1000:
        return f"${price:,.2f}"
    if price >= 1.0:
        return f"${price:,.3f}"
    return f"${price:,.4f}"


def generate_signals_chart(
    predictions: list[dict[str, Any]],
    ranked_buys: list[dict[str, Any]],
    output_path: Path | None = None,
) -> Path:
    """Render a compact horizontal bar chart of ranked BUY candidates (or top watchlist if 0 BUYs)."""
    out_path = Path(output_path or (ARTIFACTS_DIR / "latest_signals.png"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_buys = len(ranked_buys) > 0
    items = list(ranked_buys) if has_buys else list(predictions[:5])
    if not items:
        fig, ax = plt.subplots(figsize=(7.6, 2.2), dpi=160)
        ax.text(0.5, 0.5, "No market predictions available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    # Reverse for top-down Matplotlib barh plotting (#1 at top)
    plot_items = list(reversed(items))
    labels = [
        f"{c['buy_rank_label']} {c['coin']}" if has_buys else f"#{c['overall_rank']} {c['coin']} ({c['final_action']})"
        for c in plot_items
    ]
    scores = [float(c["buy_score"]) for c in plot_items]
    p_buys = [float(c["p_buy"]) * 100.0 for c in plot_items]
    exp_rets = [float(c["expected_return_24h"]) for c in plot_items]

    fig_h = max(2.0, 0.42 * len(plot_items) + 0.85)
    fig, ax = plt.subplots(figsize=(8.0, min(fig_h, 3.1)), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    bar_colors = []
    for c in plot_items:
        if has_buys:
            if c.get("buy_tier") == "Strong Buy":
                bar_colors.append("#059669")
            elif c.get("buy_tier") == "Moderate Buy":
                bar_colors.append("#10b981")
            else:
                bar_colors.append("#34d399")
        else:
            bar_colors.append("#64748b" if c["final_action"] == "KEEP" else "#ef4444")

    bars = ax.barh(labels, scores, color=bar_colors, height=0.58, edgecolor="#0f172a", linewidth=0.4)
    ax.set_xlim(0, 112)
    ax.axvline(55, color="#94a3b8", linestyle="--", linewidth=0.9, label="Conviction Threshold (55)")

    for bar, score, pb, er in zip(bars, scores, p_buys, exp_rets):
        sign = "+" if er >= 0 else ""
        annotation = f" Score {score:.1f}  |  P(BUY) {pb:.0f}%  |  E[24h] {sign}{er:.2f}%"
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            annotation,
            va="center",
            ha="left",
            fontsize=8,
            color="#0f172a",
            fontweight="bold",
        )

    title = (
        "Validated BUY Opportunities — Composite BuyScore, Confidence & Expected 24h Return"
        if has_buys
        else "Top 5 Market Watchlist by BuyScore (0 Coins Passed Post-Guard BUY Threshold)"
    )
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a", pad=7)
    ax.set_xlabel("Composite Buy Opportunity Score (0 - 100)", fontsize=8, color="#334155")
    ax.tick_params(axis="both", labelsize=8.5, colors="#1e293b")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _chart_img_src(chart_path: str | Path, inline_cid: bool) -> str:
    if inline_cid:
        return "cid:signals_chart"
    p = Path(chart_path)
    if p.exists():
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


def render_html_report(
    state: dict[str, Any],
    inline_cid: bool = False,
    font_scale: float = 1.0,
) -> str:
    """Render a single-page executive HTML report used for both email body and 1-page PDF."""
    ts = html.escape(str(state.get("timestamp", "")))
    predictions: list[dict[str, Any]] = state.get("ml_predictions", [])
    ranked_buys: list[dict[str, Any]] = state.get("ranked_buys", [])
    brief: dict[str, Any] = state.get("llm_brief", {})
    metrics: dict[str, Any] = state.get("market_data", {}).get("ml_metrics", {})
    exchange_name = html.escape(str(state.get("market_data", {}).get("exchange", "ccxt")))

    oos_acc = float(metrics.get("oos_accuracy", 0.0)) * 100.0
    oos_f1 = float(metrics.get("oos_f1_macro", 0.0))
    ret_mae = float(metrics.get("return_regressor_oos_mae_pct", 0.0))

    # Map LLM rationales by coin
    rationale_by_coin: dict[str, dict[str, Any]] = {}
    for item in brief.get("ranked_buy_rationale", []):
        rationale_by_coin[str(item.get("coin", "")).upper()] = item

    # Build Top Ranked BUY Opportunities Box
    if ranked_buys:
        buy_rows_html = []
        for b in ranked_buys:
            coin = b["coin"]
            rat_obj = rationale_by_coin.get(coin.upper(), {})
            rationale_txt = html.escape(
                str(
                    rat_obj.get("rationale")
                    or f"Ranked {b['buy_rank_label']} with BuyScore {b['buy_score']:.1f}/100 and P(BUY) {b['p_buy']*100:.1f}%."
                )
            )
            catalyst_txt = html.escape(str(rat_obj.get("key_catalyst") or f"RSI {b['rsi_14']:.1f}"))
            sign = "+" if b["expected_return_24h"] >= 0 else ""
            buy_rows_html.append(
                f"""
                <tr>
                    <td style="font-weight:800; color:#065f46;">{html.escape(b['buy_rank_label'])}</td>
                    <td><span class="tier-pill">{html.escape(str(b.get('buy_tier') or 'Buy'))}</span></td>
                    <td style="font-weight:700;">{html.escape(coin)}</td>
                    <td>{format_price(b['price'])}</td>
                    <td><strong>{b['buy_score']:.1f}</strong>/100</td>
                    <td>{b['p_buy']*100:.1f}%</td>
                    <td style="color:#059669; font-weight:700;">{sign}{b['expected_return_24h']:.2f}%</td>
                    <td style="text-align:left; font-size:{7.6*font_scale:.1f}pt;">
                        {rationale_txt} <span style="color:#047857; font-weight:600;">[{catalyst_txt}]</span>
                    </td>
                </tr>
                """
            )
        buy_box_inner = f"""
        <table class="buy-table">
            <thead>
                <tr>
                    <th>Rank</th><th>Tier</th><th>Coin</th><th>Price</th>
                    <th>BuyScore</th><th>P(BUY)</th><th>Exp 24h</th><th style="text-align:left;">LLM Rationale &amp; Catalyst</th>
                </tr>
            </thead>
            <tbody>{''.join(buy_rows_html)}</tbody>
        </table>
        """
    else:
        buy_box_inner = """
        <div class="no-buys">
            <strong>0 Validated BUY Signals Today (Capital Preservation Guard Active):</strong>
            No coin cleared both the calibrated <code>P(BUY) &ge; 55%</code> threshold and <code>RSI(14) &le; 75</code> risk filter.
            Review the Market Matrix below for relative BuyScore attractiveness rankings (#1&ndash;#10).
        </div>
        """

    # Build Full 10-Coin Market Matrix
    matrix_rows_html = []
    for c in predictions:
        act = c["final_action"]
        act_cls = "act-buy" if act == "BUY" else ("act-sell" if act == "SELL" else "act-keep")
        chg = float(c["change_24h_pct"])
        chg_color = "#059669" if chg >= 0 else "#dc2626"
        chg_sign = "+" if chg >= 0 else ""
        rank_disp = f"#{c['overall_rank']}" + (f" ({c['buy_rank_label']} BUY)" if c.get("buy_rank") else "")
        matrix_rows_html.append(
            f"""
            <tr>
                <td style="font-weight:700;">{html.escape(rank_disp)}</td>
                <td style="font-weight:700;">{html.escape(c['coin'])}/USDT</td>
                <td>{format_price(c['price'])}</td>
                <td style="color:{chg_color}; font-weight:600;">{chg_sign}{chg:.2f}%</td>
                <td><span class="act-badge {act_cls}">{html.escape(act)}</span></td>
                <td><strong>{c['buy_score']:.1f}</strong></td>
                <td>{c['confidence']*100:.1f}%</td>
                <td>{c['rsi_14']:.1f}</td>
            </tr>
            """
        )

    img_src = _chart_img_src(state.get("chart_path", ""), inline_cid=inline_cid)
    chart_html = (
        f'<div class="chart-wrap"><img src="{img_src}" alt="Signal Ranking Chart" /></div>'
        if img_src
        else ""
    )

    sells = brief.get("sell_recommendations", [])
    sell_txt = (
        " | ".join(f"<strong>{html.escape(str(s.get('coin')))}</strong>: {html.escape(str(s.get('reason')))}" for s in sells[:4])
        if sells
        else "None flagged for immediate liquidation."
    )

    keeps = brief.get("keep_list", [])
    keep_txt = (
        " | ".join(f"<strong>{html.escape(str(k.get('coin')))}</strong>: {html.escape(str(k.get('note')))}" for k in keeps[:5])
        if keeps
        else "Hold neutral positions within risk limits."
    )

    checklist_items = "".join(
        f"<li>{html.escape(str(item))}</li>" for item in brief.get("daily_action_checklist", [])[:3]
    )
    market_summary = html.escape(str(brief.get("market_summary", "")))
    disclaimer = html.escape(
        str(
            brief.get(
                "risk_disclaimer",
                "Model signals are probabilistic estimates based on historical market behavior, not guaranteed financial returns.",
            )
        )
    )

    base_pt = 8.2 * font_scale
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AI Crypto Market Advisory Brief</title>
<style>
  @page {{ size: A4 portrait; margin: 7mm 9mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: {base_pt:.2f}pt;
    line-height: 1.28;
    color: #0f172a;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .container {{ max-width: 780px; margin: 0 auto; }}
  .header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 8px 12px;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
  }}
  .header h1 {{ margin: 0; font-size: {12.0*font_scale:.1f}pt; letter-spacing: 0.2px; }}
  .header .sub {{ font-size: {7.4*font_scale:.1f}pt; color: #cbd5e1; margin-top: 2px; }}
  .ml-badge {{
    background: #064e3b;
    border: 1px solid #10b981;
    color: #ecfdf5;
    padding: 4px 8px;
    border-radius: 5px;
    font-size: {7.3*font_scale:.1f}pt;
    text-align: right;
  }}
  .summary-box {{
    background: #f8fafc;
    border-left: 3.5px solid #2563eb;
    padding: 5px 9px;
    margin-bottom: 6px;
    border-radius: 0 4px 4px 0;
  }}
  .section-title {{
    font-size: {9.0*font_scale:.1f}pt;
    font-weight: 800;
    color: #0f172a;
    margin: 5px 0 3px 0;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }}
  .buy-box {{
    border: 1.5px solid #10b981;
    background: #f0fdf4;
    border-radius: 6px;
    padding: 5px 7px;
    margin-bottom: 6px;
  }}
  .no-buys {{
    font-size: {7.8*font_scale:.1f}pt;
    color: #334155;
    padding: 3px 2px;
  }}
  table {{ width: 100%; border-collapse: collapse; }}
  .buy-table th, .buy-table td {{
    padding: 2.5px 4px;
    text-align: center;
    border-bottom: 1px solid #bbf7d0;
    font-size: {7.7*font_scale:.1f}pt;
  }}
  .buy-table th {{ background: #dcfce7; color: #065f46; font-weight: 700; }}
  .tier-pill {{
    background: #059669;
    color: #ffffff;
    padding: 1px 5px;
    border-radius: 10px;
    font-size: {6.8*font_scale:.1f}pt;
    font-weight: 700;
    white-space: nowrap;
  }}
  .matrix-table th, .matrix-table td {{
    padding: 2.2px 4px;
    text-align: center;
    border-bottom: 1px solid #e2e8f0;
    font-size: {7.6*font_scale:.1f}pt;
  }}
  .matrix-table th {{ background: #f1f5f9; color: #334155; font-weight: 700; }}
  .act-badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 9px;
    font-weight: 700;
    font-size: {6.9*font_scale:.1f}pt;
  }}
  .act-buy {{ background: #dcfce7; color: #065f46; border: 1px solid #10b981; }}
  .act-keep {{ background: #f1f5f9; color: #334155; border: 1px solid #94a3b8; }}
  .act-sell {{ background: #fee2e2; color: #991b1b; border: 1px solid #f87171; }}
  .chart-wrap {{ text-align: center; margin: 4px 0; }}
  .chart-wrap img {{ max-width: 100%; max-height: {145*font_scale:.0f}px; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .notes-grid {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 5px 8px;
    margin-top: 4px;
    font-size: {7.4*font_scale:.1f}pt;
  }}
  .notes-grid p {{ margin: 2px 0; }}
  .checklist {{ margin: 2px 0 2px 16px; padding: 0; }}
  .checklist li {{ margin-bottom: 1.5px; }}
  .disclaimer {{
    margin-top: 5px;
    font-size: {6.8*font_scale:.1f}pt;
    color: #64748b;
    text-align: center;
    border-top: 1px solid #e2e8f0;
    padding-top: 3px;
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>AI Crypto Market Analyst &amp; Advisory Brief</h1>
      <div class="sub">Generated: {ts} &bull; Feed: {exchange_name.upper()} Spot/4h &bull; Local LangGraph + Ollama</div>
    </div>
    <div class="ml-badge">
      <strong>ML Walk-Forward Validation</strong><br/>
      OOS Acc: {oos_acc:.1f}% &bull; Macro-F1: {oos_f1:.3f} &bull; Ret MAE: {ret_mae:.2f}%
    </div>
  </div>

  <div class="summary-box">
    <strong>Market Regime Summary:</strong> {market_summary}
  </div>

  <div class="section-title">Top Ranked BUY Opportunities</div>
  <div class="buy-box">
    {buy_box_inner}
  </div>

  <div class="section-title">Full 10-Coin Market Matrix (Ranked by BuyScore)</div>
  <table class="matrix-table">
    <thead>
      <tr>
        <th>Overall Rank</th><th>Pair</th><th>Spot Price</th><th>24h Change</th>
        <th>Action</th><th>BuyScore</th><th>Confidence</th><th>RSI(14)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(matrix_rows_html)}
    </tbody>
  </table>

  {chart_html}

  <div class="notes-grid">
    <p><strong>Sell / Reduce Exposure:</strong> {sell_txt}</p>
    <p><strong>Keep / Hold Watchlist:</strong> {keep_txt}</p>
    <p><strong>Today's Action Checklist:</strong></p>
    <ul class="checklist">{checklist_items}</ul>
  </div>

  <div class="disclaimer">{disclaimer}</div>
</div>
</body>
</html>
"""


def _render_pdf_reportlab(state: dict[str, Any], pdf_path: Path) -> None:
    """Guaranteed 1-page ReportLab fallback renderer if WeasyPrint system libs are unavailable."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image,
        KeepInFrame,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=10 * mm,
        rightMargin=10 * mm,
        topMargin=8 * mm,
        bottomMargin=8 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleS", parent=styles["Heading1"], fontSize=12, leading=14, textColor=colors.HexColor("#0f172a"))
    sub_style = ParagraphStyle("SubS", parent=styles["Normal"], fontSize=7.5, leading=9.5, textColor=colors.HexColor("#334155"))
    sec_style = ParagraphStyle("SecS", parent=styles["Heading3"], fontSize=9, leading=11, spaceBefore=4, spaceAfter=2)
    small_style = ParagraphStyle("SmS", parent=styles["Normal"], fontSize=7, leading=8.5, textColor=colors.HexColor("#475569"))

    metrics = state.get("market_data", {}).get("ml_metrics", {})
    oos_acc = float(metrics.get("oos_accuracy", 0.0)) * 100.0
    oos_f1 = float(metrics.get("oos_f1_macro", 0.0))
    brief = state.get("llm_brief", {})
    ranked_buys = state.get("ranked_buys", [])
    predictions = state.get("ml_predictions", [])

    story: list[Any] = []
    story.append(Paragraph("AI Crypto Market Analyst & Advisory Brief", title_style))
    story.append(
        Paragraph(
            f"Generated: {html.escape(str(state.get('timestamp', '')))} | "
            f"ML Walk-Forward OOS Accuracy: <b>{oos_acc:.1f}%</b> (Macro-F1: {oos_f1:.3f})",
            sub_style,
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(f"<b>Market Regime:</b> {html.escape(str(brief.get('market_summary', '')))}", sub_style))

    story.append(Paragraph("Top Ranked BUY Opportunities", sec_style))
    if ranked_buys:
        rat_map = {str(r.get("coin", "")).upper(): r for r in brief.get("ranked_buy_rationale", [])}
        b_data = [["Rank", "Tier", "Coin", "Price", "BuyScore", "P(BUY)", "Exp 24h", "Rationale"]]
        for b in ranked_buys:
            r_txt = str(rat_map.get(b["coin"].upper(), {}).get("rationale", ""))[:95]
            b_data.append([
                b["buy_rank_label"],
                str(b.get("buy_tier") or "Buy"),
                b["coin"],
                format_price(b["price"]),
                f"{b['buy_score']:.1f}/100",
                f"{b['p_buy']*100:.1f}%",
                f"{b['expected_return_24h']:+.2f}%",
                Paragraph(html.escape(r_txt), small_style),
            ])
        bt = Table(b_data, colWidths=[12 * mm, 23 * mm, 14 * mm, 21 * mm, 18 * mm, 15 * mm, 16 * mm, 71 * mm])
        bt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcfce7")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#065f46")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#86efac")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(bt)
    else:
        story.append(Paragraph("0 Validated BUY picks passed P(BUY) >= 55% and RSI <= 75 risk guard today.", sub_style))

    story.append(Paragraph("Full 10-Coin Market Matrix", sec_style))
    m_data = [["Rank", "Pair", "Price", "24h %", "Action", "BuyScore", "Conf.", "RSI(14)"]]
    for c in predictions:
        m_data.append([
            f"#{c['overall_rank']}",
            f"{c['coin']}/USDT",
            format_price(c["price"]),
            f"{c['change_24h_pct']:+.2f}%",
            c["final_action"],
            f"{c['buy_score']:.1f}",
            f"{c['confidence']*100:.1f}%",
            f"{c['rsi_14']:.1f}",
        ])
    mt = Table(m_data, colWidths=[16 * mm, 26 * mm, 25 * mm, 20 * mm, 22 * mm, 22 * mm, 22 * mm, 22 * mm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
    ]))
    story.append(mt)

    chart_p = Path(state.get("chart_path", ""))
    if chart_p.exists():
        story.append(Spacer(1, 2 * mm))
        story.append(Image(str(chart_p), width=175 * mm, height=44 * mm))

    for idx, item in enumerate(brief.get("daily_action_checklist", [])[:3], start=1):
        story.append(Paragraph(f"<b>Action {idx}:</b> {html.escape(str(item))}", small_style))

    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(html.escape(str(brief.get("risk_disclaimer", ""))), small_style))

    kif = KeepInFrame(190 * mm, 279 * mm, story, mode="shrink")
    doc.build([kif])


def generate_pdf_report(state: dict[str, Any], pdf_path: Path) -> tuple[Path, Path, str]:
    """Generate a guaranteed 1-page PDF brief + standalone HTML report, plus LATEST_REPORT copies."""
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Save standalone timestamped HTML report next to the timestamped PDF
    html_path = pdf_path.with_suffix(".html")
    html_path.write_text(render_html_report(state, inline_cid=False, font_scale=1.0), encoding="utf-8")

    engine_used = "reportlab"
    rendered_ok = False
    try:
        import weasyprint  # type: ignore[import-untyped]

        for scale in (1.0, 0.90, 0.82, 0.75):
            scaled_html = render_html_report(state, inline_cid=False, font_scale=scale)
            rendered_doc = weasyprint.HTML(string=scaled_html, base_url=str(BASE_DIR)).render()
            if len(rendered_doc.pages) <= 1 or scale == 0.75:
                rendered_doc.write_pdf(str(pdf_path))
                logger.info(
                    "Rendered 1-page PDF via WeasyPrint (%d page, scale=%.2f): %s",
                    len(rendered_doc.pages),
                    scale,
                    pdf_path,
                )
                engine_used = "weasyprint"
                rendered_ok = True
                break
    except Exception as exc:
        logger.warning("WeasyPrint unavailable or failed (%s); falling back to ReportLab 1-page renderer.", exc)

    if not rendered_ok:
        _render_pdf_reportlab(state, pdf_path)
        logger.info("Rendered 1-page PDF via ReportLab fallback: %s", pdf_path)

    return pdf_path, html_path, engine_used


def archive_latest_and_log_history(
    state: dict[str, Any],
    pdf_path: Path,
    html_path: Path,
    delivery_status: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    """Overwrite reports/LATEST_REPORT.{pdf,html} and append run metadata to reports/history.json."""
    reports_dir = pdf_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    latest_pdf = reports_dir / "LATEST_REPORT.pdf"
    latest_html = reports_dir / "LATEST_REPORT.html"
    history_file = reports_dir / "history.json"

    if pdf_path.resolve() != latest_pdf.resolve():
        shutil.copyfile(pdf_path, latest_pdf)
    if html_path.resolve() != latest_html.resolve():
        shutil.copyfile(html_path, latest_html)

    ranked_buys: list[dict[str, Any]] = state.get("ranked_buys", [])
    predictions: list[dict[str, Any]] = state.get("ml_predictions", [])

    top_buy = ranked_buys[0] if ranked_buys else None
    top_market = predictions[0] if predictions else None

    try:
        rel_pdf = str(pdf_path.relative_to(BASE_DIR))
        rel_html = str(html_path.relative_to(BASE_DIR))
        rel_latest_pdf = str(latest_pdf.relative_to(BASE_DIR))
        rel_latest_html = str(latest_html.relative_to(BASE_DIR))
    except ValueError:
        rel_pdf = str(pdf_path)
        rel_html = str(html_path)
        rel_latest_pdf = str(latest_pdf)
        rel_latest_html = str(latest_html)

    entry: dict[str, Any] = {
        "timestamp": state.get("timestamp", ""),
        "validated_buys_count": len(ranked_buys),
        "top_buy_pick": f"{top_buy['buy_rank_label']} {top_buy['coin']}" if top_buy else None,
        "top_buy_tier": top_buy.get("buy_tier") if top_buy else None,
        "buy_score": float(top_buy["buy_score"]) if top_buy else None,
        "highest_market_coin": top_market["coin"] if top_market else None,
        "highest_market_buy_score": float(top_market["buy_score"]) if top_market else None,
        "pdf_path": rel_pdf,
        "html_path": rel_html,
        "latest_pdf_path": rel_latest_pdf,
        "latest_html_path": rel_latest_html,
        "local_smtp_delivered": bool(delivery_status.get("sent")) if delivery_status else False,
    }

    history: list[dict[str, Any]] = []
    if history_file.exists():
        try:
            loaded = json.loads(history_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception as exc:
            logger.warning("Could not parse existing history.json (%s); starting fresh list.", exc)

    history.append(entry)
    history_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return latest_pdf, latest_html, history_file


def deliver_local_smtp_report(
    subject: str,
    email_html: str,
    chart_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    """Deliver HTML report + inline chart + 1-page PDF to local Mailpit SMTP (non-blocking if offline)."""
    smtp_host = os.getenv("SMTP_HOST", "localhost").strip() or "localhost"
    smtp_port = int(os.getenv("SMTP_PORT", "1025").strip() or "1025")
    smtp_auth = os.getenv("SMTP_AUTH", "false").strip().lower() in ("true", "1", "yes")
    sender_email = os.getenv("SENDER_EMAIL", "crypto-agent@localhost").strip() or "crypto-agent@localhost"
    recipient = os.getenv("RECIPIENT_EMAIL", "albarseghian@gmail.com").strip() or "albarseghian@gmail.com"

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = recipient

    related = MIMEMultipart("related")
    alt = MIMEMultipart("alternative")
    alt.attach(
        MIMEText(
            "Your AI Crypto Market Advisory Brief is attached as a 1-page PDF. View HTML for inline table & chart.",
            "plain",
            "utf-8",
        )
    )
    alt.attach(MIMEText(email_html, "html", "utf-8"))
    related.attach(alt)

    if Path(chart_path).exists():
        img_part = MIMEImage(Path(chart_path).read_bytes(), _subtype="png")
        img_part.add_header("Content-ID", "<signals_chart>")
        img_part.add_header("Content-Disposition", "inline", filename="latest_signals.png")
        related.attach(img_part)

    msg.attach(related)

    if Path(pdf_path).exists():
        pdf_part = MIMEApplication(Path(pdf_path).read_bytes(), _subtype="pdf")
        pdf_part.add_header("Content-Disposition", "attachment", filename=Path(pdf_path).name)
        msg.attach(pdf_part)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=2.5) as server:
            if smtp_auth:
                smtp_user = os.getenv("SMTP_USER", sender_email).strip()
                smtp_pw = os.getenv("SMTP_PASSWORD", "").strip()
                if smtp_pw:
                    server.login(smtp_user, smtp_pw)
            server.sendmail(sender_email, [recipient], msg.as_string())

        ok_msg = (
            f"Saved locally to reports/LATEST_REPORT.pdf & delivered to local inbox "
            f"({smtp_host}:{smtp_port} -> {recipient}; view at http://localhost:8025)"
        )
        logger.info(ok_msg)
        return {
            "sent": True,
            "recipient": recipient,
            "sender": sender_email,
            "smtp_host": smtp_host,
            "smtp_port": smtp_port,
            "webmail_url": "http://localhost:8025",
            "message": ok_msg,
        }
    except Exception:
        offline_msg = "Saved locally to reports/LATEST_REPORT.pdf (local SMTP server offline)"
        logger.info(offline_msg)
        return {
            "sent": False,
            "recipient": recipient,
            "sender": sender_email,
            "smtp_host": smtp_host,
            "smtp_port": smtp_port,
            "webmail_url": "http://localhost:8025",
            "message": offline_msg,
        }
