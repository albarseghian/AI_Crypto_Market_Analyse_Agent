"""Generate a polished 10-slide 16:9 presentation deck (.pptx and .pdf) with speaker notes."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

DOCS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DOCS_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

# Palette — Midnight Executive + Emerald Quantitative Accents
NAVY_DARK = RGBColor(0x0F, 0x17, 0x2A)
NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)
NAVY_BORDER = RGBColor(0x33, 0x41, 0x55)
CANVAS_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)

TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
TEXT_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
TEXT_SLATE = RGBColor(0xCB, 0xD5, 0xE1)

EMERALD = RGBColor(0x10, 0xB9, 0x81)
EMERALD_DARK = RGBColor(0x04, 0x78, 0x57)
EMERALD_BG = RGBColor(0xEC, 0xFD, 0xF5)
BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE_LIGHT = RGBColor(0x38, 0xBD, 0xF8)
BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
ROSE = RGBColor(0xE1, 0x1D, 0x48)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)

FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

TOTAL_SLIDES = 10


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text.strip()


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    font_size: float = 14,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    font_name: str = FONT_SANS,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4 if len(lines) > 1 else 0)
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullet_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    bullets: list[tuple[str, str]],
    font_size: float = 12.5,
    title_color: RGBColor = TEXT_DARK,
    body_color: RGBColor = TEXT_MUTED,
    space_after: float = 7.0,
):
    """Render bold lead-in + regular body bullets cleanly in one text frame."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)

    for idx, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r1 = p.add_run()
        r1.text = f"▸ {lead}: " if body else f"▸ {lead}"
        r1.font.name = FONT_SANS
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = title_color

        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_SANS
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = body_color
    return tb


def add_header_and_footer(
    slide,
    title: str,
    subtitle: str,
    slide_num: int,
    dark: bool = False,
) -> None:
    title_col = TEXT_LIGHT if dark else TEXT_DARK
    sub_col = TEXT_SLATE if dark else TEXT_MUTED
    accent_col = EMERALD if dark else BLUE

    # Top accent bar
    add_rect(slide, 0.0, 0.0, 13.333, 0.08, accent_col, rounded=False)

    add_textbox(slide, 0.55, 0.22, 11.15, 0.44, title, font_size=20, bold=True, color=title_col)
    add_textbox(slide, 0.55, 0.68, 11.8, 0.32, subtitle, font_size=12.0, italic=True, color=sub_col)
    add_rect(slide, 0.55, 1.08, 12.23, 0.025, NAVY_BORDER if dark else BORDER_LIGHT, rounded=False)

    # Slide number pill top-right
    pill_bg = NAVY_CARD if dark else WHITE
    pill_border = NAVY_BORDER if dark else BORDER_LIGHT
    add_rect(slide, 11.85, 0.28, 0.93, 0.36, pill_bg, border_color=pill_border)
    add_textbox(
        slide,
        11.85,
        0.28,
        0.93,
        0.36,
        f"{slide_num} / {TOTAL_SLIDES}",
        font_size=10.5,
        bold=True,
        color=EMERALD if dark else BLUE,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    # Footer
    footer_col = TEXT_SLATE if dark else TEXT_MUTED
    add_textbox(
        slide,
        0.55,
        7.12,
        12.23,
        0.26,
        "Aleksandr Barseghyan   •   AI Crypto Market Analyst & Advisory Agent (LangGraph + Walk-Forward ML + Local Ollama)",
        font_size=9.5,
        color=footer_col,
    )


def add_fitted_image(slide, img_path: Path, box_x: float, box_y: float, max_w: float, max_h: float) -> None:
    """Insert image centered inside (box_x, box_y, max_w, max_h) preserving exact aspect ratio."""
    if not img_path.exists():
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / max(1, ih)
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    cx = box_x + (max_w - w) / 2.0
    cy = box_y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def add_kpi_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    big_val: str,
    label: str,
    accent: RGBColor,
    dark: bool = False,
) -> None:
    card_bg = NAVY_CARD if dark else WHITE
    border = NAVY_BORDER if dark else BORDER_LIGHT
    add_rect(slide, x, y, w, h, card_bg, border_color=border)
    add_rect(slide, x, y, 0.09, h, accent, rounded=False)
    add_textbox(slide, x + 0.16, y + 0.08, w - 0.24, 0.50, big_val, font_size=23, bold=True, color=accent)
    add_textbox(
        slide,
        x + 0.16,
        y + 0.56,
        w - 0.24,
        h - 0.62,
        label,
        font_size=10.5,
        color=TEXT_SLATE if dark else TEXT_MUTED,
    )


def build_presentation(metrics: dict[str, Any], out_pptx: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    fig_workflow = DOCS_DIR / "workflow_diagram.png"
    fig_cv = DOCS_DIR / "fig_walkforward_cv.png"
    fig_cm = DOCS_DIR / "fig_confusion_matrix.png"
    fig_signals = ARTIFACTS_DIR / "latest_signals.png"

    # =========================================================================
    # SLIDE 1: Title Slide (Dark Executive Hero)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY_DARK)
    add_rect(s1, 0.0, 0.0, 13.333, 0.12, EMERALD, rounded=False)

    add_rect(s1, 0.85, 1.05, 3.85, 0.40, NAVY_CARD, border_color=EMERALD)
    add_textbox(
        s1,
        0.85,
        1.05,
        3.85,
        0.40,
        "100% LOCAL NEURO-SYMBOLIC AI AGENT",
        font_size=10.5,
        bold=True,
        color=EMERALD,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    add_textbox(
        s1,
        0.85,
        1.65,
        11.6,
        1.55,
        "AI Crypto Market Analyst &\nRisk-Guarded Advisory Agent",
        font_size=38,
        bold=True,
        color=TEXT_LIGHT,
    )
    add_textbox(
        s1,
        0.85,
        3.35,
        11.2,
        0.95,
        "A Five-Node LangGraph Architecture Uniting Purged Walk-Forward Ensemble Learning,\n"
        "Composite Buy Opportunity Ranking (0–100), Symbolic Risk Guardrails & Grounded Local LLM Synthesis",
        font_size=15.5,
        color=TEXT_SLATE,
    )

    add_rect(s1, 0.85, 4.55, 2.6, 0.05, EMERALD, rounded=False)

    add_textbox(
        s1,
        0.85,
        4.82,
        8.5,
        0.45,
        "Author: Aleksandr Barseghyan",
        font_size=19,
        bold=True,
        color=WHITE,
    )
    add_textbox(
        s1,
        0.85,
        5.28,
        9.0,
        0.40,
        "Autonomous AI Systems (Year 2, Semester 1)   •   December 2026",
        font_size=13,
        color=BLUE_LIGHT,
    )

    pills = [
        "Python 3.12",
        "LangGraph 1.3",
        "ChatOllama (llama3.2)",
        "XGBoost + RandomForest",
        "WeasyPrint 1-Page PDF",
        "Zero Cloud Credentials",
    ]
    px = 0.85
    for pill in pills:
        pw = max(1.42, len(pill) * 0.088 + 0.26)
        add_rect(s1, px, 6.15, pw, 0.42, NAVY_CARD, border_color=NAVY_BORDER)
        add_textbox(
            s1,
            px,
            6.15,
            pw,
            0.42,
            pill,
            font_size=9.5,
            bold=True,
            color=TEXT_LIGHT,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        px += pw + 0.12

    add_notes(
        s1,
        "Welcome! I am Aleksandr Barseghyan. Today I will present our 100% locally hosted neuro-symbolic "
        "AI Crypto Market Analyst and Advisory Agent—combining purged walk-forward machine learning, a "
        "mathematical Composite Buy Opportunity Scorer, symbolic risk guardrails, and schema-constrained "
        "local LLM synthesis inside a deterministic 5-node LangGraph workflow.",
    )

    # =========================================================================
    # SLIDE 2: Motivation & Core Scientific Challenges
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2, CANVAS_LIGHT)
    add_header_and_footer(
        s2,
        "1. Motivation & Core Scientific Challenges",
        "Why standard ML pipelines and standalone LLM prompts fail in 24/7 cryptocurrency markets",
        slide_num=2,
    )

    cards_s2 = [
        (
            0.55,
            1.35,
            BLUE,
            "1. Scale Disparity & Non-Stationarity",
            [
                ("5 Orders of Price Magnitude", "Spot prices range from $47,500 (BTC) to $0.13 (ADA); raw dollar MACD or ATR indicators cause spurious tree splits."),
                ("Regime Shifts & Fat Tails", "24/7 trading exhibits volatility clustering and abrupt correlated drawdowns across altcoins."),
            ],
        ),
        (
            6.80,
            1.35,
            ROSE,
            "2. Temporal Look-Ahead Leakage",
            [
                ("Overlapping 24h Forward Labels", "On 4-hour bars, adjacent samples share 20 hours of forward return overlap; random K-Fold leaks future returns."),
                ("Preprocessing Leakage", "Global feature scaling prior to chronological splitting inflates out-of-sample validation metrics."),
            ],
        ),
        (
            0.55,
            4.10,
            AMBER,
            "3. Uncalibrated Churn & LLM Hallucination",
            [
                ("Argmax Over-Trading", "Raw 3-class classifiers over-trade low-conviction regimes and chase RSI > 75 overbought spikes."),
                ("Numerical Drift in LLMs", "Prompting small LLMs directly with raw candles leads to fabricated entry prices and inconsistent rankings."),
            ],
        ),
        (
            6.80,
            4.10,
            EMERALD_DARK,
            "4. Sovereign Zero-Credential Requirement",
            [
                ("No External SaaS / Cloud Tokens", "Cloud workflow tools (n8n), paid LLM APIs, and Gmail App Passwords create privacy and credential fragility."),
                ("Our Solution", "100% local SQLite + joblib + Ollama + 1-page PDF archiver + zero-auth local Mailpit webmail."),
            ],
        ),
    ]

    for cx, cy, col, ctitle, cbullets in cards_s2:
        add_rect(s2, cx, cy, 5.98, 2.52, WHITE, border_color=BORDER_LIGHT)
        add_rect(s2, cx, cy, 5.98, 0.44, col, rounded=False)
        add_textbox(s2, cx + 0.16, cy + 0.05, 5.65, 0.36, ctitle, font_size=13.5, bold=True, color=WHITE)
        add_bullet_box(s2, cx + 0.14, cy + 0.52, 5.70, 1.92, cbullets, font_size=11.5, space_after=8)

    add_notes(
        s2,
        "We address four challenges: (1) cross-asset price-scale variance across 10 coins, solved via scale-invariant "
        "percentage indicators; (2) temporal leakage, solved via 60-row purged walk-forward TimeSeriesSplit; "
        "(3) uncalibrated churn and LLM hallucination, solved via Platt calibration, symbolic risk rules, and "
        "post-LLM ground-truth alignment; and (4) zero-credential offline-capable operation.",
    )

    # =========================================================================
    # SLIDE 3: 5-Node Neuro-Symbolic LangGraph Architecture
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3, CANVAS_LIGHT)
    add_header_and_footer(
        s3,
        "2. Neuro-Symbolic 5-Node LangGraph Architecture",
        "Deterministic directed state graph G = (V, E) over typed AgentState — eliminating unconstrained ReAct loops",
        slide_num=3,
    )

    add_rect(s3, 0.55, 1.30, 3.35, 5.62, WHITE, border_color=BORDER_LIGHT)
    add_textbox(
        s3,
        0.65,
        1.38,
        3.15,
        0.34,
        "Compiled StateGraph",
        font_size=12.5,
        bold=True,
        color=NAVY_DARK,
        align=PP_ALIGN.CENTER,
    )
    add_fitted_image(s3, fig_workflow, 0.72, 1.76, 3.0, 5.02)

    nodes_info = [
        ("Node 1: fetch_data_node", BLUE, "Syncs 365d of 4h & 1d OHLCV candles + live spot tickers for 10 USDT pairs via public CCXT (with multi-exchange fallback) into local SQLite (data/market_cache.db)."),
        ("Node 2: ml_inference_and_rank_node", EMERALD_DARK, "Injects live spot price into latest bar, computes 19 scale-invariant features, runs calibrated Classifier & Huber Regressors, scores BuyScore (0–100), and plots latest_signals.png."),
        ("Node 3: deterministic_risk_node", AMBER, "Symbolic rule-guard layer: downgrades BUY -> KEEP if P(BUY) < 0.55, RSI > 75, or E[r_24h] <= +0.25%; filters weak SELLs & volatility shocks; re-ranks validated #1..#N BUYs."),
        ("Node 4: llm_synthesis_node", PURPLE, "Local ChatOllama (llama3.2) with .with_structured_output(CryptoAdvisoryBrief) + deterministic _align_brief_with_ground_truth() pass guaranteeing zero price/rank drift."),
        ("Node 5: report_and_deliver_node", ROSE, "Renders single-page A4 PDF & HTML (WeasyPrint + ReportLab fallback), updates LATEST_REPORT.pdf & history.json, opens via xdg-open, and delivers to Mailpit (localhost:8025)."),
    ]
    ny = 1.30
    for n_title, n_col, n_desc in nodes_info:
        add_rect(s3, 4.15, ny, 8.63, 1.04, WHITE, border_color=BORDER_LIGHT)
        add_rect(s3, 4.15, ny, 0.11, 1.04, n_col, rounded=False)
        add_textbox(s3, 4.36, ny + 0.06, 8.30, 0.30, n_title, font_size=12.5, bold=True, color=n_col)
        add_textbox(s3, 4.36, ny + 0.36, 8.30, 0.64, n_desc, font_size=10.8, color=TEXT_DARK)
        ny += 1.14

    add_notes(
        s3,
        "On the left is the compiled LangGraph Mermaid diagram exported automatically by our pipeline. "
        "Unlike free-form ReAct agents that suffer from non-deterministic latency and tool loops, our 5-node "
        "state machine strictly separates data ingestion, statistical inference, symbolic risk gating, "
        "structured LLM synthesis, and 1-page PDF/webmail delivery.",
    )

    # =========================================================================
    # SLIDE 4: Dataset & 19 Scale-Invariant Engineered Features
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4, CANVAS_LIGHT)
    add_header_and_footer(
        s4,
        "3. Multi-Coin Corpus & Scale-Invariant Feature Engineering",
        "365 days of 4-hour & daily candles across 10 major cryptocurrencies with strict missing-value auditing",
        slide_num=4,
    )

    add_kpi_card(s4, 0.55, 1.28, 2.90, 1.05, "10 Coins", "BTC, ETH, SOL, BNB, XRP,\nADA, AVAX, LINK, DOT, NEAR", BLUE)
    add_kpi_card(s4, 3.66, 1.28, 2.90, 1.05, "21,900 Bars", "2,190 4h bars + 365 1d bars\nper asset via public CCXT", PURPLE)
    add_kpi_card(s4, 6.77, 1.28, 2.90, 1.05, "21,350 Rows", "Clean labeled corpus (550\nwarm-up/tail rows removed)", EMERALD_DARK)
    add_kpi_card(s4, 9.88, 1.28, 2.90, 1.05, "19 Features", "100% price-scale invariant\n& strictly causal at bar t", AMBER)

    # Feature Table
    tbl_rows = [
        ("Signal Family", "Engineered Features", "Mathematical & Domain Rationale"),
        ("Momentum", "rsi_14", "14-bar Wilder RSI in [0, 100]; detects overbought (>72/75) & oversold (<24) extremes"),
        ("Normalized MACD", "macd_norm, macd_signal_norm, macd_hist_norm", "MACD(12,26,9) normalized as % of close price so tree splits generalize across all coins"),
        ("EMA Trend Structure", "ema_9/21/50_ratio, ema_9_21 & 21_50_spread", "% deviation of spot price from short/medium/long EMAs + inter-EMA trend alignment"),
        ("Volatility & Bands", "bb_pband, bb_width_norm, atr_14_norm", "20-bar (2-sigma) Bollinger %B position, normalized bandwidth, and ATR(14) / Close %"),
        ("Volume & Returns", "volume_zscore, ret_4h, ret_1d, ret_3d, ret_7d", "Clipped [-5,+5] 20-bar volume z-score + 1-bar (4h), 6-bar (1d), 18-bar (3d), 42-bar (7d) returns"),
        ("Realized Risk", "realized_vol_1d, realized_vol_7d", "Daily-scaled rolling return standard deviation capturing short- vs. medium-term volatility"),
    ]
    t_shape = s4.shapes.add_table(len(tbl_rows), 3, Inches(0.55), Inches(2.52), Inches(12.23), Inches(4.35))
    table = t_shape.table
    table.columns[0].width = Inches(2.35)
    table.columns[1].width = Inches(4.15)
    table.columns[2].width = Inches(5.73)

    for r_i, row_data in enumerate(tbl_rows):
        for c_i, val in enumerate(row_data):
            cell = table.cell(r_i, c_i)
            cell.text = val
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_i == 0:
                cell.fill.fore_color.rgb = NAVY_DARK
            else:
                cell.fill.fore_color.rgb = WHITE if r_i % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT
                for run in p.runs:
                    run.font.name = FONT_MONO if (r_i > 0 and c_i == 1) else FONT_SANS
                    run.font.size = Pt(10.5 if r_i == 0 else 10.0)
                    run.font.bold = r_i == 0 or c_i == 0
                    run.font.color.rgb = WHITE if r_i == 0 else TEXT_DARK

    add_notes(
        s4,
        "Every feature is normalized as a ratio, percentage, or z-score so a single pooled multi-coin ensemble "
        "can learn universal momentum and mean-reversion patterns across Bitcoin and low-priced altcoins alike, "
        "with zero look-ahead leakage.",
    )

    # =========================================================================
    # SLIDE 5: Purged Walk-Forward ML Models & Probability Calibration (Dark)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5, NAVY_DARK)
    add_header_and_footer(
        s5,
        "4. Purged Walk-Forward ML & Chronological Calibration",
        "Eliminating temporal leakage across 24-hour forward targets while calibrating directional probabilities",
        slide_num=5,
        dark=True,
    )

    # Top Banner: 3-Class Target + Purge Protocol
    add_rect(s5, 0.55, 1.30, 12.23, 1.32, NAVY_CARD, border_color=BLUE_LIGHT)
    add_textbox(
        s5,
        0.78,
        1.38,
        11.8,
        0.34,
        "Supervised 24-Hour (6-Bar Forward) Targets & Purged Cross-Validation Protocol",
        font_size=13.5,
        bold=True,
        color=BLUE_LIGHT,
    )
    add_bullet_box(
        s5,
        0.75,
        1.74,
        11.8,
        0.85,
        [
            ("3-Class Action Target", "BUY (> +1.5%): 5,274 rows (24.7%)   |   KEEP (-1.5% to +1.5%): 9,645 rows (45.2%)   |   SELL (< -1.5%): 6,431 rows (30.1%)"),
            ("5-Fold Purged TimeSeriesSplit", "Expanding window with explicit 60-row purge gap (6 bars × 10 coins = 24h) + fold-internal SimpleImputer & StandardScaler."),
        ],
        font_size=11.2,
        title_color=EMERALD,
        body_color=TEXT_LIGHT,
        space_after=4,
    )

    # Left Model Card: Classifier
    add_rect(s5, 0.55, 2.84, 5.95, 4.05, NAVY_CARD, border_color=EMERALD)
    add_rect(s5, 0.55, 2.84, 5.95, 0.46, EMERALD_DARK, rounded=False)
    add_textbox(s5, 0.72, 2.90, 5.6, 0.36, "Model 1: Calibrated Soft-Voting Action Classifier", font_size=13, bold=True, color=WHITE)
    add_bullet_box(
        s5,
        0.72,
        3.42,
        5.60,
        3.35,
        [
            ("XGBClassifier (Weight 1.2)", "220 trees, max_depth=4, lr=0.045, subsample=0.8, colsample=0.8, L1=0.5, L2=1.5."),
            ("RandomForestClassifier (Weight 1.0)", "240 trees, max_depth=7, min_samples_leaf=18, balanced_subsample class weights."),
            ("Balanced Sub-Train + Platt Calibration", "Fits ensemble on initial 85% slice with balanced weights; calibrates [P(SELL), P(KEEP), P(BUY)] via FrozenEstimator + sigmoid scaling on post-purge 15% slice."),
            ("Artifact", "artifacts/action_classifier.joblib"),
        ],
        font_size=11.2,
        title_color=EMERALD,
        body_color=TEXT_SLATE,
        space_after=8,
    )

    # Right Model Card: Regressors
    add_rect(s5, 6.83, 2.84, 5.95, 4.05, NAVY_CARD, border_color=AMBER)
    add_rect(s5, 6.83, 2.84, 5.95, 0.46, AMBER, rounded=False)
    add_textbox(s5, 7.00, 2.90, 5.6, 0.36, "Model 2: Return & Downside Volatility Regressors", font_size=13, bold=True, color=WHITE)
    add_bullet_box(
        s5,
        7.00,
        3.42,
        5.60,
        3.35,
        [
            ("Expected 24h Return Regressor", "GradientBoostingRegressor (220 stages, depth=3, lr=0.04) predicting continuous 24h % return r_hat_24h."),
            ("Downside Semi-Volatility Regressor", "Predicts 24h downside risk sigma_hat_24h (blending 60% max forward 24h drawdown excursion + 40% negative bar semi-deviation, floored at 0.35%)."),
            ("Outlier Robustness", "Trained under Huber loss (alpha = 0.85) to bound extreme crypto flash-wick gradients."),
            ("Artifacts", "return_regressor.joblib & volatility_regressor.joblib"),
        ],
        font_size=11.2,
        title_color=RGBColor(0xFB, 0xBF, 0x24),
        body_color=TEXT_SLATE,
        space_after=8,
    )

    add_notes(
        s5,
        "Here is our dual-model ML core. Notice two critical methodological choices: first, the 60-row purge gap "
        "between train and validation folds eliminates any 24h forward-target leakage; second, chronological Platt "
        "calibration ensures P(BUY) >= 0.55 represents genuine statistical conviction.",
    )

    # =========================================================================
    # SLIDE 6: Composite BuyScore (0–100) & Symbolic Risk Guard
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6, CANVAS_LIGHT)
    add_header_and_footer(
        s6,
        "5. Composite Buy Opportunity Score & Symbolic Risk Guard",
        "Combining calibrated ML probabilities with Sortino risk-adjusted momentum and hard safety rules",
        slide_num=6,
    )

    # Formula Box
    add_rect(s6, 0.55, 1.28, 12.23, 1.08, BLUE_BG, border_color=BLUE, border_pt=1.5)
    add_textbox(
        s6,
        0.70,
        1.36,
        11.9,
        0.42,
        "BuyScore  =  100 × [ 0.45 · P(BUY)  +  0.35 · norm(r̂_24h)  +  0.20 · RiskAdjustedMomentum_norm ]",
        font_size=14.2,
        bold=True,
        color=NAVY_DARK,
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s6,
        0.70,
        1.84,
        11.9,
        0.40,
        "where  RiskAdjustedMomentum = r̂_24h / max(σ̂_24h, 0.5%)   •   Penalized by  max(0.15, 1 − 0.045·(RSI_14 − 72))  whenever RSI(14) > 72",
        font_size=11.0,
        italic=True,
        color=BLUE,
        align=PP_ALIGN.CENTER,
    )

    # Left Card: Ranking & Tiers
    add_rect(s6, 0.55, 2.58, 5.95, 4.30, WHITE, border_color=BORDER_LIGHT)
    add_rect(s6, 0.55, 2.58, 5.95, 0.44, EMERALD_DARK, rounded=False)
    add_textbox(s6, 0.72, 2.63, 5.6, 0.34, "Two-Level Ranking & Conviction Tiers (ranking.py)", font_size=13, bold=True, color=WHITE)
    add_bullet_box(
        s6,
        0.72,
        3.16,
        5.60,
        3.60,
        [
            ("Regime-Aware Return Scaling", "norm(r̂_24h) blends 70% absolute tanh(r̂/3.5) scaling with 30% cross-sectional min-max across the 10 coins."),
            ("Validated BUY Ranking (#1, #2, ...)", "Only coins surviving post-guard BUY validation enter ranked_buys, sorted descending by BuyScore."),
            ("Conviction Tiers", "Strong Buy (BuyScore ≥ 68 or ≥ 64 with P(BUY) ≥ 0.65)  |  Moderate Buy (55–68)  |  Speculative Buy (< 55)."),
            ("Market-Wide Standing (1..10)", "Every coin—including KEEP and SELL—receives an overall attractiveness rank #1..#10 in the matrix."),
        ],
        font_size=11.3,
        space_after=9,
    )

    # Right Card: Symbolic Risk Guard
    add_rect(s6, 6.83, 2.58, 5.95, 4.30, WHITE, border_color=BORDER_LIGHT)
    add_rect(s6, 6.83, 2.58, 5.95, 0.44, ROSE, rounded=False)
    add_textbox(s6, 7.00, 2.63, 5.6, 0.34, "Symbolic Rule-Guard Layer (deterministic_risk_node)", font_size=13, bold=True, color=WHITE)
    add_bullet_box(
        s6,
        7.00,
        3.16,
        5.60,
        3.60,
        [
            ("Low BUY Confidence Filter", "Downgrades BUY → KEEP if calibrated P(BUY) < 0.55."),
            ("Overbought Exhaustion Guard", "Downgrades BUY → KEEP if 4h RSI(14) > 75.0."),
            ("Classifier–Regressor Divergence", "Downgrades BUY → KEEP if expected 24h return r̂_24h ≤ +0.25%."),
            ("Weak SELL & Oversold Bounce Guard", "Downgrades SELL → KEEP if P(SELL) < 0.50 or RSI(14) < 24 without high SELL conviction (< 0.62)."),
            ("Extreme Volatility Circuit Breaker", "Flags ATR(14) > 6.5% or σ̂_24h > 10%, suppressing directional calls with confidence < 65%."),
        ],
        font_size=11.2,
        space_after=7,
    )

    add_notes(
        s6,
        "The Composite BuyScore integrates classification probability (45%), normalized expected return (35%), "
        "and RSI-penalized Sortino momentum (20%). Then deterministic_risk_node acts as a hard symbolic safety "
        "gate, downgrading any uncertain, overbought, or divergent signals to KEEP and re-ranking #1..#N.",
    )

    # =========================================================================
    # SLIDE 7: Empirical Results — 5-Fold Walk-Forward Validation
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7, CANVAS_LIGHT)
    add_header_and_footer(
        s7,
        "6. Empirical Results: 5-Fold Purged Walk-Forward Validation",
        "Evaluated across N_OOS = 17,790 out-of-sample predictions with zero temporal overlap",
        slide_num=7,
    )

    add_kpi_card(
        s7,
        0.55,
        1.26,
        2.90,
        1.02,
        f"{metrics['high_conf_buy_positive_24h_rate']*100:.1f}%",
        "Positive 24h Hit Rate on\nValidated P(BUY) ≥ 0.55",
        EMERALD_DARK,
    )
    add_kpi_card(
        s7,
        3.66,
        1.26,
        2.90,
        1.02,
        "53.2% / 0.395",
        "Peak Fold OOS Accuracy &\nFold-5 Macro-F1 Score",
        BLUE,
    )
    add_kpi_card(
        s7,
        6.77,
        1.26,
        2.90,
        1.02,
        f"{metrics['return_regressor_oos_mae_pct']:.2f}%",
        "Out-of-Sample 24h\nReturn Forecast MAE",
        AMBER,
    )
    add_kpi_card(
        s7,
        9.88,
        1.26,
        2.90,
        1.02,
        f"{metrics['volatility_regressor_oos_mae_pct']:.2f}%",
        "Out-of-Sample 24h\nDownside Volatility MAE",
        PURPLE,
    )

    add_rect(s7, 0.55, 2.42, 12.23, 3.82, WHITE, border_color=BORDER_LIGHT)
    add_fitted_image(s7, fig_cv, 0.75, 2.48, 11.83, 3.68)

    add_rect(s7, 0.55, 6.36, 12.23, 0.62, EMERALD_BG, border_color=EMERALD)
    add_textbox(
        s7,
        0.75,
        6.42,
        11.85,
        0.50,
        "Key Finding: As expanding walk-forward training grows from 3,500 (Fold 1 cold start) to 17,732 rows (Fold 5), "
        "Macro-F1 climbs monotonically from 0.233 → 0.395 while Huber regression tightly bounds downside risk error (1.34% MAE).",
        font_size=11.0,
        bold=True,
        color=EMERALD_DARK,
    )

    add_notes(
        s7,
        "Across 17,790 out-of-sample test bars, notice how Macro-F1 improves steadily as the expanding training "
        "window sees full bull, bear, and range-bound crypto cycles—reaching 53.2% 3-class accuracy in Fold 3 "
        "and 0.395 Macro-F1 in Fold 5, while high-conviction P(BUY) >= 0.55 calls achieve 94.4% positive 24h returns.",
    )

    # =========================================================================
    # SLIDE 8: Confusion Matrix & High-Conviction Calibration Analysis
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s8, CANVAS_LIGHT)
    add_header_and_footer(
        s8,
        "7. Out-of-Sample Confusion Matrix & Precision Selectivity",
        "How neuro-symbolic probability gating transforms noisy 3-class predictions into high-precision decisions",
        slide_num=8,
    )

    add_rect(s8, 0.55, 1.30, 5.85, 5.60, WHITE, border_color=BORDER_LIGHT)
    add_fitted_image(s8, fig_cm, 0.70, 1.45, 5.55, 5.25)

    add_rect(s8, 6.62, 1.30, 6.16, 5.60, WHITE, border_color=BORDER_LIGHT)
    add_rect(s8, 6.62, 1.30, 6.16, 0.46, NAVY_DARK, rounded=False)
    add_textbox(s8, 6.80, 1.36, 5.8, 0.35, "Why Selective Calibration Beats Raw Argmax", font_size=13.5, bold=True, color=WHITE)
    add_bullet_box(
        s8,
        6.80,
        1.92,
        5.80,
        4.80,
        [
            ("Pooled 3-Class Baseline Context", "Overall argmax OOS accuracy is 44.14% (vs. 45.17% naive always-KEEP baseline, which has 0% recall on BUY/SELL)."),
            ("Conservative KEEP Anchor (72.3% Recall)", "5,808 of 8,036 true KEEP bars are accurately held neutral, preventing whipsaw transaction churn."),
            ("94.44% High-Conviction BUY Precision", "The agent NEVER executes raw argmax BUYs. Requiring calibrated P(BUY) ≥ 0.55 selects high-asymmetry setups where 17 of 18 OOS triggers yielded positive 24h returns."),
            ("Grounded ChatOllama Synthesis", "llm_synthesis_node translates validated signals into structured rationales, and _align_brief_with_ground_truth() locks exact spot prices and #1..#N ranks."),
        ],
        font_size=11.5,
        space_after=11,
    )

    add_notes(
        s8,
        "Looking at the 17,790-sample out-of-sample confusion matrix: financial returns at 24h horizon are inherently "
        "noisy around zero, so our classifier anchors conservatively on KEEP (72.3% recall) and only fires BUY "
        "when calibrated probability crosses 0.55—achieving 94.44% directional precision out of sample.",
    )

    # =========================================================================
    # SLIDE 9: Live Deployment Case Study & 100% Local Delivery Pipeline
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s9, CANVAS_LIGHT)
    add_header_and_footer(
        s9,
        "8. Live Corrective-Regime Case Study & Local Delivery Stack",
        "Real-time Binance execution demonstrating neuro-symbolic capital preservation & 1-page PDF/webmail output",
        slide_num=9,
    )

    # Top-left chart card
    add_rect(s9, 0.55, 1.28, 7.25, 3.38, WHITE, border_color=BORDER_LIGHT)
    add_fitted_image(s9, fig_signals, 0.68, 1.36, 7.00, 3.20)

    # Bottom-left case study summary
    add_rect(s9, 0.55, 4.82, 7.25, 2.10, AMBER_BG, border_color=AMBER)
    add_textbox(
        s9,
        0.74,
        4.88,
        6.90,
        0.34,
        "Live Market Snapshot (Dec 2026: Mean 24h −3.37%, Mean 4h RSI 45.7)",
        font_size=11.5,
        bold=True,
        color=NAVY_DARK,
    )
    add_bullet_box(
        s9,
        0.74,
        5.26,
        6.90,
        1.58,
        [
            ("0 False BUY Signals", "Capital-preservation mode activated automatically; NEAR ranked #1 watchlist (BuyScore 49.1)."),
            ("2 Weak SELLs Downgraded", "Symbolic guard downgraded low-confidence SELLs on NEAR (0.37) & LINK (0.49) → KEEP, isolating DOT (P(SELL)=50.1%, E[24h]=-1.44%) as the sole validated SELL."),
        ],
        font_size=10.8,
        space_after=5,
    )

    # Right column: Zero-Credential Delivery & Automation Stack
    add_rect(s9, 8.02, 1.28, 4.76, 5.64, WHITE, border_color=BORDER_LIGHT)
    add_rect(s9, 8.02, 1.28, 4.76, 0.45, BLUE, rounded=False)
    add_textbox(s9, 8.18, 1.34, 4.45, 0.34, "Zero-Credential Delivery & Scheduling", font_size=12.8, bold=True, color=WHITE)
    add_bullet_box(
        s9,
        8.18,
        1.86,
        4.45,
        4.95,
        [
            ("1-Page Executive A4 PDF & HTML", "WeasyPrint primary + ReportLab 1-page fallback saves timestamped briefs & overwrites reports/LATEST_REPORT.{pdf,html}."),
            ("Instant Desktop Auto-Preview", "./run_now.sh auto-opens LATEST_REPORT.pdf on Ubuntu via xdg-open (~14s incremental runtime)."),
            ("Run Audit Log", "reports/history.json records every run's timestamp, #1 BUY pick, BuyScore, and paths."),
            ("Local Mailpit Webmail UI", "Zero-auth SMTP (localhost:1025) viewable at http://localhost:8025; non-blocking offline fallback."),
            ("Daily 10:00 PM Automation", "APScheduler daemon + systemd service (22:00 Asia/Yerevan) + Sunday ML auto-retrain."),
        ],
        font_size=10.8,
        space_after=8,
    )

    add_notes(
        s9,
        "During our live verification run in a -3.37% market pullback, the symbolic risk guard prevented any false "
        "BUY calls, downgraded two weak SELL signals to KEEP, archived the 1-page executive PDF to LATEST_REPORT.pdf, "
        "and completed in 14 seconds with zero cloud tokens or passwords.",
    )

    # =========================================================================
    # SLIDE 10: Conclusion, Live Demo Commands & Q&A (Dark Closing Hero)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s10, NAVY_DARK)
    add_header_and_footer(
        s10,
        "9. Conclusion, Live Demo Workflow & Q&A",
        "A reproducible, leak-free, 100% sovereign agentic architecture for quantitative crypto decision support",
        slide_num=10,
        dark=True,
    )

    # 3 Takeaway Cards
    takeaways = [
        ("Rigorous Financial ML", EMERALD, "60-row purged walk-forward CV across 21,350 4h bars & 19 scale-invariant features prevents temporal leakage."),
        ("Neuro-Symbolic Precision", BLUE_LIGHT, "Platt-calibrated voting ensemble + symbolic risk rules deliver 94.44% 24h hit rate on high-conviction setups."),
        ("100% Local & Sovereign", AMBER, "Runs entirely on local Python + Ollama + WeasyPrint + Mailpit with anytime CLI & 10:00 PM daily scheduling."),
    ]
    tx = 0.55
    for t_head, t_col, t_body in takeaways:
        add_rect(s10, tx, 1.32, 3.92, 1.95, NAVY_CARD, border_color=t_col)
        add_textbox(s10, tx + 0.18, 1.44, 3.56, 0.38, t_head, font_size=14, bold=True, color=t_col)
        add_textbox(s10, tx + 0.18, 1.88, 3.56, 1.28, t_body, font_size=11.2, color=TEXT_SLATE)
        tx += 4.15

    # Terminal Live Demo Box
    add_rect(s10, 0.55, 3.52, 12.23, 2.38, RGBColor(0x02, 0x06, 0x17), border_color=NAVY_BORDER)
    add_textbox(
        s10,
        0.78,
        3.60,
        11.7,
        0.34,
        "Live Demonstration Commands (crypto_langgraph_agent/)",
        font_size=12.5,
        bold=True,
        color=EMERALD,
    )
    demo_code = (
        "$ ./start_local_inbox.sh                 # Optional: launch local Mailpit webmail at http://localhost:8025\n"
        "$ .venv/bin/python -m ml.train           # Sync 365d CCXT candles & train purged walk-forward ML models\n"
        "$ ./run_now.sh                           # Run 5-node LangGraph pipeline & pop up reports/LATEST_REPORT.pdf\n"
        "$ .venv/bin/python scheduler.py          # Start daily 10:00 PM (Asia/Yerevan) background daemon"
    )
    add_textbox(
        s10,
        0.78,
        4.00,
        11.8,
        1.78,
        demo_code,
        font_size=11.5,
        color=TEXT_LIGHT,
        font_name=FONT_MONO,
    )

    add_textbox(
        s10,
        0.55,
        6.18,
        12.23,
        0.72,
        "Thank You!   •   Questions & Discussion\nPresented by Aleksandr Barseghyan",
        font_size=18,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )

    add_notes(
        s10,
        "To conclude: we united leak-free walk-forward ML, risk-adjusted composite ranking, symbolic guardrails, "
        "and grounded local LLM synthesis into a zero-credential local agent. We can now run ./run_now.sh live "
        "to watch LATEST_REPORT.pdf pop up on screen or inspect http://localhost:8025. Thank you—happy to take questions!",
    )

    prs.core_properties.author = "Aleksandr Barseghyan"
    prs.core_properties.title = "AI Crypto Market Analyst & Risk-Guarded Advisory Agent"
    prs.save(str(out_pptx))


def main() -> int:
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    # Ensure evaluation figures exist
    if not (DOCS_DIR / "fig_walkforward_cv.png").exists() or not (DOCS_DIR / "fig_confusion_matrix.png").exists():
        from generate_scientific_report import generate_evaluation_figures

        generate_evaluation_figures(metrics)

    out_pptx = DOCS_DIR / "Presentation_AI_Crypto_Agent.pptx"
    out_pdf = DOCS_DIR / "Presentation_AI_Crypto_Agent.pdf"

    build_presentation(metrics, out_pptx)

    # Convert .pptx -> widescreen .pdf slide deck via LibreOffice Impress headless
    subprocess.run(
        [
            "libreoffice",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(DOCS_DIR),
            str(out_pptx),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Copy both .pptx and .pdf to top-level workspace directory for immediate access
    shutil.copyfile(out_pptx, WORKSPACE_DIR / out_pptx.name)
    shutil.copyfile(out_pdf, WORKSPACE_DIR / out_pdf.name)

    print(f"Generated PPTX : {out_pptx} ({out_pptx.stat().st_size / 1024:.1f} KB)")
    print(f"Generated PDF  : {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
