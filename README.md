# AI Crypto Market Analyst & Risk-Guarded Advisory Agent

**Author:** Aleksandr Barseghyan  
**Stack:** Python 3.11+ • LangGraph (`>=1.2`) • LangChain (`>=1.5`, `ChatOllama / llama3.2`) • Scikit-Learn & XGBoost • WeasyPrint / ReportLab • APScheduler • Mailpit Local Webmail

A 100% locally hosted, sovereign **neuro-symbolic AI Crypto Market Analyst & Advisory Agent** that combines purged walk-forward ensemble machine learning, a bounded `[0, 100]` **Composite Buy Opportunity Scorer**, deterministic symbolic risk guardrails, and schema-constrained local LLM synthesis inside a 5-node **LangGraph** workflow — requiring **zero external SaaS, cloud APIs, or email tokens**.

---

## Documentation, Scientific Report & Presentation Slides

| Deliverable | Formats |
| :--- | :--- |
| **Scientific & Architectural Technical Report** | [`Scientific_Report_AI_Crypto_Agent.pdf`](Scientific_Report_AI_Crypto_Agent.pdf) • [`Scientific_Report_AI_Crypto_Agent.doc`](Scientific_Report_AI_Crypto_Agent.doc) • [`Scientific_Report_AI_Crypto_Agent.docx`](Scientific_Report_AI_Crypto_Agent.docx) |
| **10-Slide Widescreen Presentation Deck** | [`Presentation_AI_Crypto_Agent.pptx`](Presentation_AI_Crypto_Agent.pptx) *(with speaker notes)* • [`Presentation_AI_Crypto_Agent.pdf`](Presentation_AI_Crypto_Agent.pdf) |
| **Agent Source Package & CLI Docs** | [`crypto_langgraph_agent/README.md`](crypto_langgraph_agent/README.md) |
| **Sample 1-Page Executive Brief** | [`crypto_langgraph_agent/reports/LATEST_REPORT.pdf`](crypto_langgraph_agent/reports/LATEST_REPORT.pdf) • [`LATEST_REPORT.html`](crypto_langgraph_agent/reports/LATEST_REPORT.html) |

---

## 5-Node Neuro-Symbolic LangGraph Workflow

![LangGraph 5-Node Workflow](crypto_langgraph_agent/docs/workflow_diagram.png)

1. **`fetch_data_node`**: Pulls 365 days of `4h` and `1d` OHLCV candles + live spot prices for 10 major pairs (`BTC`, `ETH`, `SOL`, `BNB`, `XRP`, `ADA`, `AVAX`, `LINK`, `DOT`, `NEAR` vs `USDT`) via public `ccxt` endpoints into SQLite (`data/market_cache.db`).
2. **`ml_inference_and_rank_node`**: Engineers 19 price-scale-invariant technical features, runs the chronologically calibrated `XGBClassifier + RandomForestClassifier` soft-voting ensemble and Huber-loss `GradientBoostingRegressor` models, scores `BuyScore (0–100)`, and generates `artifacts/latest_signals.png`.
3. **`deterministic_risk_node`**: Symbolic safety layer downgrading uncertain (`P(BUY) < 0.55`), overbought (`RSI(14) > 75`), or divergent (`E[r_24h] <= +0.25%`) calls to `KEEP`, re-ranking only validated `#1..#N` `BUY` opportunities (`Strong Buy` / `Moderate Buy` / `Speculative Buy`).
4. **`llm_synthesis_node`**: Synthesizes the executive brief via local `ChatOllama` (`.with_structured_output(CryptoAdvisoryBrief)`) paired with deterministic ground-truth alignment so prices and ranks never drift.
5. **`report_and_deliver_node`**: Renders a guaranteed **1-page A4 PDF & HTML** report, updates `reports/LATEST_REPORT.{pdf,html}` and `reports/history.json`, pops up on Ubuntu desktop via `xdg-open`, and optionally delivers to a zero-auth local Mailpit webmail inbox (`http://localhost:8025`).

---

## Walk-Forward Empirical Performance ($N = 21{,}350$ Clean 4h Observations)

![Walk-Forward Cross-Validation](crypto_langgraph_agent/docs/fig_walkforward_cv.png)

- **94.44% Positive 24h Return Hit Rate** on high-conviction calls clearing the symbolic `P(BUY) >= 0.55` threshold
- **53.20% Peak Fold 3-Class OOS Accuracy** and **0.395 Fold-5 Macro-F1** under 5-fold purged walk-forward `TimeSeriesSplit` (`gap = 60` rows)
- **2.57% OOS Return MAE** and **1.34% OOS Downside Volatility MAE**

---

## Quick Start

```bash
cd crypto_langgraph_agent
chmod +x setup.sh run_now.sh start_local_inbox.sh

# 1. Create .venv, install dependencies, verify Ollama (llama3.2), train ML models & export diagrams:
./setup.sh

# 2. Run anytime on demand (prints #1..#N ranked BUYs, saves 1-page PDF & opens via xdg-open):
./run_now.sh

# 3. Optional: Start local Mailpit webmail UI at http://localhost:8025 (SMTP localhost:1025):
./start_local_inbox.sh

# 4. Run daily 10:00 PM (Asia/Yerevan) background scheduler:
.venv/bin/python scheduler.py
```
