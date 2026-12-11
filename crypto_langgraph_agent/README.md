# Local AI Crypto Market Analyst & Advisory Agent (`crypto_langgraph_agent`)

A 100% self-contained, offline-capable quantitative **AI Crypto Market Analyst & Advisory Agent** built with **LangGraph (`>=1.2`)**, **LangChain (`>=1.5`, `langchain-ollama`)**, **scikit-learn / XGBoost**, **WeasyPrint / ReportLab**, **APScheduler**, and **local archiving + Mailpit local webmail** — **zero external SaaS, cloud tokens, or email passwords required**.

---

## Architecture & Key Capabilities

1. **Public Market Data & SQLite Cache (`ml/data_fetcher.py`)**
   - Pulls **365 days** of `4h` and `1d` OHLCV history plus live spot prices for 10 major cryptocurrencies (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`, `BNB/USDT`, `XRP/USDT`, `ADA/USDT`, `AVAX/USDT`, `LINK/USDT`, `DOT/USDT`, `NEAR/USDT`) via public `ccxt` endpoints (with automatic multi-exchange & SQLite cache fallback) into `data/market_cache.db`.
2. **Causal Technical Feature Engineering (`ml/features.py`)**
   - Computes scale-invariant technical features: `RSI(14)`, `MACD` & histogram (`%` of price), `EMA(9/21/50)` price ratios & spreads, `Bollinger Band %B` & width, normalized `ATR(14)`, 20-bar `Volume Z-Score`, `4h/1d/3d/7d` rolling returns, and realized volatility.
3. **Walk-Forward ML Forecasting & Buy-Ranking Engine (`ml/models.py`, `ml/ranking.py`)**
   - **Action Classifier**: Soft-voting ensemble (`XGBClassifier` + `RandomForestClassifier`) with chronological probability calibration (`[P(SELL), P(KEEP), P(BUY)]`) for 24h thresholds (`BUY > +1.5%`, `KEEP -1.5%..+1.5%`, `SELL < -1.5%`), evaluated via purged walk-forward `TimeSeriesSplit`.
   - **Return & Volatility Regressors**: `GradientBoostingRegressor` models predicting expected 24h `% return` and downside volatility (`expected_volatility`).
   - **Composite Buy Opportunity Score (`0–100`)**:
     $$\text{BuyScore} = 100 \times \Big(0.45 \cdot P(\text{BUY}) + 0.35 \cdot \text{norm}(\hat{r}_{24h}) + 0.20 \cdot \text{RiskAdjustedMomentum}\Big)$$
     penalizing overbought `RSI(14) > 72`, ranking validated `BUY` picks `#1, #2, #3...` (`Strong Buy` / `Moderate Buy` / `Speculative Buy`), and assigning market-wide ranks `1..10` across all 10 coins.
4. **5-Node LangGraph Workflow (`agent/graph.py`)**
   - `fetch_data_node` $\rightarrow$ `ml_inference_and_rank_node` $\rightarrow$ `deterministic_risk_node` $\rightarrow$ `llm_synthesis_node` (`ChatOllama` structured output `CryptoAdvisoryBrief`) $\rightarrow$ `report_and_deliver_node`.
   - Auto-exports workflow diagrams to `docs/workflow_diagram.mmd` and `docs/workflow_diagram.png`.
5. **100% Local Report Archiving, Instant Desktop Preview & Optional Mailpit Inbox**
   - Every run writes timestamped `reports/crypto_brief_YYYYMMDD_HHMM.pdf` and `.html`, overwrites fixed pointers `reports/LATEST_REPORT.pdf` and `reports/LATEST_REPORT.html`, and logs run metadata to `reports/history.json`.
   - Interactive runs (`./run_now.sh`) automatically open `reports/LATEST_REPORT.pdf` via `xdg-open` on Ubuntu desktop (`--open` enabled by default; pass `--no-open` for headless runs).
   - Optionally delivers HTML + inline chart + 1-page PDF attachment with **zero password/token** to a local Mailpit server (`localhost:1025`, viewable at `http://localhost:8025`). If Mailpit is not running, the pipeline finishes cleanly with `"Saved locally to reports/LATEST_REPORT.pdf (local SMTP server offline)"`.

---

## Quick Start

### 1. Automated Setup
Requires **Python 3.11+** and **Ollama** installed locally:

```bash
cd crypto_langgraph_agent
chmod +x setup.sh run_now.sh start_local_inbox.sh
./setup.sh
```

`setup.sh` creates `.venv`, installs `requirements.txt`, copies `.env.example` to `.env`, verifies `ollama` is running and pulls `llama3.2` if needed, trains the ML models (`artifacts/*.joblib`, `artifacts/metrics.json`), and exports the LangGraph workflow diagram.

### 2. Run Anytime On Demand (Instant 1-Page PDF + Auto-Preview)
Run model training followed by an immediate advisory execution:

```bash
.venv/bin/python -m ml.train && .venv/bin/python run_now.py
```

Or trigger anytime with the one-command launcher (automatically opens `reports/LATEST_REPORT.pdf` on screen via `xdg-open`):

```bash
./run_now.sh

# Headless / CI mode without xdg-open popup:
./run_now.sh --no-open
```

Files updated on every run in `reports/`:
- `reports/LATEST_REPORT.pdf` & `reports/LATEST_REPORT.html` — Always points to the newest 1-page brief
- `reports/crypto_brief_YYYYMMDD_HHMM.pdf` & `.html` — Timestamped historical archive
- `reports/history.json` — Structured JSON log of every run's timestamp, `#1` BUY pick, `BuyScore`, and report paths

### 3. Optional Local Webmail Inbox (`http://localhost:8025` via Mailpit)
To view delivered HTML emails + 1-page PDF attachments in a local webmail UI during live demos (zero credentials required):

```bash
# Uses Docker (axllent/mailpit) or a local mailpit binary on ports 1025 (SMTP) & 8025 (Web UI):
./start_local_inbox.sh

# If you don't use Docker, download the standalone Mailpit binary into ./bin/mailpit automatically:
./start_local_inbox.sh --install-binary
```

Then run `./run_now.sh` and open **`http://localhost:8025`** in your browser to inspect every delivered advisory email and PDF attachment.

---

## Daily 10:00 PM (`Asia/Yerevan`) Automatic Scheduler

### Option A: Foreground / Screen / Tmux Daemon
```bash
.venv/bin/python scheduler.py
```

### Option B: `systemd` User Service (Persistent Background Service)
Install and enable `crypto-agent.service` so the scheduler runs automatically every day at **22:00 (`Asia/Yerevan`)** (while `./run_now.sh` remains callable anytime):

```bash
mkdir -p ~/.config/systemd/user
cp crypto-agent.service ~/.config/systemd/user/crypto-agent.service
systemctl --user daemon-reload
systemctl --user enable --now crypto-agent.service

# Check status & logs:
systemctl --user status crypto-agent.service
journalctl --user -u crypto-agent.service -f
```
