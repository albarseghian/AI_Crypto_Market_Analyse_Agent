"""CCXT public OHLCV & live spot data fetcher with local SQLite cache."""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "market_cache.db"

SYMBOLS: list[str] = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "LINK/USDT",
    "DOT/USDT",
    "NEAR/USDT",
]

EXCHANGE_FALLBACKS: list[str] = ["binance", "bybit", "okx", "kucoin", "gate"]

TIMEFRAME_MS: dict[str, int] = {
    "1h": 3_600_000,
    "4h": 4 * 3_600_000,
    "1d": 24 * 3_600_000,
}


class MarketDataFetcher:
    """Fetches and caches 365 days of OHLCV data and live spot prices via public CCXT endpoints."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, symbols: list[str] | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.symbols = symbols or list(SYMBOLS)
        self._exchange: ccxt.Exchange | None = None
        self._exchange_id: str | None = None
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (symbol, timeframe, timestamp)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spot_prices (
                    symbol TEXT PRIMARY KEY,
                    price REAL NOT NULL,
                    change_24h_pct REAL,
                    high_24h REAL,
                    low_24h REAL,
                    quote_volume_24h REAL,
                    exchange TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _get_exchange(self) -> ccxt.Exchange:
        if self._exchange is not None:
            return self._exchange

        last_err: Exception | None = None
        for ex_id in EXCHANGE_FALLBACKS:
            try:
                ex_cls = getattr(ccxt, ex_id)
                exchange: ccxt.Exchange = ex_cls(
                    {
                        "enableRateLimit": True,
                        "timeout": 15000,
                        "options": {"defaultType": "spot"},
                    }
                )
                exchange.load_markets()
                if all(sym in exchange.markets for sym in self.symbols[:3]):
                    self._exchange = exchange
                    self._exchange_id = ex_id
                    logger.info("Connected to public CCXT exchange: %s", ex_id)
                    return exchange
            except Exception as exc:
                last_err = exc
                logger.warning("Exchange %s unavailable (%s); trying next fallback...", ex_id, exc)

        raise RuntimeError(f"Could not connect to any public CCXT exchange. Last error: {last_err}")

    def _get_latest_cached_ts(self, symbol: str, timeframe: str) -> int | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT MAX(timestamp) FROM ohlcv WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def _get_earliest_cached_ts(self, symbol: str, timeframe: str) -> int | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT MIN(timestamp) FROM ohlcv WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def sync_ohlcv_symbol(
        self,
        symbol: str,
        timeframe: str = "4h",
        days: int = 365,
        incremental: bool = True,
    ) -> int:
        """Fetch and upsert OHLCV candles for a single symbol into SQLite."""
        exchange = self._get_exchange()
        tf_ms = TIMEFRAME_MS[timeframe]
        now_ms = int(time.time() * 1000)
        target_start_ms = now_ms - days * 86_400_000

        earliest_ts = self._get_earliest_cached_ts(symbol, timeframe)
        latest_ts = self._get_latest_cached_ts(symbol, timeframe)

        # Determine start cursor: full backfill if cache doesn't cover ~days history
        if incremental and earliest_ts is not None and latest_ts is not None:
            coverage_ok = earliest_ts <= (target_start_ms + 7 * 86_400_000)
            since_ms = max(target_start_ms, latest_ts - 2 * tf_ms) if coverage_ok else target_start_ms
        else:
            since_ms = target_start_ms

        inserted = 0
        cursor = since_ms
        limit = 1000
        max_loops = 12

        for _ in range(max_loops):
            if cursor >= now_ms - tf_ms // 4:
                break
            candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=limit)
            if not candles:
                break

            rows = [
                (
                    symbol,
                    timeframe,
                    int(c[0]),
                    float(c[1]),
                    float(c[2]),
                    float(c[3]),
                    float(c[4]),
                    float(c[5]),
                )
                for c in candles
                if c[0] is not None and c[4] is not None
            ]
            if not rows:
                break

            with sqlite3.connect(self.db_path) as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO ohlcv
                    (symbol, timeframe, timestamp, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()

            inserted += len(rows)
            last_candle_ts = int(candles[-1][0])
            if last_candle_ts <= cursor:
                break
            cursor = last_candle_ts + tf_ms
            if len(candles) < 5:
                break

        return inserted

    def sync_all_ohlcv(
        self,
        timeframes: tuple[str, ...] = ("4h", "1d"),
        days: int = 365,
        incremental: bool = True,
    ) -> dict[str, dict[str, int]]:
        """Sync 365 days of daily and 4h OHLCV candles across all 10 major cryptocurrencies."""
        summary: dict[str, dict[str, int]] = {}
        for tf in timeframes:
            summary[tf] = {}
            for sym in self.symbols:
                try:
                    count = self.sync_ohlcv_symbol(sym, timeframe=tf, days=days, incremental=incremental)
                    summary[tf][sym] = count
                except Exception as exc:
                    logger.warning("Failed to sync %s (%s): %s", sym, tf, exc)
                    summary[tf][sym] = 0
        return summary

    def load_ohlcv(self, symbol: str, timeframe: str = "4h", days: int = 380) -> pd.DataFrame:
        """Load cached OHLCV candles from SQLite as a clean, chronologically sorted DataFrame."""
        cutoff_ms = int(time.time() * 1000) - days * 86_400_000
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                """
                SELECT symbol, timestamp, open, high, low, close, volume
                FROM ohlcv
                WHERE symbol = ? AND timeframe = ? AND timestamp >= ?
                ORDER BY timestamp ASC
                """,
                conn,
                params=(symbol, timeframe, cutoff_ms),
            )
        if not df.empty:
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df

    def load_all_ohlcv(self, timeframe: str = "4h", days: int = 380) -> dict[str, pd.DataFrame]:
        """Load cached OHLCV DataFrames for all tracked symbols."""
        return {sym: self.load_ohlcv(sym, timeframe=timeframe, days=days) for sym in self.symbols}

    def fetch_live_spot_prices(self) -> dict[str, dict[str, Any]]:
        """Fetch live spot tickers for all 10 coins and persist a local cache snapshot."""
        spot_map: dict[str, dict[str, Any]] = {}
        now_iso = datetime.now(timezone.utc).isoformat()

        try:
            exchange = self._get_exchange()
            tickers: dict[str, Any] = {}
            if exchange.has.get("fetchTickers"):
                try:
                    tickers = exchange.fetch_tickers(self.symbols)
                except Exception:
                    tickers = {}

            for sym in self.symbols:
                t = tickers.get(sym)
                if not t:
                    t = exchange.fetch_ticker(sym)
                last_price = float(t.get("last") or t.get("close") or 0.0)
                pct_24h = t.get("percentage")
                if pct_24h is None and t.get("open") and last_price:
                    pct_24h = ((last_price - float(t["open"])) / float(t["open"])) * 100.0

                spot_map[sym] = {
                    "symbol": sym,
                    "coin": sym.split("/")[0],
                    "price": last_price,
                    "change_24h_pct": float(pct_24h) if pct_24h is not None else 0.0,
                    "high_24h": float(t.get("high") or last_price),
                    "low_24h": float(t.get("low") or last_price),
                    "quote_volume_24h": float(t.get("quoteVolume") or 0.0),
                    "exchange": self._exchange_id or "ccxt",
                    "updated_at": now_iso,
                }

            with sqlite3.connect(self.db_path) as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO spot_prices
                    (symbol, price, change_24h_pct, high_24h, low_24h, quote_volume_24h, exchange, updated_at)
                    VALUES (:symbol, :price, :change_24h_pct, :high_24h, :low_24h, :quote_volume_24h, :exchange, :updated_at)
                    """,
                    list(spot_map.values()),
                )
                conn.commit()
            return spot_map

        except Exception as exc:
            logger.warning("Live spot ticker fetch failed (%s); falling back to cached SQLite prices.", exc)
            return self._load_cached_spot_fallback()

    def _load_cached_spot_fallback(self) -> dict[str, dict[str, Any]]:
        spot_map: dict[str, dict[str, Any]] = {}
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT symbol, price, change_24h_pct, high_24h, low_24h, quote_volume_24h, exchange, updated_at FROM spot_prices"
            ).fetchall()
        for r in rows:
            spot_map[r[0]] = {
                "symbol": r[0],
                "coin": r[0].split("/")[0],
                "price": float(r[1]),
                "change_24h_pct": float(r[2] or 0.0),
                "high_24h": float(r[3] or r[1]),
                "low_24h": float(r[4] or r[1]),
                "quote_volume_24h": float(r[5] or 0.0),
                "exchange": f"{r[6]} (cached)",
                "updated_at": r[7],
            }
        # Fill any still-missing symbol from latest OHLCV candle
        for sym in self.symbols:
            if sym not in spot_map:
                df = self.load_ohlcv(sym, timeframe="4h", days=14)
                if not df.empty:
                    last = df.iloc[-1]
                    prev_idx = max(0, len(df) - 7)
                    prev_close = float(df.iloc[prev_idx]["close"])
                    chg = ((float(last["close"]) - prev_close) / prev_close * 100.0) if prev_close else 0.0
                    spot_map[sym] = {
                        "symbol": sym,
                        "coin": sym.split("/")[0],
                        "price": float(last["close"]),
                        "change_24h_pct": chg,
                        "high_24h": float(df.tail(6)["high"].max()),
                        "low_24h": float(df.tail(6)["low"].min()),
                        "quote_volume_24h": float((df.tail(6)["volume"] * df.tail(6)["close"]).sum()),
                        "exchange": "sqlite_ohlcv_cache",
                        "updated_at": str(last["datetime"]),
                    }
        return spot_map
