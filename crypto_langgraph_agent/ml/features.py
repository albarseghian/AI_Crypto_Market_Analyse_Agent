"""Causal technical indicator engineering & supervised 24h target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import ta

# Scale-invariant feature columns shared across all 10 coins
FEATURE_COLUMNS: list[str] = [
    "rsi_14",
    "macd_norm",
    "macd_signal_norm",
    "macd_hist_norm",
    "ema_9_ratio",
    "ema_21_ratio",
    "ema_50_ratio",
    "ema_9_21_spread",
    "ema_21_50_spread",
    "bb_pband",
    "bb_width_norm",
    "atr_14_norm",
    "volume_zscore",
    "ret_4h",
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "realized_vol_1d",
    "realized_vol_7d",
]

BUY_THRESHOLD_PCT = 1.5
SELL_THRESHOLD_PCT = -1.5

ACTION_LABELS: dict[int, str] = {
    0: "SELL",
    1: "KEEP",
    2: "BUY",
}


def bars_per_day_for_timeframe(timeframe: str = "4h") -> int:
    if timeframe == "4h":
        return 6
    if timeframe == "1h":
        return 24
    return 1


def engineer_features(
    df: pd.DataFrame,
    timeframe: str = "4h",
    live_price: float | None = None,
) -> pd.DataFrame:
    """Compute causal technical indicators for a single symbol's OHLCV DataFrame.

    If `live_price` is supplied (during live inference), updates the latest bar's
    close/high/low prior to indicator calculation so indicators reflect spot price.
    """
    if df.empty or len(df) < 60:
        return pd.DataFrame()

    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    if live_price is not None and live_price > 0:
        idx = out.index[-1]
        out.loc[idx, "close"] = float(live_price)
        out.loc[idx, "high"] = max(float(out.loc[idx, "high"]), float(live_price))
        out.loc[idx, "low"] = min(float(out.loc[idx, "low"]), float(live_price))

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    bpd = bars_per_day_for_timeframe(timeframe)
    safe_close = close.replace(0.0, np.nan)

    # 1. RSI(14)
    out["rsi_14"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()

    # 2. MACD & Histogram (raw + price-normalized % so multi-coin tree splits are scale-invariant)
    macd_ind = ta.trend.MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    out["macd"] = macd_ind.macd()
    out["macd_signal"] = macd_ind.macd_signal()
    out["macd_hist"] = macd_ind.macd_diff()
    out["macd_norm"] = (out["macd"] / safe_close) * 100.0
    out["macd_signal_norm"] = (out["macd_signal"] / safe_close) * 100.0
    out["macd_hist_norm"] = (out["macd_hist"] / safe_close) * 100.0

    # 3. EMA(9/21/50) price ratios (% deviation from EMA + inter-EMA trend spreads)
    ema_9 = ta.trend.EMAIndicator(close=close, window=9).ema_indicator()
    ema_21 = ta.trend.EMAIndicator(close=close, window=21).ema_indicator()
    ema_50 = ta.trend.EMAIndicator(close=close, window=50).ema_indicator()

    out["ema_9_ratio"] = (close / ema_9 - 1.0) * 100.0
    out["ema_21_ratio"] = (close / ema_21 - 1.0) * 100.0
    out["ema_50_ratio"] = (close / ema_50 - 1.0) * 100.0
    out["ema_9_21_spread"] = (ema_9 / ema_21 - 1.0) * 100.0
    out["ema_21_50_spread"] = (ema_21 / ema_50 - 1.0) * 100.0

    # 4. Bollinger Band %B & normalized bandwidth
    bb = ta.volatility.BollingerBands(close=close, window=20, window_dev=2)
    out["bb_pband"] = bb.bollinger_pband()
    out["bb_width_norm"] = bb.bollinger_wband()

    # 5. ATR(14) normalized volatility (% of price)
    atr_14 = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
    out["atr_14_norm"] = (atr_14 / safe_close) * 100.0

    # 6. Volume Z-Score (20-bar rolling window; zero-std imputed to 0.0)
    vol_mean = volume.rolling(window=20, min_periods=10).mean()
    vol_std = volume.rolling(window=20, min_periods=10).std().replace(0.0, np.nan)
    out["volume_zscore"] = ((volume - vol_mean) / vol_std).fillna(0.0).clip(-5.0, 5.0)

    # 7. Rolling returns: 4h (1 bar), 1d, 3d, 7d (in %)
    out["ret_4h"] = close.pct_change(1) * 100.0
    out["ret_1d"] = close.pct_change(1 * bpd) * 100.0
    out["ret_3d"] = close.pct_change(3 * bpd) * 100.0
    out["ret_7d"] = close.pct_change(7 * bpd) * 100.0

    # Realized short/medium-term volatility context (in %)
    bar_ret = close.pct_change(1) * 100.0
    out["realized_vol_1d"] = bar_ret.rolling(window=max(2, bpd)).std() * np.sqrt(bpd)
    out["realized_vol_7d"] = bar_ret.rolling(window=max(4, 7 * bpd)).std() * np.sqrt(bpd)

    # Replace any infinities produced by division edge cases with NaN for clean downstream handling
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out


def add_supervised_targets(df_feat: pd.DataFrame, timeframe: str = "4h") -> pd.DataFrame:
    """Attach strictly forward 24h return (%), downside volatility (%), and 3-class action target.

    Used ONLY during offline model training; rows missing forward 24h horizon are dropped.
    """
    if df_feat.empty:
        return df_feat

    out = df_feat.copy()
    bpd = bars_per_day_for_timeframe(timeframe)
    close = out["close"].astype(float)
    low = out["low"].astype(float)

    # Forward 24h % return
    fwd_close = close.shift(-bpd)
    out["target_return_24h"] = (fwd_close / close - 1.0) * 100.0

    # Forward 24h downside volatility (%): blend of forward 24h max downside excursion
    # and forward bar-level downside semi-deviation over t+1..t+bpd
    fwd_min_low = pd.concat([low.shift(-k) for k in range(1, bpd + 1)], axis=1).min(axis=1)
    downside_drawdown_pct = ((close - fwd_min_low) / close * 100.0).clip(lower=0.0)

    bar_ret_pct = close.pct_change(1) * 100.0
    fwd_neg_sq = pd.concat(
        [np.minimum(0.0, bar_ret_pct.shift(-k)) ** 2 for k in range(1, bpd + 1)],
        axis=1,
    )
    fwd_semivol_pct = np.sqrt(fwd_neg_sq.mean(axis=1)) * np.sqrt(bpd)

    out["target_volatility_24h"] = (0.6 * downside_drawdown_pct + 0.4 * fwd_semivol_pct).clip(lower=0.25)

    # 3-class target: 0 = SELL (< -1.5%), 1 = KEEP (-1.5%..+1.5%), 2 = BUY (> +1.5%)
    conditions = [
        out["target_return_24h"] < SELL_THRESHOLD_PCT,
        out["target_return_24h"] > BUY_THRESHOLD_PCT,
    ]
    out["target_action"] = np.select(conditions, [0, 2], default=1).astype(int)

    # Drop warm-up rows where core indicators are NaN and tail rows without forward 24h labels
    valid_mask = (
        out["target_return_24h"].notna()
        & out["target_volatility_24h"].notna()
        & out["rsi_14"].notna()
        & out["ema_50_ratio"].notna()
        & out["ret_7d"].notna()
    )
    return out.loc[valid_mask].reset_index(drop=True)


def build_pooled_training_dataset(
    ohlcv_by_symbol: dict[str, pd.DataFrame],
    timeframe: str = "4h",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build a chronologically sorted pooled multi-coin training set and missing-value audit."""
    frames: list[pd.DataFrame] = []
    audit = {"raw_rows": 0, "warmup_or_unlabeled_dropped": 0, "clean_training_rows": 0}

    for sym, raw_df in ohlcv_by_symbol.items():
        if raw_df is None or raw_df.empty:
            continue
        audit["raw_rows"] += len(raw_df)
        feat_df = engineer_features(raw_df, timeframe=timeframe)
        labeled_df = add_supervised_targets(feat_df, timeframe=timeframe)
        labeled_df["symbol"] = sym
        audit["clean_training_rows"] += len(labeled_df)
        frames.append(labeled_df)

    audit["warmup_or_unlabeled_dropped"] = audit["raw_rows"] - audit["clean_training_rows"]
    if not frames:
        raise ValueError("No valid OHLCV training rows available across symbols.")

    # Sort strictly by timestamp (and symbol deterministically on ties) for chronological CV
    pooled = pd.concat(frames, ignore_index=True)
    pooled = pooled.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return pooled, audit
