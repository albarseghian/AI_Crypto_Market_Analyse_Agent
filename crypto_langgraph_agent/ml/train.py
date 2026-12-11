"""Standalone CLI (`python -m ml.train`) to sync 365d OHLCV candles and train ML artifacts."""

from __future__ import annotations

import logging
import sys

from ml.data_fetcher import MarketDataFetcher
from ml.features import bars_per_day_for_timeframe, build_pooled_training_dataset
from ml.models import ARTIFACTS_DIR, train_and_evaluate_models


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("ml.train")

    fetcher = MarketDataFetcher()
    logger.info("Syncing 365 days of 4h and 1d OHLCV data for %d symbols...", len(fetcher.symbols))
    sync_summary = fetcher.sync_all_ohlcv(timeframes=("4h", "1d"), days=365, incremental=True)
    for tf, counts in sync_summary.items():
        logger.info("Synced %s candles: %s", tf, counts)

    ohlcv_4h = fetcher.load_all_ohlcv(timeframe="4h", days=370)
    pooled_df, audit = build_pooled_training_dataset(ohlcv_4h, timeframe="4h")
    logger.info(
        "Dataset ready: %d clean rows across %d symbols (raw=%d, warmup/tail dropped=%d)",
        audit["clean_training_rows"],
        pooled_df["symbol"].nunique(),
        audit["raw_rows"],
        audit["warmup_or_unlabeled_dropped"],
    )

    metrics = train_and_evaluate_models(
        pooled_df=pooled_df,
        n_splits=5,
        bars_per_day=bars_per_day_for_timeframe("4h"),
        artifacts_dir=ARTIFACTS_DIR,
    )
    metrics["missing_value_audit"] = audit
    import json
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    logger.info(
        "Training complete! OOS Accuracy=%.2f%% (Naive=%.2f%%) | Macro-F1=%.3f | Return MAE=%.2f%% | Volatility MAE=%.2f%%",
        metrics["oos_accuracy"] * 100.0,
        metrics["naive_majority_baseline_accuracy"] * 100.0,
        metrics["oos_f1_macro"],
        metrics["return_regressor_oos_mae_pct"],
        metrics["volatility_regressor_oos_mae_pct"],
    )
    logger.info("Saved model artifacts & metrics.json to %s", ARTIFACTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
