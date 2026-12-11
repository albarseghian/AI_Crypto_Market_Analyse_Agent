"""Walk-forward time-series ML training & inference for Crypto Action & Return/Volatility models."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.features import ACTION_LABELS, FEATURE_COLUMNS, engineer_features

try:
    from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6
except ImportError:  # pragma: no cover
    FrozenEstimator = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

CLASSIFIER_PATH = ARTIFACTS_DIR / "action_classifier.joblib"
RETURN_REG_PATH = ARTIFACTS_DIR / "return_regressor.joblib"
VOL_REG_PATH = ARTIFACTS_DIR / "volatility_regressor.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


class ChronologicalCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a base pipeline with leak-free chronological probability calibration.

    Fits the base VotingClassifier on the earlier 85% of the training window (with balanced
    sample weights so the KEEP band does not drown directional BUY/SELL signals), leaves a
    purge gap to avoid 24h target overlap, and calibrates `[P(SELL), P(KEEP), P(BUY)]` on
    the most recent 15% validation slice.
    """

    def __init__(self, base_estimator: Pipeline, purge_rows: int = 60, cal_fraction: float = 0.15) -> None:
        self.base_estimator = base_estimator
        self.purge_rows = purge_rows
        self.cal_fraction = cal_fraction

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "ChronologicalCalibratedClassifier":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n = len(y_arr)
        cal_size = max(120, int(n * self.cal_fraction))
        split_idx = n - cal_size - self.purge_rows

        self.classes_ = np.array([0, 1, 2], dtype=int)

        if split_idx > 300:
            X_sub, y_sub = X_arr[:split_idx], y_arr[:split_idx]
            X_cal, y_cal = X_arr[split_idx + self.purge_rows :], y_arr[split_idx + self.purge_rows :]
            if len(np.unique(y_sub)) == 3 and len(np.unique(y_cal)) == 3:
                fitted_base = clone(self.base_estimator)
                sw_sub = compute_sample_weight("balanced", y_sub)
                fitted_base.fit(X_sub, y_sub, model__sample_weight=sw_sub)

                if FrozenEstimator is not None:
                    cal = CalibratedClassifierCV(FrozenEstimator(fitted_base), method="sigmoid")
                    cal.fit(X_cal, y_cal)
                    self.model_ = cal
                    return self

        # Fallback if dataset is small or a slice lacks all 3 classes
        fitted_full = clone(self.base_estimator)
        sw_full = compute_sample_weight("balanced", y_arr)
        fitted_full.fit(X_arr, y_arr, model__sample_weight=sw_full)
        self.model_ = fitted_full
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return self.model_.predict_proba(X_arr)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


def build_action_classifier_pipeline(purge_rows: int = 60) -> ChronologicalCalibratedClassifier:
    """Create VotingClassifier (XGBClassifier + RandomForestClassifier) with strict fold preprocessing."""
    xgb_clf = XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=8,
        reg_alpha=0.5,
        reg_lambda=1.5,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf = RandomForestClassifier(
        n_estimators=240,
        max_depth=7,
        min_samples_leaf=18,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    voting = VotingClassifier(
        estimators=[("xgb", xgb_clf), ("rf", rf_clf)],
        voting="soft",
        weights=[1.2, 1.0],
    )
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", voting),
        ]
    )
    return ChronologicalCalibratedClassifier(base_estimator=pipe, purge_rows=purge_rows)


def build_regressor_pipeline(n_estimators: int = 200) -> Pipeline:
    """Create GradientBoostingRegressor pipeline with leak-free fold-level imputation & scaling."""
    gbr = GradientBoostingRegressor(
        loss="huber",
        alpha=0.85,
        n_estimators=n_estimators,
        max_depth=3,
        learning_rate=0.04,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", gbr),
        ]
    )


def train_and_evaluate_models(
    pooled_df: pd.DataFrame,
    n_splits: int = 5,
    bars_per_day: int = 6,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Perform walk-forward TimeSeriesSplit evaluation, persist trained models, and save metrics."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    n_symbols = max(1, pooled_df["symbol"].nunique())
    purge_gap = bars_per_day * n_symbols  # 24h purge gap across all symbols prevents target leakage

    X = pooled_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_cls = pooled_df["target_action"].to_numpy(dtype=int)
    y_ret = pooled_df["target_return_24h"].to_numpy(dtype=float)
    y_vol = pooled_df["target_volatility_24h"].to_numpy(dtype=float)

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=purge_gap)

    oof_true_cls: list[np.ndarray] = []
    oof_pred_cls: list[np.ndarray] = []
    oof_prob_cls: list[np.ndarray] = []
    oof_true_ret: list[np.ndarray] = []
    oof_pred_ret: list[np.ndarray] = []
    oof_true_vol: list[np.ndarray] = []
    oof_pred_vol: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_cls_tr, y_cls_val = y_cls[train_idx], y_cls[val_idx]
        y_ret_tr, y_ret_val = y_ret[train_idx], y_ret[val_idx]
        y_vol_tr, y_vol_val = y_vol[train_idx], y_vol[val_idx]

        clf = build_action_classifier_pipeline(purge_rows=purge_gap)
        clf.fit(X_tr, y_cls_tr)
        val_probs = clf.predict_proba(X_val)
        val_preds = np.argmax(val_probs, axis=1)

        ret_reg = build_regressor_pipeline(n_estimators=200)
        ret_reg.fit(X_tr, y_ret_tr)
        val_ret_preds = ret_reg.predict(X_val)

        vol_reg = build_regressor_pipeline(n_estimators=180)
        vol_reg.fit(X_tr, y_vol_tr)
        val_vol_preds = np.clip(vol_reg.predict(X_val), 0.25, None)

        f_acc = float(accuracy_score(y_cls_val, val_preds))
        f_f1_macro = float(f1_score(y_cls_val, val_preds, average="macro", zero_division=0))
        f_f1_weighted = float(f1_score(y_cls_val, val_preds, average="weighted", zero_division=0))
        f_ret_mae = float(mean_absolute_error(y_ret_val, val_ret_preds))
        f_vol_mae = float(mean_absolute_error(y_vol_val, val_vol_preds))

        fold_metrics.append(
            {
                "fold": fold_idx,
                "train_samples": int(len(train_idx)),
                "val_samples": int(len(val_idx)),
                "accuracy": round(f_acc, 4),
                "f1_macro": round(f_f1_macro, 4),
                "f1_weighted": round(f_f1_weighted, 4),
                "return_mae_pct": round(f_ret_mae, 4),
                "volatility_mae_pct": round(f_vol_mae, 4),
            }
        )
        logger.info(
            "Fold %d/%d | Acc=%.3f | Macro-F1=%.3f | Ret MAE=%.2f%% | Vol MAE=%.2f%%",
            fold_idx,
            n_splits,
            f_acc,
            f_f1_macro,
            f_ret_mae,
            f_vol_mae,
        )

        oof_true_cls.append(y_cls_val)
        oof_pred_cls.append(val_preds)
        oof_prob_cls.append(val_probs)
        oof_true_ret.append(y_ret_val)
        oof_pred_ret.append(val_ret_preds)
        oof_true_vol.append(y_vol_val)
        oof_pred_vol.append(val_vol_preds)

    all_true_cls = np.concatenate(oof_true_cls)
    all_pred_cls = np.concatenate(oof_pred_cls)
    all_prob_cls = np.concatenate(oof_prob_cls)
    all_true_ret = np.concatenate(oof_true_ret)
    all_pred_ret = np.concatenate(oof_pred_ret)
    all_true_vol = np.concatenate(oof_true_vol)
    all_pred_vol = np.concatenate(oof_pred_vol)

    # Naive majority-class baseline for honest comparison
    majority_class = int(np.bincount(all_true_cls).argmax())
    naive_acc = float(np.mean(all_true_cls == majority_class))

    # High-confidence directional precision (P(BUY) >= 0.55 or P(SELL) >= 0.55)
    high_conf_buy_mask = all_prob_cls[:, 2] >= 0.55
    high_conf_buy_hit_rate = (
        float(np.mean(all_true_ret[high_conf_buy_mask] > 0.0))
        if np.any(high_conf_buy_mask)
        else 0.0
    )

    oos_accuracy = float(accuracy_score(all_true_cls, all_pred_cls))
    oos_f1_macro = float(f1_score(all_true_cls, all_pred_cls, average="macro", zero_division=0))
    oos_f1_weighted = float(f1_score(all_true_cls, all_pred_cls, average="weighted", zero_division=0))
    cm = confusion_matrix(all_true_cls, all_pred_cls, labels=[0, 1, 2]).tolist()

    # Fit final production models on full historical dataset
    final_clf = build_action_classifier_pipeline(purge_rows=purge_gap)
    final_clf.fit(X, y_cls)

    final_ret_reg = build_regressor_pipeline(n_estimators=220)
    final_ret_reg.fit(X, y_ret)

    final_vol_reg = build_regressor_pipeline(n_estimators=200)
    final_vol_reg.fit(X, y_vol)

    joblib.dump(final_clf, artifacts_dir / "action_classifier.joblib")
    joblib.dump(final_ret_reg, artifacts_dir / "return_regressor.joblib")
    joblib.dump(final_vol_reg, artifacts_dir / "volatility_regressor.joblib")

    class_dist = {
        ACTION_LABELS[c]: int(np.sum(y_cls == c)) for c in (0, 1, 2)
    }

    metrics: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": int(len(pooled_df)),
        "symbols_count": int(n_symbols),
        "features": FEATURE_COLUMNS,
        "class_distribution": class_dist,
        "cv_scheme": f"Walk-Forward TimeSeriesSplit (n_splits={n_splits}, purge_gap={purge_gap})",
        "oos_accuracy": round(oos_accuracy, 4),
        "oos_f1_macro": round(oos_f1_macro, 4),
        "oos_f1_weighted": round(oos_f1_weighted, 4),
        "naive_majority_baseline_accuracy": round(naive_acc, 4),
        "high_conf_buy_positive_24h_rate": round(high_conf_buy_hit_rate, 4),
        "high_conf_buy_sample_count": int(np.sum(high_conf_buy_mask)),
        "confusion_matrix_labels": ["SELL", "KEEP", "BUY"],
        "confusion_matrix": cm,
        "return_regressor_oos_mae_pct": round(float(mean_absolute_error(all_true_ret, all_pred_ret)), 4),
        "return_regressor_oos_rmse_pct": round(float(np.sqrt(mean_squared_error(all_true_ret, all_pred_ret))), 4),
        "volatility_regressor_oos_mae_pct": round(float(mean_absolute_error(all_true_vol, all_pred_vol)), 4),
        "volatility_regressor_oos_rmse_pct": round(float(np.sqrt(mean_squared_error(all_true_vol, all_pred_vol))), 4),
        "folds": fold_metrics,
    }

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


class CryptoMLPredictor:
    """Loads persisted local ML artifacts and performs live inference across all 10 coins."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.classifier = joblib.load(self.artifacts_dir / "action_classifier.joblib")
        self.return_regressor = joblib.load(self.artifacts_dir / "return_regressor.joblib")
        self.volatility_regressor = joblib.load(self.artifacts_dir / "volatility_regressor.joblib")
        metrics_file = self.artifacts_dir / "metrics.json"
        self.metrics: dict[str, Any] = (
            json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
        )

    def predict_coin(
        self,
        symbol: str,
        ohlcv_df: pd.DataFrame,
        spot_info: dict[str, Any],
        timeframe: str = "4h",
    ) -> dict[str, Any]:
        live_price = float(spot_info.get("price") or 0.0)
        feat_df = engineer_features(ohlcv_df, timeframe=timeframe, live_price=live_price if live_price > 0 else None)
        if feat_df.empty:
            raise ValueError(f"Insufficient OHLCV history to engineer features for {symbol}")

        latest = feat_df.iloc[-1]
        X_row = latest[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)

        probs = self.classifier.predict_proba(X_row)[0]
        p_sell, p_keep, p_buy = float(probs[0]), float(probs[1]), float(probs[2])
        pred_cls_idx = int(np.argmax(probs))
        raw_action = ACTION_LABELS[pred_cls_idx]

        exp_ret_24h = float(self.return_regressor.predict(X_row)[0])
        exp_vol_24h = float(max(0.35, self.volatility_regressor.predict(X_row)[0]))

        price = live_price if live_price > 0 else float(latest["close"])
        change_24h = float(spot_info.get("change_24h_pct", latest.get("ret_1d", 0.0)))

        return {
            "symbol": symbol,
            "coin": symbol.split("/")[0],
            "price": price,
            "change_24h_pct": round(change_24h, 2),
            "raw_ml_action": raw_action,
            "final_action": raw_action,  # May be downgraded to KEEP by deterministic_risk_node
            "p_sell": round(p_sell, 4),
            "p_keep": round(p_keep, 4),
            "p_buy": round(p_buy, 4),
            "confidence": round(float(max(p_sell, p_keep, p_buy)), 4),
            "expected_return_24h": round(exp_ret_24h, 3),
            "expected_volatility": round(exp_vol_24h, 3),
            "rsi_14": round(float(latest["rsi_14"]), 2),
            "macd_hist_norm": round(float(latest["macd_hist_norm"]), 4),
            "ema_9_ratio": round(float(latest["ema_9_ratio"]), 2),
            "ema_21_ratio": round(float(latest["ema_21_ratio"]), 2),
            "ema_50_ratio": round(float(latest["ema_50_ratio"]), 2),
            "bb_pband": round(float(latest["bb_pband"]), 3),
            "atr_14_norm": round(float(latest["atr_14_norm"]), 3),
            "volume_zscore": round(float(latest["volume_zscore"]), 2),
            "ret_1d": round(float(latest["ret_1d"]), 2),
            "ret_3d": round(float(latest["ret_3d"]), 2),
            "ret_7d": round(float(latest["ret_7d"]), 2),
        }
