from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)
    return (series - series.mean()) / std


def residualize(series: pd.Series, controls: pd.DataFrame) -> pd.Series:
    valid = series.notna()
    for col in controls.columns:
        valid &= controls[col].notna()

    y = series[valid].astype(float).to_numpy()
    if len(y) == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)

    x = controls.loc[valid].astype(float).to_numpy()
    intercept = np.ones((len(x), 1), dtype=float)
    design = np.concatenate([intercept, x], axis=1)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta

    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[valid] = y - fitted
    return out


def residualize_train_test(
    series: pd.Series,
    controls: pd.DataFrame,
    train_mask: pd.Series,
) -> pd.Series:
    valid = series.notna()
    for col in controls.columns:
        valid &= controls[col].notna()

    train_valid = valid & train_mask.astype(bool)
    if train_valid.sum() == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)

    y_train = series[train_valid].astype(float).to_numpy()
    x_train = controls.loc[train_valid].astype(float).to_numpy()
    design_train = np.concatenate([np.ones((len(x_train), 1), dtype=float), x_train], axis=1)
    beta, *_ = np.linalg.lstsq(design_train, y_train, rcond=None)

    out = pd.Series(np.nan, index=series.index, dtype=float)
    all_valid = valid[valid].index
    x_all = controls.loc[all_valid].astype(float).to_numpy()
    design_all = np.concatenate([np.ones((len(x_all), 1), dtype=float), x_all], axis=1)
    fitted_all = design_all @ beta
    out.loc[all_valid] = series.loc[all_valid].astype(float).to_numpy() - fitted_all
    return out


def future_max_gain(series: pd.Series, horizon: int) -> pd.Series:
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    for i in range(len(values)):
        future = values[i + 1 : i + 1 + horizon]
        if len(future):
            out[i] = np.nanmax(future) - values[i]
    return pd.Series(out, index=series.index)


def _auroc(labels: pd.Series, scores: pd.Series) -> float:
    valid = labels.notna() & scores.notna()
    y = labels[valid].astype(int).to_numpy()
    s = scores[valid].astype(float).to_numpy()
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return np.nan
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    pos_rank_sum = ranks[y == 1].sum()
    return float((pos_rank_sum - pos * (pos + 1) / 2) / (pos * neg))


def _topk_precision(labels: pd.Series, scores: pd.Series, frac: float = 0.2) -> float:
    valid = labels.notna() & scores.notna()
    y = labels[valid].astype(int)
    s = scores[valid].astype(float)
    if len(y) == 0:
        return np.nan
    k = max(1, int(np.ceil(len(y) * frac)))
    top_idx = s.nlargest(k).index
    return float(y.loc[top_idx].mean())


def evaluate_future_gain(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: Iterable[str],
    horizons: Iterable[int],
    quantile: float = 0.9,
) -> pd.DataFrame:
    target = df[target_col].astype(float)
    rows: List[dict] = []

    for horizon in horizons:
        gain = future_max_gain(target, horizon=horizon)
        threshold = float(gain.quantile(quantile))
        labels = (gain >= threshold).astype(float)
        labels[gain.isna()] = np.nan

        for predictor in predictor_cols:
            scores = df[predictor].astype(float)
            auc_pos = _auroc(labels, scores)
            auc_neg = _auroc(labels, -scores)

            if np.isnan(auc_pos) and np.isnan(auc_neg):
                orientation = "none"
                auc = np.nan
                signed = scores
            elif np.nan_to_num(auc_pos, nan=-np.inf) >= np.nan_to_num(auc_neg, nan=-np.inf):
                orientation = "positive"
                auc = auc_pos
                signed = scores
            else:
                orientation = "negative"
                auc = auc_neg
                signed = -scores

            rows.append(
                {
                    "target": target_col,
                    "horizon_months": horizon,
                    "predictor": predictor,
                    "gain_quantile": quantile,
                    "threshold": threshold,
                    "orientation": orientation,
                    "auroc": auc,
                    "top20_precision": _topk_precision(labels, signed, frac=0.2),
                    "event_rate": float(labels.mean()),
                    "mean_gain": float(gain.mean()),
                }
            )

    return pd.DataFrame(rows)


def choose_orientation(labels: pd.Series, scores: pd.Series) -> tuple[str, float]:
    auc_pos = _auroc(labels, scores)
    auc_neg = _auroc(labels, -scores)
    if np.isnan(auc_pos) and np.isnan(auc_neg):
        return "none", np.nan
    if np.nan_to_num(auc_pos, nan=-np.inf) >= np.nan_to_num(auc_neg, nan=-np.inf):
        return "positive", auc_pos
    return "negative", auc_neg


def evaluate_future_gain_oos(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: Iterable[str],
    horizons: Iterable[int],
    train_mask: pd.Series,
    quantile: float = 0.9,
) -> pd.DataFrame:
    target = df[target_col].astype(float)
    rows: List[dict] = []

    for horizon in horizons:
        gain = future_max_gain(target, horizon=horizon)
        train_gain = gain[train_mask.astype(bool)]
        threshold = float(train_gain.quantile(quantile))
        labels = (gain >= threshold).astype(float)
        labels[gain.isna()] = np.nan

        train_labels = labels[train_mask.astype(bool)]
        test_labels = labels[~train_mask.astype(bool)]

        for predictor in predictor_cols:
            scores = df[predictor].astype(float)
            train_scores = scores[train_mask.astype(bool)]
            test_scores = scores[~train_mask.astype(bool)]

            orientation, train_auc = choose_orientation(train_labels, train_scores)
            signed_test = test_scores if orientation != "negative" else -test_scores
            test_auc = _auroc(test_labels, signed_test)
            precision = _topk_precision(test_labels, signed_test, frac=0.2)

            rows.append(
                {
                    "target": target_col,
                    "horizon_months": horizon,
                    "predictor": predictor,
                    "gain_quantile": quantile,
                    "threshold_train": threshold,
                    "orientation": orientation,
                    "train_auroc": train_auc,
                    "test_auroc": test_auc,
                    "test_top20_precision": precision,
                    "train_event_rate": float(train_labels.mean()),
                    "test_event_rate": float(test_labels.mean()),
                }
            )

    return pd.DataFrame(rows)
