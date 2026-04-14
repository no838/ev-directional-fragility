from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd


def _future_max(series: pd.Series, horizon: int) -> pd.Series:
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    for i in range(len(values)):
        window = values[i + 1 : i + 1 + horizon]
        if len(window):
            out[i] = np.nanmax(window)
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
    top = s.nlargest(k).index
    return float(y.loc[top].mean())


def make_future_event_labels(series: pd.Series, horizon: int, quantile: float) -> pd.DataFrame:
    future_peak = _future_max(series, horizon)
    threshold = float(series.quantile(quantile))
    event = (future_peak >= threshold).astype(float)
    event[future_peak.isna()] = np.nan
    return pd.DataFrame(
        {
            "future_peak": future_peak,
            "event": event,
            "threshold": threshold,
        }
    )


def evaluate_predictors(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: Iterable[str],
    horizons: Iterable[int],
    quantile: float = 0.9,
) -> pd.DataFrame:
    target = df[target_col].astype(float)
    rows: List[dict] = []

    for horizon in horizons:
        labels = make_future_event_labels(target, horizon=horizon, quantile=quantile)
        for predictor in predictor_cols:
            scores = df[predictor].astype(float)
            auc_pos = _auroc(labels["event"], scores)
            auc_neg = _auroc(labels["event"], -scores)

            if np.isnan(auc_pos) and np.isnan(auc_neg):
                orientation = "none"
                auc = np.nan
                signed_scores = scores
            elif np.nan_to_num(auc_pos, nan=-np.inf) >= np.nan_to_num(auc_neg, nan=-np.inf):
                orientation = "positive"
                auc = auc_pos
                signed_scores = scores
            else:
                orientation = "negative"
                auc = auc_neg
                signed_scores = -scores

            precision = _topk_precision(labels["event"], signed_scores, frac=0.2)
            mean_event = float(signed_scores[labels["event"] == 1].mean())
            mean_nonevent = float(signed_scores[labels["event"] == 0].mean())
            rows.append(
                {
                    "target": target_col,
                    "horizon_months": horizon,
                    "predictor": predictor,
                    "event_quantile": quantile,
                    "orientation": orientation,
                    "auroc": auc,
                    "top20_precision": precision,
                    "mean_score_event": mean_event,
                    "mean_score_nonevent": mean_nonevent,
                    "score_gap": mean_event - mean_nonevent,
                    "event_rate": float(labels["event"].mean()),
                }
            )
    return pd.DataFrame(rows)
