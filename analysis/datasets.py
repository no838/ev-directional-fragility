from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .config import (
    MASS_DWRC_FILE,
    MASS_EDGE_FILE,
    MF_MONTHLY_FILE,
    VALUE_DWRC_FILE,
    VALUE_EDGE_FILE,
)


EXTREME_THRESHOLD = 1.96


def _zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)
    return (series - series.mean()) / std


def _gini_abs(values: pd.Series) -> float:
    x = np.abs(values.to_numpy(dtype=float)) + 1e-12
    if len(x) == 0:
        return 0.0
    x.sort()
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def _kurtosis_population(values: pd.Series) -> float:
    x = values.to_numpy(dtype=float)
    if len(x) < 4:
        return 0.0
    mu = x.mean()
    sigma = x.std(ddof=0)
    if sigma == 0:
        return 0.0
    centered = (x - mu) / sigma
    return float(np.mean(centered ** 4))


def _standardize_time_components(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        out[f"{col}_z"] = _zscore(out[col].astype(float))
    return out


def load_monthly_structural_metrics() -> pd.DataFrame:
    df = pd.read_csv(MF_MONTHLY_FILE, parse_dates=["date"])
    df = df[df["segment"] == "All"].copy()

    label_map = {
        "value-weighted": "value",
        "mass-weighted": "mass",
    }
    df["layer"] = df["metric"].map(label_map)
    keep = ["date", "layer", "F_t", "C_t", "D_t", "top10_share", "MF_t", "Nt", "Et"]
    df = df[keep].copy()

    wide = (
        df.set_index(["date", "layer"])
        .unstack("layer")
        .sort_index(axis=1)
    )
    wide.columns = [f"{metric}_{layer}" for metric, layer in wide.columns]
    return wide.reset_index().sort_values("date").reset_index(drop=True)


def load_monthly_total_flows() -> pd.DataFrame:
    def summarize(path: str | pd.PathLike, value_col: str, prefix: str) -> pd.DataFrame:
        frame = pd.read_csv(path)
        frame["date"] = pd.to_datetime(frame["ym"], format="%Y-%m")
        monthly = (
            frame.groupby("date", as_index=False)[value_col]
            .sum()
            .rename(columns={value_col: f"total_flow_{prefix}"})
        )
        return monthly

    value = summarize(VALUE_EDGE_FILE, "tradeValue", "value")
    mass = summarize(MASS_EDGE_FILE, "netWgt", "mass")
    merged = value.merge(mass, on="date", how="outer").sort_values("date")
    return merged.reset_index(drop=True)


@dataclass(frozen=True)
class LayerSpec:
    name: str
    path: str


def _load_layer_risk(layer: LayerSpec) -> pd.DataFrame:
    df = pd.read_csv(layer.path)
    df["date"] = pd.to_datetime(df["ym"], format="%Y-%m")

    monthly_mean = (
        df.groupby(["date", "segment", "country"], as_index=False)[["DWRC", "ShockAmp"]]
        .mean()
        .sort_values(["date", "segment", "country"])
    )

    monthly_mean["dwrc_z_cs"] = monthly_mean.groupby("date")["DWRC"].transform(_zscore)
    monthly_mean["shock_z_cs"] = monthly_mean.groupby("date")["ShockAmp"].transform(_zscore)

    stats = monthly_mean.groupby("date").agg(
        extreme_fraction_dwrc=("dwrc_z_cs", lambda s: float((np.abs(s) > EXTREME_THRESHOLD).mean())),
        extreme_fraction_shock=("shock_z_cs", lambda s: float((np.abs(s) > EXTREME_THRESHOLD).mean())),
        gini_abs_dwrc=("dwrc_z_cs", _gini_abs),
        gini_abs_shock=("shock_z_cs", _gini_abs),
        kurtosis_dwrc=("dwrc_z_cs", _kurtosis_population),
        kurtosis_shock=("shock_z_cs", _kurtosis_population),
        mean_abs_dwrc=("dwrc_z_cs", lambda s: float(np.abs(s).mean())),
        mean_abs_shock=("shock_z_cs", lambda s: float(np.abs(s).mean())),
    ).reset_index()

    stats = _standardize_time_components(
        stats,
        [
            "extreme_fraction_dwrc",
            "extreme_fraction_shock",
            "gini_abs_dwrc",
            "gini_abs_shock",
            "kurtosis_dwrc",
            "kurtosis_shock",
        ],
    )

    stats[f"sri_dwrc_{layer.name}"] = stats[
        ["extreme_fraction_dwrc_z", "gini_abs_dwrc_z", "kurtosis_dwrc_z"]
    ].mean(axis=1)
    stats[f"sri_shock_{layer.name}"] = stats[
        ["extreme_fraction_shock_z", "gini_abs_shock_z", "kurtosis_shock_z"]
    ].mean(axis=1)

    rename: Dict[str, str] = {}
    for col in stats.columns:
        if col == "date" or col.startswith("sri_"):
            continue
        rename[col] = f"{col}_{layer.name}"
    return stats.rename(columns=rename)


def load_monthly_risk_indices() -> pd.DataFrame:
    layers = [
        LayerSpec(name="value", path=str(VALUE_DWRC_FILE)),
        LayerSpec(name="mass", path=str(MASS_DWRC_FILE)),
    ]
    merged = None
    for layer in layers:
        layer_df = _load_layer_risk(layer)
        merged = layer_df if merged is None else merged.merge(layer_df, on="date", how="outer")
    return merged.sort_values("date").reset_index(drop=True)


def build_modeling_dataset() -> pd.DataFrame:
    parts = [
        load_monthly_structural_metrics(),
        load_monthly_total_flows(),
        load_monthly_risk_indices(),
    ]
    merged = parts[0]
    for part in parts[1:]:
        merged = merged.merge(part, on="date", how="outer")
    return merged.sort_values("date").reset_index(drop=True)
