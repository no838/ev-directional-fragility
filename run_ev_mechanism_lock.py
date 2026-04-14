#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-codex"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.config import MASS_EDGE_FILE, OUTPUT_ROOT
from analysis.hardened_benchmark import (
    evaluate_future_gain_oos,
    lagged_rolling_zscore,
    residualize_train_test,
    zscore,
)


TRAIN_END = "2019-12-01"
GAIN_QUANTILE = 0.9
HORIZON = 3
MIN_OBS = 36
TARGET_SPECS = {
    "dwrc": "sri_dwrc_mass",
    "shock": "sri_shock_mass",
}


def is_valid_iso3(value: object) -> bool:
    if pd.isna(value):
        return False
    text = str(value).strip().upper()
    if text in {"", "W00", "WORLD", "ALL", "ZZZ", "0"}:
        return False
    return len(text) == 3 and text.isalpha()


def canonicalize_pairs(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["country_a"] = np.where(out["from_country"] <= out["to_country"], out["from_country"], out["to_country"])
    out["country_b"] = np.where(out["from_country"] <= out["to_country"], out["to_country"], out["from_country"])
    out["orientation"] = np.where(out["from_country"] <= out["to_country"], "ab", "ba")
    return out


def hhi_from_mass(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    total = x.sum()
    if total <= 0:
        return 0.0
    shares = x / total
    return float(np.sum(shares ** 2))


def build_pair_table(symmetrized: bool) -> pd.DataFrame:
    edges = pd.read_csv(MASS_EDGE_FILE)
    edges["date"] = pd.to_datetime(edges["ym"] + "-01")
    edges["from_country"] = edges["from_country"].astype(str).str.strip().str.upper()
    edges["to_country"] = edges["to_country"].astype(str).str.strip().str.upper()
    edges["segment"] = edges["segment"].astype(str).str.strip()
    edges = edges[
        (edges["netWgt"] > 0)
        & (edges["from_country"].map(is_valid_iso3))
        & (edges["to_country"].map(is_valid_iso3))
        & (edges["from_country"] != edges["to_country"])
    ].copy()

    base = canonicalize_pairs(edges)
    grouped = (
        base.groupby(["date", "segment", "country_a", "country_b", "orientation"], as_index=False)["netWgt"]
        .sum()
    )
    pivot = (
        grouped.pivot_table(
            index=["date", "segment", "country_a", "country_b"],
            columns="orientation",
            values="netWgt",
            fill_value=0.0,
        )
        .reset_index()
    )
    pivot.columns.name = None
    if "ab" not in pivot.columns:
        pivot["ab"] = 0.0
    if "ba" not in pivot.columns:
        pivot["ba"] = 0.0

    if symmetrized:
        avg = 0.5 * (pivot["ab"] + pivot["ba"])
        pivot["ab"] = avg
        pivot["ba"] = avg

    pivot["pair_total"] = pivot["ab"] + pivot["ba"]
    pivot["pair_abs_imbalance"] = np.abs(pivot["ab"] - pivot["ba"])
    pivot["pair_asymmetry"] = np.where(pivot["pair_total"] > 0, pivot["pair_abs_imbalance"] / pivot["pair_total"], np.nan)
    return pivot[pivot["pair_total"] > 0].copy()


def build_segment_features(pair_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (date, seg), g in pair_df.groupby(["date", "segment"]):
        pair_total = g["pair_total"].to_numpy(dtype=float)
        pair_abs = g["pair_abs_imbalance"].to_numpy(dtype=float)
        pair_asym = g["pair_asymmetry"].to_numpy(dtype=float)
        total_flow = float(pair_total.sum())
        total_abs = float(pair_abs.sum())
        n = len(g)
        top10 = min(10, n)
        top1pct = max(1, int(np.ceil(0.01 * n)))
        rows.append(
            {
                "date": date,
                "segment": seg,
                "dir_weighted_imbalance": float(total_abs / total_flow) if total_flow > 0 else np.nan,
                "dir_mean_pair_asymmetry": float(np.nanmean(pair_asym)),
                # Under exact symmetrization, directional imbalance mass is zero by construction.
                # Use 0.0 (not NaN) to keep predictors comparable in the mechanism-lock counterfactual.
                "dir_top10_absimbalance_share": float(np.sort(pair_abs)[::-1][:top10].sum() / total_abs) if total_abs > 0 else 0.0,
                "dir_absimbalance_hhi": hhi_from_mass(pair_abs),
                "undir_top10_pairflow_share": float(np.sort(pair_total)[::-1][:top10].sum() / total_flow) if total_flow > 0 else np.nan,
                "undir_top1pct_pairflow_share": float(np.sort(pair_total)[::-1][:top1pct].sum() / total_flow) if total_flow > 0 else np.nan,
                "undir_pairflow_hhi": hhi_from_mass(pair_total),
            }
        )
    seg = pd.DataFrame(rows).sort_values(["date", "segment"]).reset_index(drop=True)
    parts = []
    for metric in [
        "dir_weighted_imbalance",
        "dir_mean_pair_asymmetry",
        "dir_top10_absimbalance_share",
        "dir_absimbalance_hhi",
        "undir_top10_pairflow_share",
        "undir_top1pct_pairflow_share",
        "undir_pairflow_hhi",
    ]:
        wide = seg.pivot_table(index="date", columns="segment", values=metric)
        wide.columns = [f"{metric}__{c}" for c in wide.columns]
        parts.append(wide)
    return pd.concat(parts, axis=1).reset_index().sort_values("date").reset_index(drop=True)


def build_modeling(wide_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    modeling = pd.read_csv(OUTPUT_ROOT / "ev_modeling_dataset.csv", parse_dates=["date"])
    merged = modeling.merge(wide_features, on="date", how="left").sort_values("date").reset_index(drop=True).copy()
    merged = merged.assign(time_idx=np.arange(len(merged), dtype=float))
    merged = merged.assign(time_idx_sq=merged["time_idx"] ** 2)
    for key, base_col in TARGET_SPECS.items():
        merged = merged.assign(**{f"{key}_lagged_z12": lagged_rolling_zscore(merged[base_col], window=12, min_periods=6)})
    train_mask = merged["date"] <= TRAIN_END
    return merged, train_mask


def residualize_predictors(df: pd.DataFrame, train_mask: pd.Series, predictors: list[str]) -> pd.DataFrame:
    controls = df[["total_flow_mass", "time_idx", "time_idx_sq"]]
    out = df.copy()
    for col in predictors:
        if col not in out.columns:
            continue
        out[f"{col}__train_resid"] = zscore(residualize_train_test(out[col], controls, train_mask))
    return out


def get_h3_stable_segments() -> pd.DataFrame:
    p = OUTPUT_ROOT / "ev_mass_segment_mechanism_cross_target_stability.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing {p}. This analysis-layer stub expects the precomputed cross-target stability table "
            "to be present in code/outputs/."
        )
    df = pd.read_csv(p)
    stable = df[(df["horizon_months"] == HORIZON) & (df["dominant_match"] == True)].copy()
    stable_out = OUTPUT_ROOT / "ev_h3_mechanism_stable_segments.csv"
    stable.to_csv(stable_out, index=False)
    return stable


def evaluate_selected_predictors(
    stable: pd.DataFrame,
    orig_df: pd.DataFrame,
    sym_df: pd.DataFrame,
    train_mask: pd.Series,
) -> pd.DataFrame:
    rows = []
    for row in stable.itertuples(index=False):
        segment = row.segment
        for target_key in ["dwrc", "shock"]:
            target_col = f"{target_key}_lagged_z12"
            # pull best predictors from multitarget map
            m = pd.read_csv(OUTPUT_ROOT / "ev_mass_segment_mechanism_multitarget_map.csv")
            mrow = m[
                (m["target_key"] == target_key)
                & (m["segment"] == segment)
                & (m["horizon_months"] == HORIZON)
            ]
            if mrow.empty:
                continue
            mr = mrow.iloc[0]
            selected = [
                ("directional", str(mr["best_directional_predictor"]).replace("__train_resid", "")),
                ("undirected", str(mr["best_undirected_predictor"]).replace("__train_resid", "")),
            ]
            for cls, base_pred in selected:
                pred = f"{base_pred}__train_resid"
                if pred not in orig_df.columns or pred not in sym_df.columns:
                    continue
                r_orig = evaluate_future_gain_oos(
                    orig_df,
                    target_col=target_col,
                    predictor_cols=[pred],
                    horizons=[HORIZON],
                    train_mask=train_mask,
                    quantile=GAIN_QUANTILE,
                ).iloc[0]
                r_sym = evaluate_future_gain_oos(
                    sym_df,
                    target_col=target_col,
                    predictor_cols=[pred],
                    horizons=[HORIZON],
                    train_mask=train_mask,
                    quantile=GAIN_QUANTILE,
                ).iloc[0]
                rows.append(
                    {
                        "segment": segment,
                        "target_key": target_key,
                        "predictor_class": cls,
                        "predictor": pred,
                        "orientation_original": r_orig["orientation"],
                        "orientation_symmetrized": r_sym["orientation"],
                        "test_auroc_original": float(r_orig["test_auroc"]),
                        "test_auroc_symmetrized": float(r_sym["test_auroc"]),
                        "delta_auroc_orig_minus_sym": float(r_orig["test_auroc"] - r_sym["test_auroc"]),
                        "test_top20_precision_original": float(r_orig["test_top20_precision"]),
                        "test_top20_precision_symmetrized": float(r_sym["test_top20_precision"]),
                    }
                )
    return pd.DataFrame(rows)


def plot_sym_check(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    targets = ["dwrc", "shock"]
    classes = ["directional", "undirected"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
    for ax, cls in zip(axes, classes):
        sub = df[df["predictor_class"] == cls].copy()
        sub["label"] = sub["segment"] + "::" + sub["target_key"]
        sub = sub.sort_values("delta_auroc_orig_minus_sym", ascending=False)
        ax.barh(sub["label"], sub["delta_auroc_orig_minus_sym"], color="#1f77b4")
        ax.axvline(0, color="black", lw=1)
        ax.set_title(f"{cls} | AUROC(original - sym)")
        ax.set_xlabel("Delta AUROC")
    plt.savefig(out_path, dpi=220)
    plt.close()


def build_markdown(stable: pd.DataFrame, checks: pd.DataFrame) -> str:
    lines = [
        "# H3 Mechanism Lock",
        "",
        "Stable set is defined at horizon 3 with dominant-class agreement across `dwrc` and `shock`.",
        f"Stable segment count: {len(stable)}",
        "",
        "## Stable Segments",
        "",
    ]
    for row in stable.itertuples(index=False):
        lines.append(
            f"- `{row.segment}` | dominant={row.dominant_dwrc} | delta_dwrc={row.delta_dwrc:.3f} | delta_shock={row.delta_shock:.3f}"
        )
    lines.extend(["", "## Symmetrization Check (H3)", ""])
    for cls in ["directional", "undirected"]:
        lines.append(f"### {cls}")
        sub = checks[checks["predictor_class"] == cls].sort_values(
            ["target_key", "delta_auroc_orig_minus_sym"], ascending=[True, False]
        )
        for row in sub.itertuples(index=False):
            lines.append(
                f"- `{row.segment}` / {row.target_key} | "
                f"orig={row.test_auroc_original:.3f}, sym={row.test_auroc_symmetrized:.3f}, "
                f"delta={row.delta_auroc_orig_minus_sym:.3f}"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    stable = get_h3_stable_segments()

    orig_pairs = build_pair_table(symmetrized=False)
    sym_pairs = build_pair_table(symmetrized=True)
    orig_wide = build_segment_features(orig_pairs)
    sym_wide = build_segment_features(sym_pairs)

    orig_model, train_mask = build_modeling(orig_wide)
    sym_model, _ = build_modeling(sym_wide)

    needed_preds = set()
    m = pd.read_csv(OUTPUT_ROOT / "ev_mass_segment_mechanism_multitarget_map.csv")
    for seg in stable["segment"].unique():
        rows = m[(m["segment"] == seg) & (m["horizon_months"] == HORIZON)]
        for _, r in rows.iterrows():
            needed_preds.add(str(r["best_directional_predictor"]).replace("__train_resid", ""))
            needed_preds.add(str(r["best_undirected_predictor"]).replace("__train_resid", ""))
    needed_preds = sorted(needed_preds)

    orig_model = residualize_predictors(orig_model, train_mask, needed_preds)
    sym_model = residualize_predictors(sym_model, train_mask, needed_preds)

    checks = evaluate_selected_predictors(stable, orig_model, sym_model, train_mask)

    stable_out = OUTPUT_ROOT / "ev_h3_mechanism_stable_segments.csv"
    checks_out = OUTPUT_ROOT / "ev_h3_symmetrization_mechanism_check.csv"
    md_out = OUTPUT_ROOT / "ev_h3_mechanism_lock.md"
    fig_out = OUTPUT_ROOT / "ev_h3_symmetrization_mechanism_check.png"

    stable.to_csv(stable_out, index=False)
    checks.to_csv(checks_out, index=False)
    md_out.write_text(build_markdown(stable, checks), encoding="utf-8")
    plot_sym_check(checks, fig_out)

    print(f"Wrote stable set: {stable_out}")
    print(f"Wrote symmetrization check: {checks_out}")
    print(f"Wrote summary: {md_out}")
    print(f"Wrote figure: {fig_out}")


if __name__ == "__main__":
    main()
