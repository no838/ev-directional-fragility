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

from analysis.config import OUTPUT_ROOT
from analysis.hardened_benchmark import evaluate_future_gain_oos
from run_ev_mechanism_lock import (
    GAIN_QUANTILE,
    HORIZON,
    build_modeling,
    build_pair_table,
    build_segment_features,
    get_h3_stable_segments,
    residualize_predictors,
)


TARGET_KEY = "shock"
TARGET_COL = "shock_lagged_z12"
Q_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]
N_REPS = 10
BASE_SEED = 20260409


def get_predictor_map(stable: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_csv(OUTPUT_ROOT / "ev_mass_segment_mechanism_multitarget_map.csv")
    m = m[(m["target_key"] == TARGET_KEY) & (m["horizon_months"] == HORIZON)].copy()
    m = m[m["segment"].isin(stable["segment"])].copy()
    return m.reset_index(drop=True)


def eval_one(df: pd.DataFrame, train_mask: pd.Series, predictor: str) -> pd.Series:
    return evaluate_future_gain_oos(
        df,
        target_col=TARGET_COL,
        predictor_cols=[predictor],
        horizons=[HORIZON],
        train_mask=train_mask,
        quantile=GAIN_QUANTILE,
    ).iloc[0]


def apply_random_sym(pair_df: pd.DataFrame, q: float, seed: int) -> pd.DataFrame:
    out = pair_df.copy()
    if q <= 0:
        out["pair_abs_imbalance"] = np.abs(out["ab"] - out["ba"])
        out["pair_asymmetry"] = np.where(out["pair_total"] > 0, out["pair_abs_imbalance"] / out["pair_total"], np.nan)
        return out
    rng = np.random.default_rng(seed)
    for (_, _), idx in out.groupby(["date", "segment"]).groups.items():
        ids = np.asarray(list(idx))
        n = ids.size
        if n == 0:
            continue
        k = int(np.floor(q * n))
        if q > 0 and k == 0:
            k = 1
        k = min(k, n)
        selected = rng.choice(ids, size=k, replace=False)
        avg = 0.5 * (out.loc[selected, "ab"] + out.loc[selected, "ba"])
        out.loc[selected, "ab"] = avg
        out.loc[selected, "ba"] = avg
    out["pair_abs_imbalance"] = np.abs(out["ab"] - out["ba"])
    out["pair_asymmetry"] = np.where(out["pair_total"] > 0, out["pair_abs_imbalance"] / out["pair_total"], np.nan)
    return out


def evaluate_models(
    pred_map: pd.DataFrame,
    orig_model: pd.DataFrame,
    variant_model: pd.DataFrame,
    train_mask: pd.Series,
    q: float,
    rep: int,
) -> list[dict]:
    rows: list[dict] = []
    for row in pred_map.itertuples(index=False):
        selected = [
            ("directional", str(row.best_directional_predictor).replace("__train_resid", "") + "__train_resid"),
            ("undirected", str(row.best_undirected_predictor).replace("__train_resid", "") + "__train_resid"),
        ]
        for cls, pred in selected:
            if pred not in orig_model.columns or pred not in variant_model.columns:
                continue
            r_orig = eval_one(orig_model, train_mask, pred)
            r_var = eval_one(variant_model, train_mask, pred)
            rows.append(
                {
                    "q_sym_fraction": q,
                    "replicate": rep,
                    "segment": row.segment,
                    "predictor_class": cls,
                    "predictor": pred,
                    "test_auroc_original": float(r_orig["test_auroc"]),
                    "test_auroc_variant": float(r_var["test_auroc"]),
                    "delta_orig_minus_variant": float(r_orig["test_auroc"] - r_var["test_auroc"]),
                    "test_top20_precision_original": float(r_orig["test_top20_precision"]),
                    "test_top20_precision_variant": float(r_var["test_top20_precision"]),
                    "delta_top20_precision_orig_minus_variant": float(
                        r_orig["test_top20_precision"] - r_var["test_top20_precision"]
                    ),
                }
            )
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = (
        df.groupby(["q_sym_fraction", "predictor_class"], as_index=False)
        .agg(
            mean_variant_auroc=("test_auroc_variant", "mean"),
            median_variant_auroc=("test_auroc_variant", "median"),
            mean_drop=("delta_orig_minus_variant", "mean"),
            positive_drop_share=("delta_orig_minus_variant", lambda x: float((x > 0).mean())),
            mean_variant_top20_precision=("test_top20_precision_variant", "mean"),
            mean_drop_top20_precision=("delta_top20_precision_orig_minus_variant", "mean"),
        )
        .sort_values(["predictor_class", "q_sym_fraction"])
        .reset_index(drop=True)
    )
    return out


def plot_summary(summary: pd.DataFrame, out_path: Path) -> None:
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, cls, color in [
        (axes[0], "directional", "#1f77b4"),
        (axes[1], "undirected", "#2ca02c"),
    ]:
        sub = summary[summary["predictor_class"] == cls].sort_values("q_sym_fraction")
        if sub.empty:
            continue
        ax.plot(sub["q_sym_fraction"], sub["mean_variant_auroc"], marker="o", color=color)
        ax.set_title(f"{cls} predictors")
        ax.set_xlabel("Random symmetrization fraction q")
        ax.set_ylabel("Mean test AUROC")
        ax.grid(alpha=0.2)
    plt.savefig(out_path, dpi=220)
    plt.close()


def build_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "# H3 Shock Random Symmetrization Dose",
        "",
        f"Target: `{TARGET_KEY}` | Horizon: `{HORIZON}`",
        f"q levels: {', '.join([str(x) for x in Q_LEVELS])} | reps per q: {N_REPS}",
        "",
    ]
    if summary.empty:
        lines.extend(["No evaluable rows.", ""])
        return "\n".join(lines)
    for cls in ["directional", "undirected"]:
        lines.extend([f"## {cls}", ""])
        sub = summary[summary["predictor_class"] == cls].sort_values("q_sym_fraction")
        for row in sub.itertuples(index=False):
            lines.append(
                f"- q={row.q_sym_fraction:.2f} | mean_variant_auroc={row.mean_variant_auroc:.3f} | "
                f"mean_drop={row.mean_drop:.3f} | positive_drop_share={row.positive_drop_share:.3f} | "
                f"mean_variant_top20_precision={row.mean_variant_top20_precision:.3f} | "
                f"mean_drop_top20_precision={row.mean_drop_top20_precision:.3f}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stable = get_h3_stable_segments()
    pred_map = get_predictor_map(stable)

    needed = set()
    for row in pred_map.itertuples(index=False):
        needed.add(str(row.best_directional_predictor).replace("__train_resid", ""))
        needed.add(str(row.best_undirected_predictor).replace("__train_resid", ""))
    predictors = sorted(needed)

    base_pairs = build_pair_table(symmetrized=False)
    orig_wide = build_segment_features(base_pairs)
    orig_model, train_mask = build_modeling(orig_wide)
    orig_model = residualize_predictors(orig_model, train_mask, predictors)

    rows: list[dict] = []
    for q in Q_LEVELS:
        for rep in range(1, N_REPS + 1):
            seed = BASE_SEED + int(q * 1000) + rep
            pair_variant = apply_random_sym(base_pairs, q=q, seed=seed)
            wide_variant = build_segment_features(pair_variant)
            model_variant, _ = build_modeling(wide_variant)
            model_variant = residualize_predictors(model_variant, train_mask, predictors)
            rows.extend(evaluate_models(pred_map, orig_model, model_variant, train_mask, q=q, rep=rep))

    out = pd.DataFrame(rows)
    summary = summarize(out)

    out_csv = OUTPUT_ROOT / "ev_h3_shock_random_sym_dose.csv"
    out_summary = OUTPUT_ROOT / "ev_h3_shock_random_sym_dose_summary.csv"
    out_md = OUTPUT_ROOT / "ev_h3_shock_random_sym_dose.md"
    out_png = OUTPUT_ROOT / "ev_h3_shock_random_sym_dose.png"

    out.to_csv(out_csv, index=False)
    summary.to_csv(out_summary, index=False)
    out_md.write_text(build_markdown(summary), encoding="utf-8")
    plot_summary(summary, out_png)

    print(f"Wrote table: {out_csv}")
    print(f"Wrote summary table: {out_summary}")
    print(f"Wrote summary md: {out_md}")
    print(f"Wrote figure: {out_png}")


if __name__ == "__main__":
    main()
