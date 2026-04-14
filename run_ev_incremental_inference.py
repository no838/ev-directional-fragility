#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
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
from analysis.hardened_benchmark import future_max_gain, residualize_train_test
from run_ev_mechanism_lock import (
    GAIN_QUANTILE,
    HORIZON,
    TRAIN_END,
    build_modeling,
    build_pair_table,
    build_segment_features,
    get_h3_stable_segments,
)


BOOT_REPS = 800
PERM_REPS = 800
BOOT_BLOCK_LEN = 6
RIDGE_ALPHA = 1.0
TARGET_COL = "shock_lagged_z12"
TARGET_KEY = "shock"


@dataclass
class FitResult:
    feature_names: list[str]
    mean_: np.ndarray
    scale_: np.ndarray
    beta_: np.ndarray


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def train_standardize(series: pd.Series, train_mask: pd.Series) -> pd.Series:
    train_vals = series[train_mask.astype(bool)].astype(float)
    mean = float(train_vals.mean())
    std = float(train_vals.std(ddof=0))
    if not np.isfinite(std) or std == 0:
        std = 1.0
    return (series.astype(float) - mean) / std


def auroc(labels: pd.Series, scores: pd.Series) -> float:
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


def topk_precision(labels: pd.Series, scores: pd.Series, frac: float = 0.2) -> tuple[float, int, int]:
    valid = labels.notna() & scores.notna()
    y = labels[valid].astype(int)
    s = scores[valid].astype(float)
    if len(y) == 0:
        return np.nan, 0, 0
    k = max(1, int(np.ceil(len(y) * frac)))
    top_idx = s.nlargest(k).index
    hits = int(y.loc[top_idx].sum())
    return float(y.loc[top_idx].mean()), hits, k


def fit_ridge_logit(
    df: pd.DataFrame,
    features: list[str],
    labels: pd.Series,
    train_mask: pd.Series,
    alpha: float = RIDGE_ALPHA,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> FitResult:
    valid = train_mask.astype(bool) & labels.notna()
    for col in features:
        valid &= df[col].notna()

    x = df.loc[valid, features].astype(float).to_numpy()
    y = labels.loc[valid].astype(float).to_numpy()
    if len(y) == 0:
        raise ValueError("No valid training rows for logistic fit.")

    mean_ = x.mean(axis=0)
    scale_ = x.std(axis=0, ddof=0)
    scale_[~np.isfinite(scale_) | (scale_ == 0)] = 1.0
    x_std = (x - mean_) / scale_
    design = np.concatenate([np.ones((len(x_std), 1), dtype=float), x_std], axis=1)

    beta = np.zeros(design.shape[1], dtype=float)
    penalty = np.eye(design.shape[1], dtype=float)
    penalty[0, 0] = 0.0

    for _ in range(max_iter):
        p = sigmoid(design @ beta)
        w = np.clip(p * (1.0 - p), 1e-6, None)
        grad = design.T @ (p - y) + alpha * (penalty @ beta)
        hess = design.T @ (w[:, None] * design) + alpha * penalty
        step = np.linalg.pinv(hess) @ grad
        beta_new = beta - step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new

    return FitResult(feature_names=features, mean_=mean_, scale_=scale_, beta_=beta)


def predict_proba(df: pd.DataFrame, fit: FitResult) -> pd.Series:
    valid = pd.Series(True, index=df.index)
    for col in fit.feature_names:
        valid &= df[col].notna()
    out = pd.Series(np.nan, index=df.index, dtype=float)
    x = df.loc[valid, fit.feature_names].astype(float).to_numpy()
    x_std = (x - fit.mean_) / fit.scale_
    design = np.concatenate([np.ones((len(x_std), 1), dtype=float), x_std], axis=1)
    out.loc[valid] = sigmoid(design @ fit.beta_)
    return out


def block_bootstrap_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    idx: list[int] = []
    max_start = max(0, n - block_len)
    while len(idx) < n:
        start = int(rng.integers(0, max_start + 1))
        stop = min(start + block_len, n)
        idx.extend(range(start, stop))
    return np.asarray(idx[:n], dtype=int)


def circular_shift(values: pd.Series, rng: np.random.Generator) -> pd.Series:
    x = values.astype(float).to_numpy()
    n = len(x)
    if n <= 1:
        return values.copy()
    shift = int(rng.integers(1, n))
    return pd.Series(np.roll(x, shift), index=values.index, dtype=float)


def build_target_labels(df: pd.DataFrame, train_mask: pd.Series) -> tuple[pd.Series, float]:
    gain = future_max_gain(df[TARGET_COL], horizon=HORIZON)
    threshold = float(gain[train_mask.astype(bool)].quantile(GAIN_QUANTILE))
    labels = (gain >= threshold).astype(float)
    labels[gain.isna()] = np.nan
    return labels, threshold


def extract_shock_h3_map(stable: pd.DataFrame) -> pd.DataFrame:
    mech_map = pd.read_csv(OUTPUT_ROOT / "ev_mass_segment_mechanism_multitarget_map.csv")
    stable_segments = set(stable["segment"].astype(str))
    out = mech_map[
        (mech_map["target_key"] == TARGET_KEY)
        & (mech_map["horizon_months"] == HORIZON)
        & (mech_map["segment"].astype(str).isin(stable_segments))
    ].copy()
    return out.sort_values("segment").reset_index(drop=True)


def prepare_dataset() -> tuple[pd.DataFrame, pd.Series]:
    orig_pairs = build_pair_table(symmetrized=False)
    orig_wide = build_segment_features(orig_pairs)
    merged, train_mask = build_modeling(orig_wide)
    return merged, train_mask


def add_locked_predictors(df: pd.DataFrame, train_mask: pd.Series, pred_map: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    controls = out[["total_flow_mass", "time_idx", "time_idx_sq"]]
    rows = []
    needed: set[str] = set()
    for row in pred_map.itertuples(index=False):
        needed.add(str(row.best_directional_predictor).replace("__train_resid", ""))
        needed.add(str(row.best_undirected_predictor).replace("__train_resid", ""))

    for base_col in sorted(needed):
        resid_col = f"{base_col}__locked_resid"
        out[resid_col] = residualize_train_test(out[base_col], controls, train_mask)

    for row in pred_map.itertuples(index=False):
        rows.append(
            {
                "segment": row.segment,
                "family": "directional",
                "predictor_locked": f"{str(row.best_directional_predictor).replace('__train_resid', '')}__locked_resid",
                "orientation": row.best_directional_orientation,
                "best_test_auroc": float(row.best_directional_auroc),
                "dominant_class": row.dominant_class,
            }
        )
        rows.append(
            {
                "segment": row.segment,
                "family": "undirected",
                "predictor_locked": f"{str(row.best_undirected_predictor).replace('__train_resid', '')}__locked_resid",
                "orientation": row.best_undirected_orientation,
                "best_test_auroc": float(row.best_undirected_auroc),
                "dominant_class": row.dominant_class,
            }
        )
    return out, pd.DataFrame(rows)


def add_composites(df: pd.DataFrame, train_mask: pd.Series, components: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    comp_rows = []
    for family in ["directional", "undirected"]:
        sub = components[components["family"] == family].copy()
        signed_parts = []
        for row in sub.itertuples(index=False):
            sign = -1.0 if str(row.orientation) == "negative" else 1.0
            signed = sign * train_standardize(out[row.predictor_locked], train_mask)
            part_name = f"{row.segment}__{family}"
            out[part_name] = signed
            signed_parts.append(part_name)
            comp_rows.append(
                {
                    "family": family,
                    "segment": row.segment,
                    "predictor_locked": row.predictor_locked,
                    "orientation": row.orientation,
                    "signed_component_col": part_name,
                    "best_test_auroc": row.best_test_auroc,
                    "dominant_class": row.dominant_class,
                }
            )
        comp_col = f"{family}_composite_h3_stable"
        out[comp_col] = train_standardize(out[signed_parts].mean(axis=1), train_mask)
    return out, pd.DataFrame(comp_rows)


def model_specs() -> list[dict]:
    baseline = ["shock_lagged_z12", "total_flow_mass", "time_idx", "time_idx_sq"]
    return [
        {"model_id": "M0", "label": "baseline_state_scale", "features": baseline},
        {"model_id": "M1", "label": "baseline_plus_undirected", "features": baseline + ["undirected_composite_h3_stable"]},
        {"model_id": "M2", "label": "baseline_plus_directional", "features": baseline + ["directional_composite_h3_stable"]},
        {
            "model_id": "M3",
            "label": "baseline_plus_undirected_directional",
            "features": baseline + ["undirected_composite_h3_stable", "directional_composite_h3_stable"],
        },
    ]


def fit_all_models(df: pd.DataFrame, labels: pd.Series, train_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_rows = []
    score_frames = []
    test_mask = ~train_mask.astype(bool)
    for spec in model_specs():
        fit = fit_ridge_logit(df, spec["features"], labels=labels, train_mask=train_mask)
        score = predict_proba(df, fit)
        test_labels = labels[test_mask]
        test_scores = score[test_mask]
        test_auc = auroc(test_labels, test_scores)
        precision, hits, topk = topk_precision(test_labels, test_scores, frac=0.2)
        coef_names = ["intercept"] + spec["features"]
        for name, beta in zip(coef_names, fit.beta_):
            model_rows.append(
                {
                    "model_id": spec["model_id"],
                    "model_label": spec["label"],
                    "coef_name": name,
                    "coef_standardized": float(beta),
                }
            )
        score_frames.append(
            pd.DataFrame(
                {
                    "date": df["date"],
                    "model_id": spec["model_id"],
                    "model_label": spec["label"],
                    "split": np.where(train_mask, "train", "test"),
                    "label": labels,
                    "score": score,
                }
            )
        )
        model_rows.append(
            {
                "model_id": spec["model_id"],
                "model_label": spec["label"],
                "coef_name": "__summary__",
                "coef_standardized": np.nan,
                "n_features": len(spec["features"]),
                "features_spec": " + ".join(spec["features"]),
                "test_auroc": float(test_auc),
                "test_top20_precision": float(precision),
                "test_top20_hits": int(hits),
                "test_topk": int(topk),
                "test_event_rate": float(test_labels.mean()),
                "test_positive_count": int(test_labels.sum()),
                "test_n": int(test_labels.notna().sum()),
                "train_positive_count": int(labels[train_mask.astype(bool)].sum()),
                "train_n": int(labels[train_mask.astype(bool)].notna().sum()),
            }
        )

    model_df = pd.DataFrame(model_rows)
    score_df = pd.concat(score_frames, ignore_index=True)
    summary_df = model_df[model_df["coef_name"] == "__summary__"].copy().reset_index(drop=True)
    coef_df = model_df[model_df["coef_name"] != "__summary__"].copy().reset_index(drop=True)
    return summary_df, coef_df.merge(
        summary_df[["model_id", "model_label", "features_spec"]], on=["model_id", "model_label"], how="left"
    ), score_df


def bootstrap_deltas(score_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    compare_specs = [
        ("M1", "M0", "undirected_vs_baseline"),
        ("M2", "M0", "directional_vs_baseline"),
        ("M3", "M1", "directional_increment_over_undirected"),
    ]
    test = score_df[score_df["split"] == "test"].copy()
    labels = test[test["model_id"] == "M0"]["label"].reset_index(drop=True)
    n = len(labels)
    rng = np.random.default_rng(20260409)
    rows = []
    for rep in range(1, BOOT_REPS + 1):
        idx = block_bootstrap_indices(n=n, block_len=BOOT_BLOCK_LEN, rng=rng)
        labels_b = labels.iloc[idx].reset_index(drop=True)
        for alt, ref, compare_id in compare_specs:
            alt_scores = test[test["model_id"] == alt]["score"].reset_index(drop=True).iloc[idx].reset_index(drop=True)
            ref_scores = test[test["model_id"] == ref]["score"].reset_index(drop=True).iloc[idx].reset_index(drop=True)
            alt_auc = auroc(labels_b, alt_scores)
            ref_auc = auroc(labels_b, ref_scores)
            alt_p, _, _ = topk_precision(labels_b, alt_scores, frac=0.2)
            ref_p, _, _ = topk_precision(labels_b, ref_scores, frac=0.2)
            rows.append(
                {
                    "bootstrap_rep": rep,
                    "compare_id": compare_id,
                    "alt_model": alt,
                    "ref_model": ref,
                    "delta_auroc": float(alt_auc - ref_auc),
                    "delta_top20_precision": float(alt_p - ref_p),
                }
            )
    boot = pd.DataFrame(rows)
    summary = (
        boot.groupby(["compare_id", "alt_model", "ref_model"], as_index=False)
        .agg(
            delta_auroc_mean=("delta_auroc", "mean"),
            delta_auroc_ci95_low=("delta_auroc", lambda x: float(np.nanquantile(x, 0.025))),
            delta_auroc_ci95_high=("delta_auroc", lambda x: float(np.nanquantile(x, 0.975))),
            delta_top20_precision_mean=("delta_top20_precision", "mean"),
            delta_top20_precision_ci95_low=("delta_top20_precision", lambda x: float(np.nanquantile(x, 0.025))),
            delta_top20_precision_ci95_high=("delta_top20_precision", lambda x: float(np.nanquantile(x, 0.975))),
        )
        .reset_index(drop=True)
    )
    return boot, summary


def permutation_null(
    df: pd.DataFrame,
    labels: pd.Series,
    train_mask: pd.Series,
    observed_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    compare_specs = [
        ("M1", "M0", "undirected_vs_baseline", "undirected_composite_h3_stable"),
        ("M2", "M0", "directional_vs_baseline", "directional_composite_h3_stable"),
        ("M3", "M1", "directional_increment_over_undirected", "directional_composite_h3_stable"),
    ]
    observed = observed_summary.set_index("compare_id")
    rng = np.random.default_rng(20260410)
    rows = []
    base_train = train_mask.astype(bool)
    base_test = ~base_train
    for rep in range(1, PERM_REPS + 1):
        for alt, ref, compare_id, shift_col in compare_specs:
            df_null = df.copy()
            df_null.loc[base_train, shift_col] = circular_shift(df.loc[base_train, shift_col], rng).values
            df_null.loc[base_test, shift_col] = circular_shift(df.loc[base_test, shift_col], rng).values
            alt_spec = next(spec for spec in model_specs() if spec["model_id"] == alt)
            fit = fit_ridge_logit(df_null, alt_spec["features"], labels=labels, train_mask=train_mask)
            scores = predict_proba(df_null, fit)
            test_labels = labels[base_test]
            alt_scores = scores[base_test]
            ref_scores = df.loc[base_test, f"score_{ref}"]
            alt_auc = auroc(test_labels, alt_scores)
            ref_auc = auroc(test_labels, ref_scores)
            alt_p, _, _ = topk_precision(test_labels, alt_scores, frac=0.2)
            ref_p, _, _ = topk_precision(test_labels, ref_scores, frac=0.2)
            rows.append(
                {
                    "perm_rep": rep,
                    "compare_id": compare_id,
                    "alt_model": alt,
                    "ref_model": ref,
                    "delta_auroc_null": float(alt_auc - ref_auc),
                    "delta_top20_precision_null": float(alt_p - ref_p),
                }
            )
    perm = pd.DataFrame(rows)
    summary_rows = []
    for compare_id, sub in perm.groupby("compare_id"):
        obs = observed.loc[compare_id]
        p_auc = float((1.0 + (sub["delta_auroc_null"] >= obs["delta_auroc_obs"]).sum()) / (1.0 + len(sub)))
        p_prec = float(
            (1.0 + (sub["delta_top20_precision_null"] >= obs["delta_top20_precision_obs"]).sum()) / (1.0 + len(sub))
        )
        summary_rows.append(
            {
                "compare_id": compare_id,
                "perm_p_delta_auroc": p_auc,
                "perm_p_delta_top20_precision": p_prec,
                "n_permutations": int(len(sub)),
                "permutation_scheme": "circular_shift_within_train_and_test_blocks",
            }
        )
    return perm, pd.DataFrame(summary_rows)


def summarize_deltas(summary_df: pd.DataFrame, boot_summary: pd.DataFrame, perm_summary: pd.DataFrame) -> pd.DataFrame:
    metrics = summary_df.set_index("model_id")
    compare_specs = [
        ("M1", "M0", "undirected_vs_baseline"),
        ("M2", "M0", "directional_vs_baseline"),
        ("M3", "M1", "directional_increment_over_undirected"),
    ]
    rows = []
    for alt, ref, compare_id in compare_specs:
        alt_row = metrics.loc[alt]
        ref_row = metrics.loc[ref]
        rows.append(
            {
                "compare_id": compare_id,
                "alt_model": alt,
                "ref_model": ref,
                "delta_auroc_obs": float(alt_row["test_auroc"] - ref_row["test_auroc"]),
                "delta_top20_precision_obs": float(alt_row["test_top20_precision"] - ref_row["test_top20_precision"]),
                "delta_top20_hits_obs": int(alt_row["test_top20_hits"] - ref_row["test_top20_hits"]),
            }
        )
    out = pd.DataFrame(rows)
    out = out.merge(boot_summary, on=["compare_id", "alt_model", "ref_model"], how="left")
    out = out.merge(perm_summary, on="compare_id", how="left")
    return out


def make_figure(summary_df: pd.DataFrame, delta_df: pd.DataFrame, perm_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

    s = summary_df.set_index("model_id").loc[["M0", "M1", "M2", "M3"]].reset_index()
    axes[0].bar(s["model_id"], s["test_auroc"], color=["#6c757d", "#2ca02c", "#1f77b4", "#d62728"])
    axes[0].set_ylim(0.0, 0.9)
    axes[0].set_title("Test AUROC")

    axes[1].bar(s["model_id"], s["test_top20_precision"], color=["#6c757d", "#2ca02c", "#1f77b4", "#d62728"])
    axes[1].axhline(float(s["test_event_rate"].iloc[0]), color="black", linestyle="--", lw=1)
    axes[1].set_ylim(0.0, max(0.25, float(s["test_top20_precision"].max()) + 0.05))
    axes[1].set_title("Test Top20 Precision")

    null_sub = perm_df[perm_df["compare_id"] == "directional_increment_over_undirected"]
    axes[2].hist(null_sub["delta_auroc_null"], bins=30, color="#c7c7c7", edgecolor="white")
    obs = float(delta_df.set_index("compare_id").loc["directional_increment_over_undirected", "delta_auroc_obs"])
    axes[2].axvline(obs, color="#d62728", lw=2)
    axes[2].set_title("Null: M3 - M1 AUROC")
    axes[2].set_xlabel("Delta AUROC")

    plt.savefig(out_path, dpi=220)
    plt.close()


def build_markdown(
    model_summary: pd.DataFrame,
    delta_df: pd.DataFrame,
    component_df: pd.DataFrame,
    threshold: float,
) -> str:
    lines = [
        "# H3 Shock Incremental Inference",
        "",
        "Target fixed to `shock_lagged_z12`, horizon fixed to `h=3`.",
        "Models are blocked OOS (`train <= 2019-12`, `test = 2020-01..2024-12`).",
        f"Training event threshold (q={GAIN_QUANTILE:.1f}): {threshold:.6f}",
        "",
        "## Locked Composite Construction",
        "",
    ]
    for family in ["directional", "undirected"]:
        sub = component_df[component_df["family"] == family].sort_values("segment")
        lines.append(f"### {family}")
        for row in sub.itertuples(index=False):
            lines.append(
                f"- `{row.segment}` | `{row.predictor_locked}` | orientation={row.orientation} | best_test_auroc={row.best_test_auroc:.3f}"
            )
        lines.append("")

    lines.extend(["## Model Performance", ""])
    for row in model_summary.sort_values("model_id").itertuples(index=False):
        lines.append(
            f"- `{row.model_id}` `{row.model_label}` | AUROC={row.test_auroc:.3f} | "
            f"Top20 precision={row.test_top20_precision:.3f} ({row.test_top20_hits}/{row.test_topk}) | "
            f"event_rate={row.test_event_rate:.3f}"
        )

    lines.extend(["", "## Incremental Contrasts", ""])
    for row in delta_df.itertuples(index=False):
        lines.append(
            f"- `{row.compare_id}` | dAUROC={row.delta_auroc_obs:.3f} "
            f"[{row.delta_auroc_ci95_low:.3f}, {row.delta_auroc_ci95_high:.3f}] | "
            f"dTop20={row.delta_top20_precision_obs:.3f} "
            f"[{row.delta_top20_precision_ci95_low:.3f}, {row.delta_top20_precision_ci95_high:.3f}] | "
            f"perm p(AUROC)={row.perm_p_delta_auroc:.3f} | perm p(Top20)={row.perm_p_delta_top20_precision:.3f}"
        )

    lines.extend(
        [
            "",
            "## Current Read",
            "",
            "- main inferential contrast is `M3 - M1`: whether directional information adds beyond baseline + undirected concentration",
            "- `M2 - M0` is the auxiliary contrast for directional signal over baseline only",
            "- `M1 - M0` benchmarks how much undirected concentration alone contributes",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    stable = get_h3_stable_segments()
    pred_map = extract_shock_h3_map(stable)
    df, train_mask = prepare_dataset()
    df, component_meta = add_locked_predictors(df, train_mask, pred_map)
    df, component_df = add_composites(df, train_mask, component_meta)
    labels, threshold = build_target_labels(df, train_mask)

    model_summary, coef_df, score_df = fit_all_models(df, labels, train_mask)
    for model_id in model_summary["model_id"]:
        model_scores = score_df[score_df["model_id"] == model_id].set_index("date")["score"]
        df[f"score_{model_id}"] = df["date"].map(model_scores)

    boot_df, boot_summary = bootstrap_deltas(score_df)
    observed_delta = summarize_deltas(
        summary_df=model_summary,
        boot_summary=boot_summary,
        perm_summary=pd.DataFrame(columns=["compare_id", "perm_p_delta_auroc", "perm_p_delta_top20_precision"]),
    )
    perm_df, perm_summary = permutation_null(df=df, labels=labels, train_mask=train_mask, observed_summary=observed_delta)
    delta_df = summarize_deltas(model_summary, boot_summary, perm_summary)

    main_table = model_summary[
        [
            "model_id",
            "model_label",
            "features_spec",
            "test_event_rate",
            "test_positive_count",
            "test_n",
            "test_auroc",
            "test_top20_precision",
            "test_top20_hits",
            "test_topk",
        ]
    ].copy()

    score_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_scores.csv"
    model_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_main_table.csv"
    delta_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_delta_table.csv"
    coef_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_coefficients.csv"
    comp_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_components.csv"
    boot_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_bootstrap.csv"
    perm_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference_permutation.csv"
    md_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference.md"
    fig_out = OUTPUT_ROOT / "ev_h3_shock_incremental_inference.png"

    score_df.to_csv(score_out, index=False)
    main_table.to_csv(model_out, index=False)
    delta_df.to_csv(delta_out, index=False)
    coef_df.to_csv(coef_out, index=False)
    component_df.to_csv(comp_out, index=False)
    boot_df.to_csv(boot_out, index=False)
    perm_df.to_csv(perm_out, index=False)
    md_out.write_text(build_markdown(model_summary, delta_df, component_df, threshold), encoding="utf-8")
    make_figure(model_summary, delta_df, perm_df, fig_out)

    print(f"Wrote score table: {score_out}")
    print(f"Wrote main table: {model_out}")
    print(f"Wrote delta table: {delta_out}")
    print(f"Wrote coefficients: {coef_out}")
    print(f"Wrote components: {comp_out}")
    print(f"Wrote bootstrap: {boot_out}")
    print(f"Wrote permutation null: {perm_out}")
    print(f"Wrote summary: {md_out}")
    print(f"Wrote figure: {fig_out}")


if __name__ == "__main__":
    main()

