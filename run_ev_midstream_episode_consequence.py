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
from run_ev_stage_propagation import (
    BOOT_BLOCK_LEN,
    BOOT_REPS,
    PERM_REPS,
    PEAK_MIN_GAP,
    PEAK_QUANTILE,
    block_bootstrap_indices,
    build_stage_dataset,
    circular_shift,
    score_from_orientation,
)
from run_ev_incremental_inference import auroc, topk_precision
from analysis.hardened_benchmark import choose_orientation


TRAIN_END = "2019-12-01"
ELEVATED_QUANTILE = 0.9
EPISODE_HORIZON = 12
MIN_CONSECUTIVE_MONTHS = 3
QUIET_COOLDOWN_MONTHS = 1


@dataclass(frozen=True)
class PredictorSpec:
    predictor_col: str
    predictor_label: str


@dataclass(frozen=True)
class ContrastSpec:
    contrast_id: str
    label: str
    alt_predictor: str
    ref_predictor: str


PREDICTOR_SPECS = [
    PredictorSpec("upstream_directional_stage", "Upstream directional"),
    PredictorSpec("upstream_undirected_stage", "Upstream undirected"),
    PredictorSpec("shock_lagged_z12", "Current shock"),
    PredictorSpec("midstream_abs_dev", "Current midstream state"),
]


CONTRAST_SPECS = [
    ContrastSpec(
        contrast_id="episode_upstream_dir_vs_undir",
        label="sustained midstream episode: upstream directional vs undirected",
        alt_predictor="upstream_directional_stage",
        ref_predictor="upstream_undirected_stage",
    ),
    ContrastSpec(
        contrast_id="episode_upstream_dir_vs_shock",
        label="sustained midstream episode: upstream directional vs current shock",
        alt_predictor="upstream_directional_stage",
        ref_predictor="shock_lagged_z12",
    ),
    ContrastSpec(
        contrast_id="episode_upstream_dir_vs_current_midstate",
        label="sustained midstream episode: upstream directional vs current midstream state",
        alt_predictor="upstream_directional_stage",
        ref_predictor="midstream_abs_dev",
    ),
]


def future_best_run(values: pd.Series, threshold: float, horizon: int) -> pd.Series:
    vals = values.astype(float).to_numpy()
    out = np.full(len(vals), np.nan)
    n = len(vals)
    for i in range(n):
        end = min(n, i + horizon + 1)
        window = vals[i + 1 : end]
        if len(window) < MIN_CONSECUTIVE_MONTHS:
            continue
        run = 0
        best = 0
        for value in window:
            if np.isnan(value):
                run = 0
            elif value >= threshold:
                run += 1
                best = max(best, run)
            else:
                run = 0
        out[i] = float(best)
    return pd.Series(out, index=values.index, dtype=float)


def quiet_mask(values: pd.Series, threshold: float, cooldown: int) -> pd.Series:
    vals = values.astype(float).to_numpy()
    keep = np.ones(len(vals), dtype=bool)
    for i in range(len(vals)):
        start = max(0, i - cooldown + 1)
        recent = vals[start : i + 1]
        keep[i] = not np.any(recent >= threshold)
    return pd.Series(keep, index=values.index, dtype=bool)


def build_episode_labels(df: pd.DataFrame, train_mask: pd.Series) -> tuple[pd.Series, pd.Series, float, pd.Series]:
    threshold = float(df.loc[train_mask.astype(bool), "midstream_abs_dev"].quantile(ELEVATED_QUANTILE))
    best_run = future_best_run(df["midstream_abs_dev"].astype(float), threshold=threshold, horizon=EPISODE_HORIZON)
    quiet = quiet_mask(df["midstream_abs_dev"].astype(float), threshold=threshold, cooldown=QUIET_COOLDOWN_MONTHS)
    labels = (best_run >= MIN_CONSECUTIVE_MONTHS).astype(float)
    labels[best_run.isna()] = np.nan
    labels[~quiet] = np.nan
    return labels, best_run, threshold, quiet


def evaluate_predictor(df: pd.DataFrame, predictor_col: str, labels: pd.Series, train_mask: pd.Series) -> dict:
    orientation, train_auc, signed = score_from_orientation(df, predictor_col, labels, train_mask)
    test_mask = ~train_mask.astype(bool)
    test_labels = labels[test_mask]
    test_scores = signed[test_mask]
    precision, hits, topk = topk_precision(test_labels, test_scores, frac=0.2)
    return {
        "predictor_col": predictor_col,
        "orientation": orientation,
        "train_auroc": float(train_auc),
        "test_auroc": float(auroc(test_labels, test_scores)),
        "test_top20_precision": float(precision),
        "test_top20_hits": int(hits),
        "test_topk": int(topk),
        "test_positive_count": int(test_labels.fillna(0).sum()),
        "test_n": int(test_labels.notna().sum()),
        "test_event_rate": float(test_labels.mean()),
    }


def evaluate_predictors(df: pd.DataFrame, labels: pd.Series, best_run: pd.Series, train_mask: pd.Series) -> pd.DataFrame:
    rows = []
    train_rate = float(labels[train_mask.astype(bool)].mean())
    test_rate = float(labels[~train_mask.astype(bool)].mean())
    threshold = float(df.loc[train_mask.astype(bool), "midstream_abs_dev"].quantile(ELEVATED_QUANTILE))
    for spec in PREDICTOR_SPECS:
        row = evaluate_predictor(df, spec.predictor_col, labels, train_mask)
        row.update(
            {
                "predictor_label": spec.predictor_label,
                "outcome_label": "future sustained midstream reconfiguration episode",
                "episode_horizon_months": EPISODE_HORIZON,
                "min_consecutive_months": MIN_CONSECUTIVE_MONTHS,
                "quiet_cooldown_months": QUIET_COOLDOWN_MONTHS,
                "midstream_abs_dev_train_q": ELEVATED_QUANTILE,
                "midstream_abs_dev_train_threshold": threshold,
                "train_event_rate": train_rate,
                "test_event_rate": test_rate,
                "future_best_run_test_mean": float(best_run[~train_mask.astype(bool)].mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_contrast_scores(df: pd.DataFrame, labels: pd.Series, spec: ContrastSpec, train_mask: pd.Series) -> dict:
    alt_orientation, alt_train_auc, alt_signed = score_from_orientation(df, spec.alt_predictor, labels, train_mask)
    ref_orientation, ref_train_auc, ref_signed = score_from_orientation(df, spec.ref_predictor, labels, train_mask)
    test_mask = ~train_mask.astype(bool)
    test_labels = labels[test_mask].reset_index(drop=True)
    alt_test = alt_signed[test_mask].reset_index(drop=True)
    ref_test = ref_signed[test_mask].reset_index(drop=True)
    alt_precision, alt_hits, alt_topk = topk_precision(test_labels, alt_test, frac=0.2)
    ref_precision, ref_hits, ref_topk = topk_precision(test_labels, ref_test, frac=0.2)
    return {
        "labels_test": test_labels,
        "alt_scores_test": alt_test,
        "ref_scores_test": ref_test,
        "alt_orientation": alt_orientation,
        "ref_orientation": ref_orientation,
        "alt_train_auroc": float(alt_train_auc),
        "ref_train_auroc": float(ref_train_auc),
        "alt_test_auroc": float(auroc(test_labels, alt_test)),
        "ref_test_auroc": float(auroc(test_labels, ref_test)),
        "alt_test_top20_precision": float(alt_precision),
        "ref_test_top20_precision": float(ref_precision),
        "alt_test_top20_hits": int(alt_hits),
        "ref_test_top20_hits": int(ref_hits),
        "topk": int(alt_topk if alt_topk == ref_topk else min(alt_topk, ref_topk)),
    }


def bootstrap_contrast(labels: pd.Series, alt_scores: pd.Series, ref_scores: pd.Series, contrast_id: str) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(20260410)
    n = len(labels)
    rows = []
    for rep in range(1, BOOT_REPS + 1):
        idx = block_bootstrap_indices(n=n, block_len=BOOT_BLOCK_LEN, rng=rng)
        labels_b = labels.iloc[idx].reset_index(drop=True)
        alt_b = alt_scores.iloc[idx].reset_index(drop=True)
        ref_b = ref_scores.iloc[idx].reset_index(drop=True)
        alt_p, _, _ = topk_precision(labels_b, alt_b, frac=0.2)
        ref_p, _, _ = topk_precision(labels_b, ref_b, frac=0.2)
        rows.append(
            {
                "contrast_id": contrast_id,
                "bootstrap_rep": rep,
                "delta_auroc": float(auroc(labels_b, alt_b) - auroc(labels_b, ref_b)),
                "delta_top20_precision": float(alt_p - ref_p),
            }
        )
    boot = pd.DataFrame(rows)
    summary = {
        "delta_auroc_mean": float(boot["delta_auroc"].mean()),
        "delta_auroc_ci95_low": float(np.nanquantile(boot["delta_auroc"], 0.025)),
        "delta_auroc_ci95_high": float(np.nanquantile(boot["delta_auroc"], 0.975)),
        "delta_top20_precision_mean": float(boot["delta_top20_precision"].mean()),
        "delta_top20_precision_ci95_low": float(np.nanquantile(boot["delta_top20_precision"], 0.025)),
        "delta_top20_precision_ci95_high": float(np.nanquantile(boot["delta_top20_precision"], 0.975)),
    }
    return boot, summary


def permutation_contrast(df: pd.DataFrame, labels: pd.Series, spec: ContrastSpec, train_mask: pd.Series, observed: dict) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(20260411)
    base_train = train_mask.astype(bool)
    base_test = ~base_train
    ref_test = observed["ref_scores_test"]
    rows = []
    for rep in range(1, PERM_REPS + 1):
        shifted = df[spec.alt_predictor].astype(float).copy()
        shifted.loc[base_train] = circular_shift(shifted.loc[base_train], rng).values
        shifted.loc[base_test] = circular_shift(shifted.loc[base_test], rng).values
        orientation, train_auc = choose_orientation(labels[base_train], shifted[base_train])
        signed = -shifted if orientation == "negative" else shifted
        alt_test = signed[base_test].reset_index(drop=True)
        test_labels = labels[base_test].reset_index(drop=True)
        alt_precision, _, _ = topk_precision(test_labels, alt_test, frac=0.2)
        ref_precision, _, _ = topk_precision(test_labels, ref_test, frac=0.2)
        alt_auc = auroc(test_labels, alt_test)
        ref_auc = auroc(test_labels, ref_test)
        rows.append(
            {
                "contrast_id": spec.contrast_id,
                "perm_rep": rep,
                "alt_orientation_null": orientation,
                "alt_train_auroc_null": float(train_auc),
                "alt_test_auroc_null": float(alt_auc),
                "delta_auroc_null": float(alt_auc - ref_auc),
                "alt_test_top20_precision_null": float(alt_precision),
                "delta_top20_precision_null": float(alt_precision - ref_precision),
            }
        )
    perm = pd.DataFrame(rows)
    summary = {
        "perm_p_alt_test_auroc": float((1.0 + (perm["alt_test_auroc_null"] >= observed["alt_test_auroc"]).sum()) / (1.0 + len(perm))),
        "perm_p_delta_auroc": float((1.0 + (perm["delta_auroc_null"] >= (observed["alt_test_auroc"] - observed["ref_test_auroc"])).sum()) / (1.0 + len(perm))),
        "perm_p_alt_test_top20_precision": float((1.0 + (perm["alt_test_top20_precision_null"] >= observed["alt_test_top20_precision"]).sum()) / (1.0 + len(perm))),
        "perm_p_delta_top20_precision": float((1.0 + (perm["delta_top20_precision_null"] >= (observed["alt_test_top20_precision"] - observed["ref_test_top20_precision"])).sum()) / (1.0 + len(perm))),
        "n_permutations": int(len(perm)),
        "permutation_scheme": "circular_shift_within_train_and_test_blocks",
    }
    return perm, summary


def run_contrasts(df: pd.DataFrame, labels: pd.Series, train_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    boot_frames = []
    perm_frames = []
    for spec in CONTRAST_SPECS:
        observed = prepare_contrast_scores(df, labels, spec, train_mask)
        boot, boot_summary = bootstrap_contrast(observed["labels_test"], observed["alt_scores_test"], observed["ref_scores_test"], spec.contrast_id)
        perm, perm_summary = permutation_contrast(df, labels, spec, train_mask, observed)
        summary_rows.append(
            {
                "contrast_id": spec.contrast_id,
                "label": spec.label,
                "episode_horizon_months": EPISODE_HORIZON,
                "min_consecutive_months": MIN_CONSECUTIVE_MONTHS,
                "alt_predictor": spec.alt_predictor,
                "ref_predictor": spec.ref_predictor,
                "alt_orientation": observed["alt_orientation"],
                "ref_orientation": observed["ref_orientation"],
                "alt_train_auroc": observed["alt_train_auroc"],
                "ref_train_auroc": observed["ref_train_auroc"],
                "alt_test_auroc": observed["alt_test_auroc"],
                "ref_test_auroc": observed["ref_test_auroc"],
                "delta_auroc_obs": float(observed["alt_test_auroc"] - observed["ref_test_auroc"]),
                "alt_test_top20_precision": observed["alt_test_top20_precision"],
                "ref_test_top20_precision": observed["ref_test_top20_precision"],
                "delta_top20_precision_obs": float(observed["alt_test_top20_precision"] - observed["ref_test_top20_precision"]),
                "alt_test_top20_hits": observed["alt_test_top20_hits"],
                "ref_test_top20_hits": observed["ref_test_top20_hits"],
                "test_topk": observed["topk"],
                **boot_summary,
                **perm_summary,
            }
        )
        boot_frames.append(boot)
        perm_frames.append(perm)
    return pd.DataFrame(summary_rows), pd.concat(boot_frames, ignore_index=True), pd.concat(perm_frames, ignore_index=True)


def build_peak_episode_table(
    df: pd.DataFrame,
    train_mask: pd.Series,
    best_run: pd.Series,
    threshold: float,
    labels: pd.Series,
    quiet: pd.Series,
) -> pd.DataFrame:
    series = df["upstream_directional_stage"].astype(float)
    peak_threshold = float(series[train_mask.astype(bool)].quantile(PEAK_QUANTILE))
    rows = []
    last_date = None
    for i in df.index[series >= peak_threshold]:
        pos = df.index.get_loc(i)
        left = max(0, pos - 1)
        right = min(len(df) - 1, pos + 1)
        if float(series.loc[i]) < float(series.iloc[left:right + 1].max()):
            continue
        date = pd.Timestamp(df.loc[i, "date"])
        if last_date is not None and (date.to_period("M") - last_date.to_period("M")).n < PEAK_MIN_GAP:
            continue
        best_run_value = float(best_run.loc[i]) if pd.notna(best_run.loc[i]) else np.nan
        rows.append(
            {
                "date": date,
                "split": "train" if bool(train_mask.loc[i]) else "test",
                "upstream_directional_stage": float(series.loc[i]),
                "peak_threshold_train_q90": peak_threshold,
                "future_midstream_episode_best_run": best_run_value,
                "future_midstream_episode_ge3_h12_onset": int(labels.loc[i]) if pd.notna(labels.loc[i]) else np.nan,
                "midstream_abs_dev_current": float(df.loc[i, "midstream_abs_dev"]),
                "midstream_abs_dev_elevated_train_q90_threshold": float(threshold),
                "current_quiet_state_eligible": int(bool(quiet.loc[i])),
            }
        )
        last_date = date
    return pd.DataFrame(rows)


def make_figure(metric_df: pd.DataFrame, contrast_df: pd.DataFrame, peak_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)

    order = ["Upstream directional", "Upstream undirected", "Current shock", "Current midstream state"]
    m = metric_df.set_index("predictor_label").loc[order].reset_index()
    colors = ["#2b5ea4", "#6c757d", "#b0b6be", "#d08732"]
    axes[0].bar(order, m["test_auroc"], color=colors)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Test AUROC")
    axes[0].set_title("Sustained midstream episode")
    axes[0].tick_params(axis="x", rotation=20)
    for idx, row in m.iterrows():
        axes[0].text(idx, row["test_auroc"] + 0.02, f"{row['test_auroc']:.3f}", ha="center", va="bottom", fontsize=9)

    peak_test = peak_df[peak_df["split"] == "test"].copy()
    axes[1].stem(
        np.arange(len(peak_test)),
        peak_test["future_midstream_episode_best_run"],
        linefmt="#2b5ea4",
        markerfmt="o",
        basefmt=" ",
    )
    axes[1].axhline(MIN_CONSECUTIVE_MONTHS, color="#d08732", linestyle="--", linewidth=1.5)
    axes[1].set_xticks(np.arange(len(peak_test)))
    axes[1].set_xticklabels(pd.to_datetime(peak_test["date"]).dt.strftime("%Y-%m"), rotation=35, ha="right")
    axes[1].set_ylabel("Best future consecutive run")
    axes[1].set_title("Test upstream peaks -> future episode run length")

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_md(metric_df: pd.DataFrame, contrast_df: pd.DataFrame, peak_df: pd.DataFrame, threshold: float, out_path: Path) -> None:
    lines = [
        "# Midstream Episode Consequence Bridge",
        "",
        "This layer extends the locked stage-level mechanism from pulse amplitude to sustained consequence.",
        "",
        "## Outcome Definition",
        "",
        f"- Elevated midstream reconfiguration month: `midstream_abs_dev >= train q{ELEVATED_QUANTILE:.1f}` threshold `{threshold:.3f}`.",
        f"- Consequence outcome: future onset of a sustained elevated episode within the next `{EPISODE_HORIZON}` months.",
        f"- Eligibility restriction: current month must be below the elevated threshold for `{QUIET_COOLDOWN_MONTHS}` consecutive month(s), so the task is onset prediction rather than persistence scoring.",
        f"- Binary publication target: onset of a sustained episode if future best run `>= {MIN_CONSECUTIVE_MONTHS}` months.",
        f"- Split remains blocked OOS (`train <= {TRAIN_END[:7]}`, `test = 2020-01..2024-12`).",
        "",
        "## OOS Predictor Comparison",
        "",
    ]
    for row in metric_df.itertuples(index=False):
        lines.append(
            f"- `{row.predictor_label}` | test AUROC={row.test_auroc:.3f} | Top20={row.test_top20_precision:.3f} "
            f"({row.test_top20_hits}/{row.test_topk}) | orientation={row.orientation}"
        )
    lines.extend(["", "## Contrast Inference", ""])
    for row in contrast_df.itertuples(index=False):
        lines.append(
            f"- `{row.label}` | dAUROC={row.delta_auroc_obs:.3f} "
            f"(95% CI [{row.delta_auroc_ci95_low:.3f}, {row.delta_auroc_ci95_high:.3f}], perm p={row.perm_p_delta_auroc:.3f}) | "
            f"dTop20={row.delta_top20_precision_obs:.3f} "
            f"(95% CI [{row.delta_top20_precision_ci95_low:.3f}, {row.delta_top20_precision_ci95_high:.3f}], perm p={row.perm_p_delta_top20_precision:.3f})"
        )
    test_peaks = peak_df[peak_df["split"] == "test"].copy()
    lines.extend(["", "## Test Upstream Peak Months", ""])
    for row in test_peaks.itertuples(index=False):
        best_run_text = "NA" if pd.isna(row.future_midstream_episode_best_run) else str(int(row.future_midstream_episode_best_run))
        lines.append(
            f"- `{pd.Timestamp(row.date).strftime('%Y-%m')}` | upstream={row.upstream_directional_stage:.3f} | "
            f"future best run h{EPISODE_HORIZON}={best_run_text} | sustained onset={row.future_midstream_episode_ge3_h12_onset}"
        )
    eligible = test_peaks["current_quiet_state_eligible"] == 1 if len(test_peaks) else pd.Series(dtype=bool)
    share = float(test_peaks.loc[eligible, "future_midstream_episode_ge3_h12_onset"].mean()) if len(test_peaks) and eligible.any() else np.nan
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- This result does not replace the main stage-level h=3 branch; it extends it from short-run amplitude to later sustained-onset consequence.",
            "- The strongest claim is that upstream directional stress predicts whether later midstream reconfiguration enters a sustained episode, not merely whether the current state persists.",
            "- This consequence layer remains stage-level and does not justify corridor-level causal escalation.",
            f"- Among test upstream peak months that are onset-eligible, the sustained-onset share is `{share:.3f}`.",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df, train_mask, _ = build_stage_dataset()
    train_mask = pd.Series(train_mask, index=df.index)
    labels, best_run, threshold, quiet = build_episode_labels(df, train_mask)

    metric_df = evaluate_predictors(df, labels, best_run, train_mask)
    contrast_df, boot_df, perm_df = run_contrasts(df, labels, train_mask)
    peak_df = build_peak_episode_table(df, train_mask, best_run, threshold, labels, quiet)

    metrics_out = OUTPUT_ROOT / "ev_midstream_episode_consequence_metrics.csv"
    contrast_out = OUTPUT_ROOT / "ev_midstream_episode_consequence_contrasts.csv"
    boot_out = OUTPUT_ROOT / "ev_midstream_episode_consequence_bootstrap.csv"
    perm_out = OUTPUT_ROOT / "ev_midstream_episode_consequence_permutation.csv"
    peaks_out = OUTPUT_ROOT / "ev_midstream_episode_consequence_peaks.csv"
    md_out = OUTPUT_ROOT / "ev_midstream_episode_consequence.md"
    fig_out = OUTPUT_ROOT / "ev_midstream_episode_consequence.png"

    metric_df.to_csv(metrics_out, index=False)
    contrast_df.to_csv(contrast_out, index=False)
    boot_df.to_csv(boot_out, index=False)
    perm_df.to_csv(perm_out, index=False)
    peak_df.to_csv(peaks_out, index=False)
    write_md(metric_df, contrast_df, peak_df, threshold, md_out)
    make_figure(metric_df, contrast_df, peak_df, fig_out)

    print(metrics_out)
    print(contrast_out)
    print(boot_out)
    print(perm_out)
    print(peaks_out)
    print(md_out)
    print(fig_out)


if __name__ == "__main__":
    main()
