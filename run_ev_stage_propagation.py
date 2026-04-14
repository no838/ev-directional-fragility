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
from analysis.hardened_benchmark import choose_orientation, future_max_gain
from run_ev_mechanism_lock import GAIN_QUANTILE, HORIZON, TRAIN_END, get_h3_stable_segments
from run_ev_incremental_inference import (
    auroc,
    add_composites,
    add_locked_predictors,
    block_bootstrap_indices,
    extract_shock_h3_map,
    prepare_dataset,
    topk_precision,
    train_standardize,
)


BOOT_REPS = 800
PERM_REPS = 800
BOOT_BLOCK_LEN = 6
PEAK_QUANTILE = 0.9
PEAK_MIN_GAP = 6
UPSTREAM_SEGMENTS = ["Raw_Ore", "Rare_Earth", "Li_Material"]
MIDSTREAM_SEGMENTS = ["Adv_Material", "Power_Electronics", "Electric_Motor", "Battery_Module", "Machinery"]


@dataclass(frozen=True)
class LinkSpec:
    link_id: str
    label: str
    target_col: str
    predictor_col: str
    target_label: str
    predictor_label: str


@dataclass(frozen=True)
class ContrastSpec:
    contrast_id: str
    label: str
    target_col: str
    horizon: int
    alt_predictor: str
    ref_predictor: str


LINK_SPECS = [
    LinkSpec(
        link_id="upstream_dir_to_shock",
        label="upstream directional -> system shock",
        target_col="shock_lagged_z12",
        predictor_col="upstream_directional_stage",
        target_label="System shock",
        predictor_label="Upstream directional",
    ),
    LinkSpec(
        link_id="upstream_undir_to_shock",
        label="upstream undirected -> system shock",
        target_col="shock_lagged_z12",
        predictor_col="upstream_undirected_stage",
        target_label="System shock",
        predictor_label="Upstream undirected",
    ),
    LinkSpec(
        link_id="upstream_dir_to_mid_absdev",
        label="upstream directional -> midstream reconfiguration",
        target_col="midstream_abs_dev",
        predictor_col="upstream_directional_stage",
        target_label="Midstream reconfiguration",
        predictor_label="Upstream directional",
    ),
    LinkSpec(
        link_id="upstream_undir_to_mid_absdev",
        label="upstream undirected -> midstream reconfiguration",
        target_col="midstream_abs_dev",
        predictor_col="upstream_undirected_stage",
        target_label="Midstream reconfiguration",
        predictor_label="Upstream undirected",
    ),
    LinkSpec(
        link_id="shock_to_mid_absdev",
        label="current shock -> midstream reconfiguration",
        target_col="midstream_abs_dev",
        predictor_col="shock_lagged_z12",
        target_label="Midstream reconfiguration",
        predictor_label="Current shock",
    ),
    LinkSpec(
        link_id="mid_absdev_to_upstream_dir",
        label="current midstream reconfiguration -> upstream directional",
        target_col="upstream_directional_stage",
        predictor_col="midstream_abs_dev",
        target_label="Upstream directional",
        predictor_label="Current midstream reconfiguration",
    ),
]


CONTRAST_SPECS = [
    ContrastSpec(
        contrast_id="shock_h3_upstream_dir_vs_undir",
        label="system shock h=3: upstream directional vs undirected",
        target_col="shock_lagged_z12",
        horizon=3,
        alt_predictor="upstream_directional_stage",
        ref_predictor="upstream_undirected_stage",
    ),
    ContrastSpec(
        contrast_id="mid_absdev_h3_upstream_dir_vs_undir",
        label="midstream reconfiguration h=3: upstream directional vs undirected",
        target_col="midstream_abs_dev",
        horizon=3,
        alt_predictor="upstream_directional_stage",
        ref_predictor="upstream_undirected_stage",
    ),
    ContrastSpec(
        contrast_id="mid_absdev_h3_upstream_dir_vs_shock",
        label="midstream reconfiguration h=3: upstream directional vs current shock",
        target_col="midstream_abs_dev",
        horizon=3,
        alt_predictor="upstream_directional_stage",
        ref_predictor="shock_lagged_z12",
    ),
]


def circular_shift(values: pd.Series, rng: np.random.Generator) -> pd.Series:
    x = values.astype(float).to_numpy()
    n = len(x)
    if n <= 1:
        return values.copy()
    shift = int(rng.integers(1, n))
    return pd.Series(np.roll(x, shift), index=values.index, dtype=float)


def build_stage_dataset() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    stable = get_h3_stable_segments()
    pred_map = extract_shock_h3_map(stable)
    df, train_mask = prepare_dataset()
    df, components = add_locked_predictors(df, train_mask, pred_map)
    df, component_detail = add_composites(df, train_mask, components)

    for stage, segments in {
        "upstream": UPSTREAM_SEGMENTS,
        "midstream": MIDSTREAM_SEGMENTS,
    }.items():
        for family in ["directional", "undirected"]:
            cols = component_detail.loc[
                (component_detail["segment"].isin(segments))
                & (component_detail["family"] == family),
                "signed_component_col",
            ].tolist()
            if cols:
                df[f"{stage}_{family}_stage"] = train_standardize(df[cols].mean(axis=1), train_mask)

        dom_cols = component_detail.loc[
            (component_detail["segment"].isin(segments))
            & (component_detail["family"] == component_detail["dominant_class"]),
            "signed_component_col",
        ].tolist()
        if dom_cols:
            df[f"{stage}_dominant_stage"] = train_standardize(df[dom_cols].mean(axis=1), train_mask)

    # Midstream responses are sign-reversing in the prototype scans. Use magnitude to track reconfiguration.
    df["midstream_abs_dev"] = df["midstream_dominant_stage"].abs()
    return df, train_mask, component_detail


def build_labels(df: pd.DataFrame, target_col: str, horizon: int, train_mask: pd.Series) -> tuple[pd.Series, float, pd.Series]:
    gain = future_max_gain(df[target_col].astype(float), horizon=horizon)
    threshold = float(gain[train_mask.astype(bool)].quantile(GAIN_QUANTILE))
    labels = (gain >= threshold).astype(float)
    labels[gain.isna()] = np.nan
    return labels, threshold, gain


def score_from_orientation(
    df: pd.DataFrame,
    predictor_col: str,
    labels: pd.Series,
    train_mask: pd.Series,
) -> tuple[str, float, pd.Series]:
    scores = df[predictor_col].astype(float)
    train_scores = scores[train_mask.astype(bool)]
    train_labels = labels[train_mask.astype(bool)]
    orientation, train_auc = choose_orientation(train_labels, train_scores)
    if orientation == "negative":
        signed = -scores
    else:
        signed = scores.copy()
    return orientation, float(train_auc), signed


def evaluate_link(
    df: pd.DataFrame,
    spec: LinkSpec,
    horizon: int,
    train_mask: pd.Series,
) -> dict:
    labels, threshold, gain = build_labels(df, spec.target_col, horizon=horizon, train_mask=train_mask)
    orientation, train_auc, signed = score_from_orientation(df, spec.predictor_col, labels, train_mask)
    test_mask = ~train_mask.astype(bool)
    test_labels = labels[test_mask]
    test_scores = signed[test_mask]
    precision, hits, topk = topk_precision(test_labels, test_scores, frac=0.2)
    return {
        "link_id": spec.link_id,
        "label": spec.label,
        "target_col": spec.target_col,
        "predictor_col": spec.predictor_col,
        "target_label": spec.target_label,
        "predictor_label": spec.predictor_label,
        "horizon_months": horizon,
        "orientation": orientation,
        "threshold_train": threshold,
        "train_auroc": train_auc,
        "test_auroc": float(auroc(test_labels, test_scores)),
        "test_top20_precision": float(precision),
        "test_top20_hits": int(hits),
        "test_topk": int(topk),
        "train_event_rate": float(labels[train_mask.astype(bool)].mean()),
        "test_event_rate": float(test_labels.mean()),
        "test_positive_count": int(test_labels.fillna(0).sum()),
        "test_n": int(test_labels.notna().sum()),
        "mean_gain_test": float(gain[test_mask].mean()),
    }


def evaluate_all_links(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    rows = []
    for spec in LINK_SPECS:
        for horizon in [1, 3, 6]:
            rows.append(evaluate_link(df, spec, horizon=horizon, train_mask=train_mask))
    return pd.DataFrame(rows)


def prepare_contrast_scores(
    df: pd.DataFrame,
    spec: ContrastSpec,
    train_mask: pd.Series,
) -> dict:
    labels, threshold, _ = build_labels(df, spec.target_col, horizon=spec.horizon, train_mask=train_mask)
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
        "threshold_train": threshold,
        "alt_orientation": alt_orientation,
        "ref_orientation": ref_orientation,
        "alt_train_auroc": alt_train_auc,
        "ref_train_auroc": ref_train_auc,
        "alt_test_auroc": float(auroc(test_labels, alt_test)),
        "ref_test_auroc": float(auroc(test_labels, ref_test)),
        "alt_test_top20_precision": float(alt_precision),
        "ref_test_top20_precision": float(ref_precision),
        "alt_test_top20_hits": int(alt_hits),
        "ref_test_top20_hits": int(ref_hits),
        "topk": int(alt_topk),
    }


def bootstrap_contrast(
    labels: pd.Series,
    alt_scores: pd.Series,
    ref_scores: pd.Series,
    contrast_id: str,
) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(20260409)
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


def permutation_contrast(
    df: pd.DataFrame,
    spec: ContrastSpec,
    train_mask: pd.Series,
    observed: dict,
) -> tuple[pd.DataFrame, dict]:
    labels, _, _ = build_labels(df, spec.target_col, horizon=spec.horizon, train_mask=train_mask)
    rng = np.random.default_rng(20260410)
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
        "perm_p_alt_test_auroc": float(
            (1.0 + (perm["alt_test_auroc_null"] >= observed["alt_test_auroc"]).sum()) / (1.0 + len(perm))
        ),
        "perm_p_delta_auroc": float(
            (
                1.0
                + (perm["delta_auroc_null"] >= (observed["alt_test_auroc"] - observed["ref_test_auroc"])).sum()
            )
            / (1.0 + len(perm))
        ),
        "perm_p_alt_test_top20_precision": float(
            (
                1.0
                + (perm["alt_test_top20_precision_null"] >= observed["alt_test_top20_precision"]).sum()
            )
            / (1.0 + len(perm))
        ),
        "perm_p_delta_top20_precision": float(
            (
                1.0
                + (
                    perm["delta_top20_precision_null"]
                    >= (observed["alt_test_top20_precision"] - observed["ref_test_top20_precision"])
                ).sum()
            )
            / (1.0 + len(perm))
        ),
        "n_permutations": int(len(perm)),
        "permutation_scheme": "circular_shift_within_train_and_test_blocks",
    }
    return perm, summary


def run_contrasts(df: pd.DataFrame, train_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    boot_frames = []
    perm_frames = []
    for spec in CONTRAST_SPECS:
        observed = prepare_contrast_scores(df, spec, train_mask)
        boot, boot_summary = bootstrap_contrast(
            observed["labels_test"], observed["alt_scores_test"], observed["ref_scores_test"], contrast_id=spec.contrast_id
        )
        perm, perm_summary = permutation_contrast(df, spec, train_mask, observed=observed)
        summary_rows.append(
            {
                "contrast_id": spec.contrast_id,
                "label": spec.label,
                "target_col": spec.target_col,
                "horizon_months": spec.horizon,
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
                "delta_top20_precision_obs": float(
                    observed["alt_test_top20_precision"] - observed["ref_test_top20_precision"]
                ),
                "alt_test_top20_hits": observed["alt_test_top20_hits"],
                "ref_test_top20_hits": observed["ref_test_top20_hits"],
                "test_topk": observed["topk"],
                **boot_summary,
                **perm_summary,
            }
        )
        boot_frames.append(boot)
        perm_frames.append(perm)

    return (
        pd.DataFrame(summary_rows),
        pd.concat(boot_frames, ignore_index=True),
        pd.concat(perm_frames, ignore_index=True),
        build_contrast_observed_table(pd.DataFrame(summary_rows)),
    )


def build_contrast_observed_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "contrast_id",
        "label",
        "alt_predictor",
        "ref_predictor",
        "alt_test_auroc",
        "ref_test_auroc",
        "delta_auroc_obs",
        "alt_test_top20_precision",
        "ref_test_top20_precision",
        "delta_top20_precision_obs",
        "delta_auroc_ci95_low",
        "delta_auroc_ci95_high",
        "delta_top20_precision_ci95_low",
        "delta_top20_precision_ci95_high",
        "perm_p_alt_test_auroc",
        "perm_p_delta_auroc",
        "perm_p_alt_test_top20_precision",
        "perm_p_delta_top20_precision",
    ]
    return summary_df[cols].copy()


def build_peak_table(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    series = df["upstream_directional_stage"].astype(float)
    threshold = float(series[train_mask.astype(bool)].quantile(PEAK_QUANTILE))
    shock_gain_h3 = future_max_gain(df["shock_lagged_z12"], horizon=HORIZON)
    mid_abs_gain_h3 = future_max_gain(df["midstream_abs_dev"], horizon=HORIZON)
    rows = []
    last_date = None
    for i in df.index[series >= threshold]:
        pos = df.index.get_loc(i)
        left = max(0, pos - 1)
        right = min(len(df) - 1, pos + 1)
        if float(series.loc[i]) < float(series.iloc[left : right + 1].max()):
            continue
        if pd.isna(shock_gain_h3.loc[i]) or pd.isna(mid_abs_gain_h3.loc[i]):
            continue
        date = df.loc[i, "date"]
        if last_date is not None and (date.to_period("M") - last_date.to_period("M")).n < PEAK_MIN_GAP:
            continue
        rows.append(
            {
                "date": date,
                "split": "train" if bool(train_mask.loc[i]) else "test",
                "upstream_directional_stage": float(series.loc[i]),
                "peak_threshold_train_q90": threshold,
                "future_shock_gain_h3": float(shock_gain_h3.loc[i]),
                "future_midstream_abs_dev_gain_h3": float(mid_abs_gain_h3.loc[i]),
            }
        )
        last_date = date
    return pd.DataFrame(rows)


def make_figure(link_df: pd.DataFrame, contrast_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)

    shock = link_df[(link_df["target_col"] == "shock_lagged_z12") & (link_df["horizon_months"] == 3)].copy()
    shock = shock.set_index("predictor_col").loc[
        ["upstream_directional_stage", "upstream_undirected_stage"]
    ].reset_index()
    axes[0].bar(
        ["Upstream directional", "Upstream undirected"],
        shock["test_auroc"],
        color=["#1f77b4", "#2ca02c"],
    )
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("H3 System Shock")
    axes[0].set_ylabel("Test AUROC")

    mid = link_df[(link_df["target_col"] == "midstream_abs_dev") & (link_df["horizon_months"] == 3)].copy()
    mid = mid.set_index("predictor_col").loc[
        ["upstream_directional_stage", "upstream_undirected_stage", "shock_lagged_z12"]
    ].reset_index()
    axes[1].bar(
        ["Upstream directional", "Upstream undirected", "Current shock"],
        mid["test_auroc"],
        color=["#1f77b4", "#2ca02c", "#6c757d"],
    )
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("H3 Midstream Reconfiguration")
    axes[1].set_ylabel("Test AUROC")

    text_rows = contrast_df.set_index("contrast_id")
    note = (
        f"Midstream delta AUROC (dir-undir): "
        f"{text_rows.loc['mid_absdev_h3_upstream_dir_vs_undir', 'delta_auroc_obs']:.3f}\n"
        f"Midstream delta AUROC (dir-shock): "
        f"{text_rows.loc['mid_absdev_h3_upstream_dir_vs_shock', 'delta_auroc_obs']:.3f}"
    )
    axes[1].text(0.98, 0.05, note, ha="right", va="bottom", transform=axes[1].transAxes, fontsize=9)

    plt.savefig(out_path, dpi=220)
    plt.close()


def build_markdown(
    link_df: pd.DataFrame,
    contrast_df: pd.DataFrame,
    peak_df: pd.DataFrame,
) -> str:
    h3 = link_df[link_df["horizon_months"] == 3].copy()
    h3 = h3.set_index("link_id")
    contrast = contrast_df.set_index("contrast_id")

    lines = [
        "# H3 Chain Propagation",
        "",
        "Primary specification uses the locked `shock@h=3` stable segment set and blocked OOS split (`train <= 2019-12`, `test = 2020-01..2024-12`).",
        "Stage construction:",
        f"- Upstream = {', '.join(UPSTREAM_SEGMENTS)}",
        f"- Midstream = {', '.join(MIDSTREAM_SEGMENTS)}",
        "- Midstream propagation outcome is `midstream_abs_dev = |midstream dominant-stage composite|` so sign-reversing adjustment is treated as reconfiguration magnitude rather than forced into a monotone direction.",
        "",
        "## H3 Observed Links",
        "",
        f"- System shock: upstream directional AUROC={h3.loc['upstream_dir_to_shock', 'test_auroc']:.3f}, Top20={h3.loc['upstream_dir_to_shock', 'test_top20_precision']:.3f} ({int(h3.loc['upstream_dir_to_shock', 'test_top20_hits'])}/{int(h3.loc['upstream_dir_to_shock', 'test_topk'])}); upstream undirected AUROC={h3.loc['upstream_undir_to_shock', 'test_auroc']:.3f}.",
        f"- Midstream reconfiguration: upstream directional AUROC={h3.loc['upstream_dir_to_mid_absdev', 'test_auroc']:.3f}, Top20={h3.loc['upstream_dir_to_mid_absdev', 'test_top20_precision']:.3f} ({int(h3.loc['upstream_dir_to_mid_absdev', 'test_top20_hits'])}/{int(h3.loc['upstream_dir_to_mid_absdev', 'test_topk'])}); upstream undirected AUROC={h3.loc['upstream_undir_to_mid_absdev', 'test_auroc']:.3f}; current shock AUROC={h3.loc['shock_to_mid_absdev', 'test_auroc']:.3f}.",
        f"- Reverse control: current midstream reconfiguration -> future upstream directional AUROC={h3.loc['mid_absdev_to_upstream_dir', 'test_auroc']:.3f}.",
        "",
        "## H3 Contrast Inference",
        "",
    ]

    for contrast_id in [
        "shock_h3_upstream_dir_vs_undir",
        "mid_absdev_h3_upstream_dir_vs_undir",
        "mid_absdev_h3_upstream_dir_vs_shock",
    ]:
        row = contrast.loc[contrast_id]
        lines.append(
            f"- `{row.name}` | dAUROC={row.delta_auroc_obs:.3f} "
            f"(95% CI [{row.delta_auroc_ci95_low:.3f}, {row.delta_auroc_ci95_high:.3f}], perm p={row.perm_p_delta_auroc:.3f}) | "
            f"dTop20={row.delta_top20_precision_obs:.3f} "
            f"(95% CI [{row.delta_top20_precision_ci95_low:.3f}, {row.delta_top20_precision_ci95_high:.3f}], perm p={row.perm_p_delta_top20_precision:.3f})"
        )

    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- The strongest propagation evidence is not a monotone upstream-to-midstream level increase. It is an upstream directional-stress signal that precedes larger midstream reconfiguration amplitude.",
            "- The system-shock lead remains directionally consistent but more modest than the midstream reconfiguration relation.",
            "- Because `EV_Final` is not in the locked h=3 stable set, this result should be framed as `upstream directional stress -> midstream reconfiguration -> system shock`, not as a fully locked terminal vehicle-stage cascade.",
            "",
            "## Upstream Peak Months",
            "",
            f"- Train-derived upstream directional peak threshold (q={PEAK_QUANTILE:.1f}) yields {int((peak_df['split'] == 'test').sum())} test peaks.",
        ]
    )
    for row in peak_df[peak_df["split"] == "test"].itertuples(index=False):
        lines.append(
            f"- `{row.date:%Y-%m}` | stage={row.upstream_directional_stage:.3f} | "
            f"future shock gain h3={row.future_shock_gain_h3:.3f} | future midstream abs-dev gain h3={row.future_midstream_abs_dev_gain_h3:.3f}"
        )

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    df, train_mask, component_detail = build_stage_dataset()
    link_df = evaluate_all_links(df, train_mask)
    contrast_summary, contrast_boot, contrast_perm, contrast_observed = run_contrasts(df, train_mask)
    peak_df = build_peak_table(df, train_mask)

    link_out = OUTPUT_ROOT / "ev_h3_chain_propagation_metrics.csv"
    contrast_out = OUTPUT_ROOT / "ev_h3_chain_propagation_contrasts.csv"
    contrast_boot_out = OUTPUT_ROOT / "ev_h3_chain_propagation_contrasts_bootstrap.csv"
    contrast_perm_out = OUTPUT_ROOT / "ev_h3_chain_propagation_contrasts_permutation.csv"
    observed_out = OUTPUT_ROOT / "ev_h3_chain_propagation_contrast_observed.csv"
    peaks_out = OUTPUT_ROOT / "ev_h3_chain_propagation_peaks.csv"
    component_out = OUTPUT_ROOT / "ev_h3_chain_propagation_components.csv"
    md_out = OUTPUT_ROOT / "ev_h3_chain_propagation.md"
    fig_out = OUTPUT_ROOT / "ev_h3_chain_propagation.png"

    link_df.to_csv(link_out, index=False)
    contrast_summary.to_csv(contrast_out, index=False)
    contrast_boot.to_csv(contrast_boot_out, index=False)
    contrast_perm.to_csv(contrast_perm_out, index=False)
    contrast_observed.to_csv(observed_out, index=False)
    peak_df.to_csv(peaks_out, index=False)
    component_detail.to_csv(component_out, index=False)
    md_out.write_text(build_markdown(link_df, contrast_summary, peak_df), encoding="utf-8")
    make_figure(link_df, contrast_summary, fig_out)

    print(f"Wrote links: {link_out}")
    print(f"Wrote contrast summary: {contrast_out}")
    print(f"Wrote bootstrap samples: {contrast_boot_out}")
    print(f"Wrote permutation samples: {contrast_perm_out}")
    print(f"Wrote contrast observed table: {observed_out}")
    print(f"Wrote peak table: {peaks_out}")
    print(f"Wrote component table: {component_out}")
    print(f"Wrote summary: {md_out}")
    print(f"Wrote figure: {fig_out}")


if __name__ == "__main__":
    main()
