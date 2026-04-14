#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.config import OUTPUT_ROOT
from analysis.datasets import build_modeling_dataset
from analysis.early_warning import evaluate_predictors


HORIZONS = [1, 3, 6, 12]
EVENT_QUANTILE = 0.9


def _layer_predictors(layer: str) -> list[str]:
    return [
        f"MF_t_{layer}",
        f"C_t_{layer}",
        f"D_t_{layer}",
        f"top10_share_{layer}",
        f"F_t_{layer}",
        f"Nt_{layer}",
        f"Et_{layer}",
        f"total_flow_{layer}",
    ]


def _predictor_family(name: str) -> str:
    if name.startswith(("MF_t_", "C_t_", "D_t_", "top10_share_")):
        return "structural"
    return "scale"


def _markdown_summary(results: pd.DataFrame) -> str:
    lines = [
        "# EV Benchmark Summary",
        "",
        "This is a first-pass predictive benchmark using existing monthly derived tables.",
        "",
    ]
    for target in sorted(results["target"].unique()):
        lines.append(f"## {target}")
        subset_all = results[results["target"] == target].sort_values(
            ["horizon_months", "auroc", "top20_precision"],
            ascending=[True, False, False],
        )
        subset_structural = subset_all[subset_all["family"] == "structural"]

        for horizon in sorted(subset_all["horizon_months"].unique()):
            top = subset_all[subset_all["horizon_months"] == horizon].head(5)
            lines.append(f"### Horizon {horizon} months")
            lines.append("Top overall:")
            for row in top.itertuples(index=False):
                lines.append(
                    f"- `{row.predictor}` | AUROC={row.auroc:.3f} | "
                    f"Top20 precision={row.top20_precision:.3f} | "
                    f"orientation={row.orientation}"
                )

            top_structural = subset_structural[subset_structural["horizon_months"] == horizon].head(3)
            if not top_structural.empty:
                lines.append("Top structural-only:")
                for row in top_structural.itertuples(index=False):
                    lines.append(
                        f"- `{row.predictor}` | AUROC={row.auroc:.3f} | "
                        f"Top20 precision={row.top20_precision:.3f} | "
                        f"orientation={row.orientation}"
                    )
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    dataset = build_modeling_dataset()
    dataset_out = OUTPUT_ROOT / "ev_modeling_dataset.csv"
    dataset.to_csv(dataset_out, index=False)

    all_results = []
    target_specs = {
        "sri_dwrc_value": _layer_predictors("value"),
        "sri_dwrc_mass": _layer_predictors("mass"),
        "sri_shock_value": _layer_predictors("value"),
        "sri_shock_mass": _layer_predictors("mass"),
    }

    for target, predictors in target_specs.items():
        results = evaluate_predictors(
            dataset,
            target_col=target,
            predictor_cols=predictors,
            horizons=HORIZONS,
            quantile=EVENT_QUANTILE,
        )
        all_results.append(results)

    combined = pd.concat(all_results, ignore_index=True)
    combined["family"] = combined["predictor"].map(_predictor_family)
    combined_out = OUTPUT_ROOT / "ev_early_warning_benchmark.csv"
    combined.to_csv(combined_out, index=False)

    summary = _markdown_summary(combined)
    (OUTPUT_ROOT / "ev_early_warning_benchmark.md").write_text(summary, encoding="utf-8")

    best = (
        combined.sort_values(["target", "horizon_months", "auroc"], ascending=[True, True, False])
        .groupby(["target", "horizon_months"], as_index=False)
        .head(3)
    )
    best_out = OUTPUT_ROOT / "ev_early_warning_top_hits.csv"
    best.to_csv(best_out, index=False)

    structural_only = combined[combined["family"] == "structural"].copy()
    structural_out = OUTPUT_ROOT / "ev_early_warning_structural_only.csv"
    structural_only.to_csv(structural_out, index=False)

    print(f"Wrote dataset: {dataset_out}")
    print(f"Wrote benchmark: {combined_out}")
    print(f"Wrote summary: {OUTPUT_ROOT / 'ev_early_warning_benchmark.md'}")
    print(f"Wrote top hits: {best_out}")
    print(f"Wrote structural-only benchmark: {structural_out}")


if __name__ == "__main__":
    main()
