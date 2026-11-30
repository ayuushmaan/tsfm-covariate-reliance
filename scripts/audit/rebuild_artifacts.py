"""Rebuild machine-readable result artifacts from the merged sweep bank.

Usage:
    python scripts/audit/rebuild_artifacts.py results/full_sweep.jsonl

Outputs go to results/rebuilt/ by default.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_ORDER = [
    "chronos2", "chronos2_synth", "timesfm3", "timesfm25", "t0", "toto",
    "tabpfn_ts", "bolt", "tirex2", "moirai2", "naive",
]
BLIND_MODELS = {"bolt", "tirex2", "moirai2", "naive"}


def _domain(task: str) -> str:
    name = task.lower()
    if "epf_" in name:
        return "EPF price"
    if "proenfo" in name:
        return "ProEnFo"
    if "uci_air" in name:
        return "UCI air"
    if "solar" in name:
        return "Solar"
    if "rohlik" in name:
        return "Rohlik"
    if "uk_covid" in name:
        return "UK COVID"
    if "rossmann" in name or "m5_" in name or "favorita" in name or "walmart" in name or "restaurant" in name or "hermes" in name:
        return "Retail"
    if "entsoe" in name or "redset" in name or "gvar" in name or "kdd_cup" in name:
        return "Energy systems"
    if "fred" in name:
        return "Macroeconomic"
    return "Other"


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]) -> float:
    return float(np.nanmean(np.asarray(values, dtype=float))) if values else float("nan")


def _model_rank(model: str) -> tuple[int, str]:
    try:
        return (MODEL_ORDER.index(model), model)
    except ValueError:
        return (len(MODEL_ORDER), model)


def rebuild(path: Path, outdir: Path, figures: bool) -> dict:
    rows = _load(path)
    outdir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["model"])].append(row)

    cell_rows = []
    for (task, model), group in sorted(groups.items()):
        cell_rows.append({
            "task": task,
            "domain": _domain(task),
            "model": model,
            "n": len(group),
            "intact": round(_mean([row["mase_intact"] for row in group]), 6),
            "swapped": round(_mean([row["mase_swapped"] for row in group]), 6),
            "timeperm": round(_mean([row["mase_timeperm"] for row in group]), 6),
            "swap_gap": round(_mean([row["swap_gap"] for row in group]), 6),
            "timeperm_gap": round(_mean([row["timeperm_gap"] for row in group]), 6),
        })
    _write_csv(outdir / "table_full.csv",
               ["task", "domain", "model", "n", "intact", "swapped", "timeperm", "swap_gap", "timeperm_gap"],
               cell_rows)

    model_rows = []
    for model in sorted({row["model"] for row in rows}, key=_model_rank):
        subset = [row for row in rows if row["model"] == model]
        model_rows.append({
            "model": model,
            "n_rows": len(subset),
            "n_tasks": len({row["task"] for row in subset}),
            "mean_intact": round(_mean([row["mase_intact"] for row in subset]), 6),
            "mean_swap_gap": round(_mean([row["swap_gap"] for row in subset]), 6),
            "mean_timeperm_gap": round(_mean([row["timeperm_gap"] for row in subset]), 6),
        })
    _write_csv(outdir / "model_summary.csv",
               ["model", "n_rows", "n_tasks", "mean_intact", "mean_swap_gap", "mean_timeperm_gap"],
               model_rows)

    domain_rows = []
    domains = sorted({cell["domain"] for cell in cell_rows})
    models = [row["model"] for row in model_rows]
    for domain in domains:
        for model in models:
            values = [cell["swap_gap"] for cell in cell_rows if cell["domain"] == domain and cell["model"] == model]
            if not values:
                continue
            domain_rows.append({
                "domain": domain,
                "model": model,
                "n_tasks": len(values),
                "mean_swap_gap": round(float(np.mean(values)), 6),
            })
    _write_csv(outdir / "domain_summary.csv",
               ["domain", "model", "n_tasks", "mean_swap_gap"],
               domain_rows)

    blind = [row for row in rows if row["model"] in BLIND_MODELS]
    nonzero_blind = [row for row in blind if abs(float(row["swap_gap"])) > 1e-9]
    max_cell = max(cell_rows, key=lambda row: row["swap_gap"]) if cell_rows else None
    min_cell = min(cell_rows, key=lambda row: row["swap_gap"]) if cell_rows else None
    summary = {
        "input": str(path),
        "rows": len(rows),
        "tasks": len({row["task"] for row in rows}),
        "models": sorted({row["model"] for row in rows}, key=_model_rank),
        "cells": len(cell_rows),
        "blind_rows": len(blind),
        "nonzero_blind_rows": len(nonzero_blind),
        "max_gap_cell": max_cell,
        "min_gap_cell": min_cell,
        "outputs": ["table_full.csv", "model_summary.csv", "domain_summary.csv"],
    }

    if figures:
        import matplotlib.pyplot as plt

        names = models
        means = [next(row["mean_swap_gap"] for row in model_rows if row["model"] == model) for model in names]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(names, means)
        ax.set_ylabel("Mean swap gap")
        ax.set_title("Covariate reliance by model")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "figure_full.png", dpi=150)
        plt.close(fig)

        tasks = sorted({row["task"] for row in cell_rows})
        heatmap = np.full((len(names), len(tasks)), np.nan)
        index = {(row["model"], row["task"]): row["swap_gap"] for row in cell_rows}
        for i, model in enumerate(names):
            for j, task in enumerate(tasks):
                if (model, task) in index:
                    heatmap[i, j] = index[(model, task)]
        fig, ax = plt.subplots(figsize=(16, 5))
        image = ax.imshow(heatmap, aspect="auto", vmin=-0.2, vmax=0.6)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels([task.split("/")[0][:14] for task in tasks], rotation=90, fontsize=6)
        fig.colorbar(image, shrink=0.8)
        fig.tight_layout()
        fig.savefig(outdir / "heatmap_full.png", dpi=150)
        plt.close(fig)
        summary["outputs"].extend(["figure_full.png", "heatmap_full.png"])

    (outdir / "artifact_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="results/full_sweep.jsonl")
    parser.add_argument("--out", default="results/rebuilt")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    path = Path(args.path)
    if not path.exists():
        raise SystemExit(f"missing result bank: {path}")
    summary = rebuild(path, Path(args.out), args.figures)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
