"""Regenerate the two data-linked paper figures from the rebuilt result tables."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import spearmanr

MODEL_ORDER = [
    "chronos2", "chronos2_synth", "timesfm3", "timesfm25", "t0",
    "toto", "tabpfn_ts", "bolt", "tirex2", "moirai2",
]


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"empty table: {path}")
    return rows


def make_scatter(rows: list[dict], out: Path) -> dict:
    x = [float(row["swap_gap"]) for row in rows]
    y = [float(row["intact"]) for row in rows]
    stat = spearmanr(x, y)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(x, y, s=18, alpha=0.65, edgecolors="none")
    ax.axhline(0, color="0.75", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="0.75", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Swap gap (MASE)")
    ax.set_ylabel("Intact MASE")
    ax.set_title("Gap and accuracy are distinct")
    ax.annotate(
        f"n={len(x)}  Spearman rho={stat.statistic:+.2f}  p={stat.pvalue:.2f}",
        xy=(0.03, 0.96), xycoords="axes fraction", ha="left", va="top", fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"n": len(x), "rho": float(stat.statistic), "p": float(stat.pvalue)}


def make_domain_plot(rows: list[dict], out: Path) -> dict:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        values[row["domain"]][row["model"]].append(float(row["swap_gap"]))
    domains = sorted(values, key=lambda domain: sum(
        sum(items) / len(items) for items in values[domain].values()
    ) / len(values[domain]))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    width = 0.085
    positions = list(range(len(domains)))
    for index, model in enumerate(MODEL_ORDER):
        means = [
            sum(values[domain].get(model, [0.0])) / len(values[domain].get(model, [1]))
            for domain in domains
        ]
        offsets = [position + (index - len(MODEL_ORDER) / 2) * width for position in positions]
        ax.bar(offsets, means, width=width, label=model)
    ax.axhline(0, color="0.45", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(domains, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Mean swap gap (MASE)")
    ax.set_title("Covariate reliance by domain")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"domains": len(domains), "models": len(MODEL_ORDER)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", default="results/rebuilt/table_full.csv")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()
    table = Path(args.table)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(table)
    scatter = make_scatter(rows, outdir / "study3_decoupling_scatter.png")
    domain = make_domain_plot(rows, outdir / "study2_reliance_by_domain.png")
    print({"scatter": scatter, "domain": domain})


if __name__ == "__main__":
    main()
