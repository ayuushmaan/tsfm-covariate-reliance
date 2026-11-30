# AAAI 2027 Workshop AI4TS — OpenReview submission fields

Paste-ready values. Venue facts: **7 pages excluding references** (AAAI-27 author kit),
double-blind PDF, non-archival (no proceedings), optional appendix after references.
Deadline on venue site: **Nov 20, 2026, 23:59 AoE** (OpenReview form displays
Nov 21, 4:29 PM local — treat Nov 20 as the real target and submit a day early).

## Title

```
Measuring Cross-Series Covariate Reliance in Time-Series Foundation Models
```

Alternative (if a subtitle is wanted):

```
Measuring Cross-Series Covariate Reliance: A Swap-Gap Audit of Ten TSFMs
```

## Keywords

```
time series foundation models, covariate utilization, evaluation and benchmarking, interpretability, forecasting, robustness, model auditing
```

## TL;DR

```
A marginal-preserving swap probe measures reliance on cross-series covariates across 9 TSFMs and 46 tasks; blind controls pin the zero floor and a planted law detects strong readers, with explicit limits on zero and near-zero gaps.
```

## Abstract

```
Across nine open time-series foundation models (TSFMs) and all 46 covariate tasks of fev-bench, we measure the swap gap: the accuracy lost when each series' covariates are replaced, at inference only, by another series' covariates. Marginals are preserved but target-covariate alignment changes, so the gap measures reliance on cross-series variation rather than total covariate use. Three covariate-blind controls read exactly $0.000$ in 272 seed-level cells; they pin the no-noise floor, while positive planted and real-data gaps show transmission only where they occur. At $\beta=1$ the planted law gives $+1.80$ for Chronos-2 (the only model swept from $\beta=0$ to $1$), $+1.89$ for TimesFM-3, and $+1.93$ for Chronos-2-synth, but negative values for $t_0$ and TimesFM-2.5: the planted test detects strong readers, not a universal pass/fail property. Reliance reaches $+1.71$ MASE on electricity prices and is near zero on most retail tasks. Gap and accuracy are distinct: over 406 rebuilt (model, task) cells the Spearman association is $\rho=-0.04$ ($p=0.40$), so we do not claim dependence or independence. The probe is model-agnostic and inference-only; reliance should be reported alongside error with these limits stated.
```

## Form fields

- **License:** `CC BY 4.0` (most reusable; non-archival workshop keeps copyright with you).
- **Email Sharing:** authorize (required to submit).
- **Data Release:** authorize (required to submit).
- **PDF:** must be anonymized — see checklist below.

## Anonymization checklist (double-blind PDF)

- [ ] No author names, affiliations, acknowledgments, or email addresses.
- [ ] No GitHub URL. Replace "details in repo" / "repo history" with "details in the released code".
- [ ] Cite the harness as "our released code"; keep model citations normal.
- [ ] Figures must not carry watermark text with the repo path.
- [ ] PDF metadata: set a neutral `\hypersetup{pdfauthor={},pdftitle={...}}` if using hyperref.

## Figure mapping for the PDF

| Draft slot | Local file |
|---|---|
| Fig 1 reliance by domain | `results/study2_reliance_by_domain.png` |
| Fig 2 feature distraction (Rohlik) | `results/study2_feature_distraction_rohlik.png` |
| Fig 3 domain reliance | `results/study2_domain_reliance.png` |
| Fig 4 accuracy vs reliance decoupling | `results/study3_decoupling_scatter.png` |
| Fig 5 linear reference (appendix) | `results/study3_linear_ceiling_comparison.png` |

Draft mentions `figure1.png`, `figure_full.png`, `heatmap_full.png` — those lived on the
GPU boxes and are gone; use the five above instead and adjust captions.

## Build notes

Files ready in `paper/`: `main.tex`, `references.bib`, `tab_planted.tex`,
`tab_tasks.tex`, `tab_decoupling.tex`, `tab_inventory.tex`, `tab_positioning.tex`.
Anonymized supplementary bundle: `paper/build/supplementary_anon.zip` (46 files,
~95 KB; ignored by git). Upload it in the OpenReview supplementary field.

No local LaTeX (`pdflatex`, `tectonic`, `pandoc` all missing). Two routes:
1. **Overleaf (recommended):** new project from the AAAI-27 author kit (brings
   `aaai2027.sty` / `aaai2027.bst`), upload `main.tex`, the six `tab_*.tex`, the
   `.bib`, and the five PNGs from `results/`, compile, download PDF.
2. **Local:** `winget install TectonicProject.Tectonic`, then `tectonic main.tex`.

Before submitting: check every figure caption against the rendered PNG (the captions
were written from filenames, not from viewing the images), and confirm the PDF has no
author metadata.
