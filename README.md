# Do Time-Series Foundation Models Read Their Covariates?

**A benchmark-wide, model-agnostic audit of covariate use in time-series foundation models (TSFMs).**

Benchmarks report accuracy *with covariates present* but never check whether the model *uses* them. This repo measures **covariate reliance** (swap gap): accuracy lost when each series' covariates are swapped with another series' covariates at evaluation time.

> Paper: AI4TS-style workshop submission, 7 pages excluding references/appendix. Inference-only — no pretraining.

## Why this matters

- **Real gap:** `fev-bench` (100 tasks, 46 with covariates, Sep 2025) reports accuracy gains from covariates, but with-vs-without comparisons do not show whether a model uses covariate identity at inference.
- **Cheap, decisive probe:** inference-only corruptions (cross-series swap, time permutation) work on any published checkpoint. No training, one GPU-night.
- **What I built:** a model-agnostic harness + planted-signal dose-response + ceiling regression, with a portable dry-run and a documented GPU-box sweep.

**Skills demonstrated:** zero-shot TSFM evaluation (Chronos-2, TimesFM-3, Moirai-2, Toto, TabPFN-TS, TiRex), `fev` benchmark integration, robust metrics (MASE/WQL/SQL), experimental design (swap seeds, ablations), Python packaging, figure/table generation for papers.

## Key idea in 30 seconds

```
intact:      y_hat = model(y_past, X_own_past, X_own_future)
swapped:     y_hat = model(y_past, X_other_past, X_other_future)  # same marginals, wrong alignment
time-perm:   y_hat = model(y_past, permute(X_own))                # breaks alignment, keeps marginals

covariate reliance (swap gap) = score(swapped) - score(intact)   # >0 means model used covariates
```

- **Control:** Chronos-Bolt (univariate) should have gap ≈ 0.
- **Ceiling:** per-series ridge of target on lagged covariates = how much covariates *could* contribute.
- **Planted signal:** `y_t = AR Dynamics + β·x_{t-k}`, β ∈ [0,1] → dose-response curve per model: at what β does use appear?

## Repo layout

```
src/tsfm_audit/      # importable library (the hireable artifact)
  probes.py          # swap_across_series, permute_time, truncate_context
  planted.py         # synthetic generator: y = dynamics + β·lagged x
  metrics.py         # MASE, WQL, skill scores
  ceiling.py         # ridge-regression ceiling
  harness.py         # run_probe(): intact vs corrupted, multi-seed banking
  adapters.py        # thin wrappers: chronos2, timesfm, moirai, toto, tabpfn_ts, bolt
experiments/
  run_planted_demo.py  # GPU-free demo: proves harness works (run this first)
  run_night1.py        # config-driven sweep CLI: --mode dry / --mode real
paper/
  outline.md         # workshop structure + figures/tables spec
  claims_map.csv     # claim -> evidence -> proof -> reproduction command
scripts/audit/       # paper validator, result validator, chunk merge, artifact rebuild
tests/
  test_probes.py     # unit tests for probes + metrics
results/             # banked per-model JSONL (gitignored except demo)
```

## Quickstart (2 min, no GPU, zero downloads)

```bash
pip install -e ".[demo]"
python experiments/run_planted_demo.py --betas 0 0.2 0.4 0.6 0.8 1.0 --n-series 32 --seed 0
# writes results/demo_planted.json + results/demo_figure.png
python experiments/run_night1.py --mode dry --seeds 0 --out results/night1_dry.jsonl
python -m pytest tests/ -q
```

Expected demo output: a `covariate-blind` baseline has flat dose-response (gap ≈ 0 for all β); a `covariate-using` oracle tracks the ceiling. That contrast *is* Figure 2 of the paper in miniature.

## Smoke test: Chronos-2 vs Bolt (remote GPU only — laptop stays clean)

Local validation first (mocks, no downloads — `chronos`/`fev` are NOT installed here):

```bash
python experiments/smoke_mini.py --dry-run   # expect chronos2(fake) gap >0, bolt(fake) gap ~0
```

Then on your marimo/Modal GPU box (checkpoints + data download THERE, never here):

```bash
# option A — script
python experiments/smoke_mini.py --remote --max-tasks 2 --seeds 0 --out results/smoke_mini.jsonl
# option B — interactive notebook (recommended: planted dose-response through REAL checkpoints + Fig)
marimo edit notebooks/smoke_chronos_bolt_marimo.py
```

`src/tsfm_audit/adapters.py` imports stay light by design — `torch`/`chronos`/`fev`
are imported lazily inside `load_chronos2()`/`load_bolt()`/`run_remote()` only.
A test (`test_import_is_light`) fails the suite if that rule ever breaks.

## Full benchmark (GPU box)

`run_night1.py` is a plain Python CLI; it does not require marimo. The dry mode is the default and validates wiring with planted panels, fake predictors, zero downloads, and no token. Real mode imports `fev` and model libraries lazily, downloads data/checkpoints on the machine where it runs, and resumes from JSONL by `(model, task, seed)`.

```bash
pip install -e ".[full]"
python experiments/run_night1.py --mode real --models bolt chronos2 --chunks F0b --seeds 0 1
python experiments/run_night1.py --mode real --models t0 timesfm3 tabpfn_ts --chunks F1 F2 --seeds 0 1 --resume
```

Supported real models: `bolt`, `chronos2`, `chronos2_synth`, `tirex2`, `t0`, `toto`, `timesfm25`, `timesfm3`, `moirai2`, `tabpfn_ts`. Gated checkpoints may require an accepted license and `HF_TOKEN` in the environment; none of that is needed for `--mode dry`, tests, or paper/table work.

For a clean full rerun on any GPU box, print the per-chunk commands and run them one at a time so each bank is independently resumable:

```bash
python scripts/audit/print_rerun_commands.py
python scripts/audit/print_rerun_commands.py --resume
```

See `paper/outline.md` for the Night-1 / Night-2 schedule and `src/tsfm_audit/adapters.py` for per-model covariate API notes.

## Publication audit

```bash
python scripts/audit/validate_paper.py paper/main.tex
python scripts/audit/merge_sweep_chunks.py results/raw_chunks --out results/full_sweep.jsonl
python scripts/audit/validate_results.py results/full_sweep.jsonl
python scripts/audit/rebuild_artifacts.py results/full_sweep.jsonl --figures
python scripts/audit/make_paper_figures.py results/rebuilt/table_full.csv --outdir results
```

`paper/claims_map.csv` maps each paper claim to its table/figure, formal proposition,
and reproduction command. The raw per-cell bank is `results/full_sweep.jsonl`;
chunk files exported from the GPU box belong in `results/raw_chunks/full_*.jsonl`.
The current bank has 940 seed-level rows over 46 tasks and 10 models (including TabPFN-TS v3 run); `m5_1D` uses the
same 64-series preselection as other large retail tasks, and TabPFN-TS is omitted
because inference requires a license token that was unavailable in the sandbox.

## Verified facts (Oct 2026)

| Claim | Status |
|---|---|
| fev-bench: 100 tasks / 46 with covariates, `pip install fev` | ✅ verified — arXiv 2509.26468, github.com/autogluon/fev |
| Chronos-2 (120M): past + known covariates, group attention | ✅ verified — HF `amazon/chronos-2` |
| TimesFM 2.5: covariates via XReg (`timesfm[xreg]`) | ✅ verified — google-research/timesfm |
| TimesFM 3.0 (330M, Aug 2026): native multivariate + covariates | ✅ verified — research.google blog 2026-08-31 |
| AI4TS submission: 7 pages excluding refs/appendix | ✅ verified — deadline Nov 20, 2026, 23:59 AoE |
| GIFT-Eval has no covariates → context-probe only or drop | ✅ confirmed by fev-bench paper Table 1 |
| Only Chronos-2 + TabPFN-TS (+ COSMIC) use covariates per fev-bench eval | ✅ verified — fev-bench §6 |

Position vs concurrent work: Won (shuffle gain, 3 models), Berthelier et al. (planted same-time, 2 models), t0 (shift/perm on 1 task) — cite & contrast; we do benchmark-wide + dose-response. Term: **"covariate reliance" / "swap gap"** (not "dependence" — Pan & Ezzat use that for with-vs-without).

## Results (9 models × 46 fev-bench covariate tasks)

![Swap gap per model per domain](results/study2_reliance_by_domain.png)
![With-vs-without covariates on rohlik](results/study2_feature_distraction_rohlik.png)

Headlines: reliance varies widely by task and model; accuracy does not imply reliance; blind controls read exactly 0.000 across audited cells. Full numbers are in `results/` and the paper tables.

## License

MIT — benchmarks/models keep their own licenses (TimesFM-3, Moirai weights are non-commercial; fine for research).
