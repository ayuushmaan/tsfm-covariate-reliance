"""Portable fev-bench sweep CLI for the TSFM covariate-reliance audit.

Dry run, zero downloads:
    python experiments/run_night1.py --mode dry

Real sweep, on a GPU box with checkpoints/data:
    python experiments/run_night1.py --mode real --models bolt chronos2 --chunks F0b --seeds 0 1

Rows are banked as JSONL and resume by (model, task, seed).
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
from pathlib import Path

CHUNKS = {
    "F0a": ("series", ["rohlik_orders_1D", "rossmann_1W", "rossmann_1D", "uk_covid_nation_1D/cumulative"], [0, 1, 2], 512, 32),
    "F0b": ("xwin", ["epf_np", "solar_with_weather_1H", "uci_air_quality_1H", "proenfo_gfc14"], [0, 1], 512, None),
    "F1": ("xwin", ["proenfo_gfc12", "proenfo_gfc17"], [0, 1], 512, None),
    "F2": ("series", ["rohlik_sales_1D", "rohlik_sales_1W", "rohlik_orders_1W", "uk_covid_nation_1D/new", "uk_covid_nation_1W/new", "uk_covid_nation_1W/cumulative"], [0, 1], 512, 64),
    "F3": ("xwin", ["entsoe_15T", "entsoe_30T", "entsoe_1H", "epf_be", "epf_de", "epf_fr", "epf_pjm"], [0, 1], 512, None),
    "F4": ("series", ["restaurant", "hermes", "walmart"], [0, 1], 512, 64),
    "F5": ("series", ["m5_1D", "m5_1W", "m5_1M"], [0, 1], 512, 64),
    "F6": ("series", ["favorita_stores_1D", "favorita_stores_1W", "favorita_stores_1M", "favorita_transactions_1D", "favorita_transactions_1W", "favorita_transactions_1M"], [0, 1], 512, 64),
    "F7": ("xwin", ["solar_with_weather_15T", "uci_air_quality_1D"], [0, 1], 512, None),
    "F8": ("series", ["kdd_cup_2022_10T", "kdd_cup_2022_30T", "kdd_cup_2022_1D", "redset_5T", "redset_15T", "redset_1H", "gvar"], [0, 1], 512, 64),
    "F9": ("xwin", ["fred_md_2025/cee", "fred_qd_2025/cee"], [0, 1], 512, None),
    "F5B": ("series", ["m5_1W", "m5_1M"], [0, 1], 512, 64),
    "F6B": ("series", ["favorita_transactions_1D", "favorita_transactions_1W", "favorita_transactions_1M"], [0, 1], 512, None),
}

FEV_YAML = "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/fev_bench/tasks.yaml"
SUPPORTED_MODELS = [
    "bolt", "chronos2", "chronos2_synth", "tirex2", "t0", "toto",
    "timesfm25", "timesfm3", "moirai2", "tabpfn_ts",
]


def _existing_keys(path: Path, resume: bool) -> set[tuple[str, str, int]]:
    if not resume or not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            done.add((row["model"], row["task"], int(row["seed"])))
        except Exception:
            continue
    return done


def _bank(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _load_pipeline(name: str, cache: dict):
    if name in cache:
        return cache[name]
    if name == "bolt":
        loader = importlib.import_module("tsfm_audit.adapters").load_bolt
    elif name == "chronos2":
        loader = importlib.import_module("tsfm_audit.adapters").load_chronos2
    elif name == "chronos2_synth":
        loader = importlib.import_module("tsfm_audit.adapters").load_chronos2_synth
    elif name == "tirex2":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_tirex
    elif name == "t0":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_t0
    elif name == "toto":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_toto
    elif name == "timesfm25":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_timesfm25
    elif name == "timesfm3":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_timesfm3
    elif name == "moirai2":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_moirai2
    elif name == "tabpfn_ts":
        loader = importlib.import_module("tsfm_audit.adapters_extra").load_tabpfn
    else:
        raise ValueError(f"unsupported real model: {name}")
    cache[name] = loader()
    return cache[name]


def _make_predictor(name: str, pipeline, n_known: int, meta: dict):
    adapters = importlib.import_module("tsfm_audit.adapters")
    extra = importlib.import_module("tsfm_audit.adapters_extra")
    if name == "naive":
        return adapters.naive_last_value
    if name == "bolt":
        return adapters.make_bolt_predict(pipeline)
    if name == "chronos2":
        return adapters.make_chronos2_predict(pipeline, **meta)
    if name == "chronos2_synth":
        return adapters.make_chronos2_predict(pipeline, **meta)
    if name == "tirex2":
        return extra.make_tirex_predict(pipeline)
    if name == "t0":
        return extra.make_t0_predict(pipeline, n_known)
    if name == "toto":
        return extra.make_toto_predict(pipeline, num_samples=32)
    if name == "timesfm25":
        return extra.make_timesfm25_predict(pipeline, n_known)
    if name == "timesfm3":
        return extra.make_timesfm3_predict(pipeline, n_known)
    if name == "moirai2":
        return extra.make_moirai2_predict(pipeline)
    if name == "tabpfn_ts":
        return extra.make_tabpfn_predict(pipeline, ids=meta.get("ids"))
    raise ValueError(f"unsupported real model: {name}")


def _task_specs(args) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    name_to_kind = {name: spec[0] for spec in CHUNKS.values() for name in spec[1]}
    if args.chunks:
        for chunk in args.chunks:
            if chunk not in CHUNKS:
                raise SystemExit(f"unknown chunk: {chunk}")
            specs.extend((name, CHUNKS[chunk][0]) for name in CHUNKS[chunk][1])
    if args.tasks:
        specs.extend((name, name_to_kind.get(name, "auto")) for name in args.tasks)
    if not specs:
        specs = [(name, CHUNKS["F0b"][0]) for name in CHUNKS["F0b"][1]]
    seen = set()
    unique = []
    for name, kind in specs:
        if name not in seen:
            seen.add(name)
            unique.append((name, kind))
    return unique[: args.max_tasks] if args.max_tasks else unique


def _select_series(arrays: dict, seed: int, subsample: int | None) -> tuple[dict, dict]:
    idx = list(range(len(arrays["ids"])))
    if subsample and len(idx) > subsample:
        idx = sorted(random.Random(seed).sample(idx, subsample))
    keys = ["Y_past", "X_past", "X_future", "Y_future"]
    data = {key: arrays[key][idx] for key in keys}
    meta = {
        "ids": [arrays["ids"][i] for i in idx],
        "past_ts": [arrays["past_ts"][i] for i in idx],
        "fut_ts": [arrays["fut_ts"][i] for i in idx],
        "col_names": arrays["col_names"],
        "known_names": arrays["known_names"],
        "cat_maps": arrays["cat_maps"],
    }
    return data, meta


def run_dry(args, out: Path) -> None:
    from tsfm_audit.adapters import naive_last_value, oracle_lagged
    from tsfm_audit.harness import run_probe
    from tsfm_audit.planted import PlantedConfig, generate_planted_panel

    names = args.models or ["naive", "oracle"]
    predictors = {"naive": naive_last_value, "oracle": oracle_lagged(1.0)}
    unknown = [name for name in names if name not in predictors]
    if unknown:
        raise SystemExit(f"dry mode supports {sorted(predictors)}; got {unknown}")
    done = _existing_keys(out, args.resume)
    rows = []
    for seed in args.seeds:
        panel = generate_planted_panel(1.0, PlantedConfig(n_series=args.n_series, seed=seed))
        kwargs = {key: panel[key] for key in ["Y_past", "X_past", "X_future", "Y_future"]}
        for name in names:
            if (name, "planted_dry", seed) in done:
                continue
            result = run_probe(name, "planted_dry", **kwargs, predict=predictors[name], seed=seed)
            row = result.to_dict()
            row["mode"] = "dry"
            rows.append(row)
    if not rows:
        print(f"resume skipped all rows in {out}")
        return
    _bank(out, rows)
    for row in rows:
        print(f"dry s={row['seed']} {row['model']}: gap={row['swap_gap']:+.4f}")
    oracle_rows = [row for row in rows if row["model"] == "oracle"]
    naive_rows = [row for row in rows if row["model"] == "naive"]
    if oracle_rows and max(row["swap_gap"] for row in oracle_rows) <= 0.01:
        raise SystemExit("dry-run failed: oracle should show positive swap gap")
    if naive_rows and max(abs(row["swap_gap"]) for row in naive_rows) > 1e-9:
        raise SystemExit("dry-run failed: naive control should have zero swap gap")
    print(f"[dry-run] OK — {len(rows)} rows banked to {out}; no downloads performed")


def run_real(args, out: Path) -> None:
    from fev import Benchmark
    from tsfm_audit.fev_convert import window_to_arrays
    from tsfm_audit.harness import run_probe, run_probe_windows

    specs = _task_specs(args)
    bench = Benchmark.from_yaml(FEV_YAML)
    tasks = {task.task_name: task for task in bench.tasks}
    cache: dict = {}
    done = _existing_keys(out, args.resume)
    rows = []
    for task_name, kind in specs:
        if task_name not in tasks:
            print(f"skip {task_name}: not in fev-bench")
            continue
        task = tasks[task_name]
        first = window_to_arrays(task.get_window(0), max_context=args.max_context)
        if kind == "auto":
            kind = "series" if len(first["ids"]) > 1 else "xwin"
        if kind == "series":
            data, meta = _select_series(first, args.seeds[0], args.subsample)
            predictors = {name: _make_predictor(name, _load_pipeline(name, cache), first["n_known"], meta)
                          for name in args.models}
            for seed in args.seeds:
                for name, predict in predictors.items():
                    if (name, task_name, seed) in done:
                        continue
                    result = run_probe(name, task_name, **data, predict=predict, seed=seed)
                    row = result.to_dict()
                    row["mode"] = "real"
                    rows.append(row)
                    _bank(out, [row])
                    print(f"{task_name} s={seed} {name}: gap={result.swap_gap:+.4f}")
        else:
            windows = []
            for window_index in range(task.num_windows):
                arrays = window_to_arrays(task.get_window(window_index), max_context=args.max_context)
                windows.append({key: arrays[key][0] for key in ["Y_past", "X_past", "X_future", "Y_future"]})
            predictors = {name: _make_predictor(name, _load_pipeline(name, cache), first["n_known"], {})
                          for name in args.models}
            for seed in args.seeds:
                for name, predict in predictors.items():
                    if (name, task_name, seed) in done:
                        continue
                    result = run_probe_windows(name, task_name, windows, predict=predict, seed=seed,
                                               max_context=args.max_context)
                    row = result.to_dict()
                    row["mode"] = "real"
                    rows.append(row)
                    _bank(out, [row])
                    print(f"{task_name} s={seed} {name}: gap={result.swap_gap:+.4f}")
    print(f"[real] {len(rows)} rows banked to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry", "real"], default="dry")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--chunks", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--out", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--n-series", type=int, default=32)
    args = parser.parse_args()
    if args.mode == "real":
        args.models = args.models or ["bolt", "chronos2"]
        unknown = [name for name in args.models if name not in SUPPORTED_MODELS]
        if unknown:
            raise SystemExit(f"unsupported real model(s): {unknown}; supported: {SUPPORTED_MODELS}")
        out = Path(args.out or "results/night1.jsonl")
        run_real(args, out)
    else:
        out = Path(args.out or "results/night1_dry.jsonl")
        run_dry(args, out)


if __name__ == "__main__":
    main()
