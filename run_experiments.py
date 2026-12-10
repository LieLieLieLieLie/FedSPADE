"""
Complete GPU Experimental Campaign for FedSPADE (Advanced Engineering Informatics submission).

Executes seven non-redundant, publication-grade experiments on GPU with strict
checkpointing into `results/models/` (raw JSON/NPZ) and `results/tables/` (CSV):
  - Exp 1: Main 10-Seed Benchmark (4 datasets x 10 primary methods + 4 DP-matched/tabular/non-DP references x 10 matched seeds + Holm-Bonferroni)
  - Exp 2: Open-Set / Zero-Day Detection with Low-FPR Operating Points (10 seeds x 4 datasets x 10 methods; OOD-AUROC, OOD-AUPR, FPR@95, TPR@5%FPR, TPR@10%FPR)
  - Exp 3: 10-Seed Controlled Equal-Dimension Component Ablation Study (4 datasets x 7 variants including PSD-clip-only control)
  - Exp 4: Privacy-Utility Sweep & Theorem 2B Weyl Spectral Concentration Audit (5 seeds)
  - Exp 5: Extreme Asynchrony Staleness Stress (1x->12x) & (d_r x beta_cb) Sensitivity Grid
  - Exp 6: Qualitative System Timeline & Spectral-Mahalanobis Embedding Diagnostics
  - Exp 7: Realistic Natural Non-IID Continuous Drift Protocol (5 seeds x 4 datasets; organic Dirichlet(0.25) specialization + zero synthetic affine shift)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from fedspade.config import (
    ABLATION_VARIANTS,
    ALL_METHODS,
    DATASETS,
    EXTRA_REFERENCE_METHODS,
    MODELS_DIR,
    OPENSET_HOLDOUTS,
    TABLES_DIR,
    ExperimentConfig,
)
from fedspade.metrics import holm_bonferroni_paired_tests
from fedspade.methods import build_runner
from fedspade.stream_engine import EventDrivenFederatedStream


MAIN_SEEDS = list(range(2026, 2036))       # 10 matched seeds -> Wilcoxon p_min = 0.00195
SWEEP_SEEDS = list(range(2026, 2031))      # 5 matched seeds for privacy, staleness & natural drift
GRID_SEEDS = list(range(2026, 2029))       # 3 matched seeds for 30-cell sensitivity heatmap


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def _save_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, indent=2)


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# EXP 1: MAIN 10-SEED BENCHMARK (PRIMARY 10 + 4 DP-MATCHED/TABULAR REFERENCES)
# =============================================================================
def run_exp1_main(reuse_baselines: bool = False):
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 1: Main 10-Seed Benchmark (10 primary + 4 DP-matched/tabular references)")
    print("=" * 78)

    full_methods = ALL_METHODS + EXTRA_REFERENCE_METHODS
    unchanged_baselines = [m for m in full_methods if not m.startswith("FedSPADE")]

    existing_recs = {}
    existing_hists = {}
    exp1_path = MODELS_DIR / "exp1_main_10seed.json"
    if reuse_baselines and exp1_path.exists():
        old = _load_json(exp1_path)
        for r in old.get("records", []):
            if r["method"] in unchanged_baselines:
                existing_recs[(r["dataset"], int(r["seed"]), r["method"])] = r
        for ds in DATASETS:
            for m in unchanged_baselines:
                h_list = old.get("histories", {}).get(ds, {}).get(m, [])
                if len(h_list) == len(MAIN_SEEDS):
                    existing_hists[(ds, m)] = h_list
        print(f"  Loaded {len(existing_recs)} cached unchanged non-DP baseline records for exact reuse.")

    records: List[Dict] = []
    histories: Dict[str, Dict[str, List[List[Dict]]]] = {
        ds: {m: [] for m in full_methods} for ds in DATASETS
    }
    stream_stats: Dict[str, List[Dict]] = {ds: [] for ds in DATASETS}

    for ds in DATASETS:
        ds_t0 = time.perf_counter()
        for s_idx, seed in enumerate(MAIN_SEEDS):
            cfg = ExperimentConfig(dataset=ds, seed=seed)
            stream = EventDrivenFederatedStream(cfg)
            steps, diag = stream.generate_event_schedule()
            stream_stats[ds].append({
                "seed": seed,
                "staleness_mean": diag["staleness_mean"],
                "staleness_max": diag["staleness_max"],
                "staleness_p90": diag["staleness_p90"],
                "total_wall_time": diag["total_wall_time"],
            })
            for m in full_methods:
                key = (ds, seed, m)
                if key in existing_recs and (ds, m) in existing_hists:
                    records.append(existing_recs[key])
                    histories[ds][m].append(existing_hists[(ds, m)][s_idx])
                    continue
                runner = build_runner(m, cfg, stream)
                out = runner.run(steps, diag)
                records.append(out["summary"])
                histories[ds][m].append([
                    {
                        "step": h["step"],
                        "macro_f1": h["macro_f1"],
                        "macro_f1_seen": h["macro_f1_seen"],
                        "bal_acc": h["bal_acc"],
                        "ece": h["ece"],
                    }
                    for h in out["history"]
                ])
            f_spade = [r["macro_f1"] for r in records if r["dataset"] == ds and r["seed"] == seed and r["method"] == "FedSPADE"][0]
            f_gbt = [r["macro_f1"] for r in records if r["dataset"] == ds and r["seed"] == seed and r["method"] == "Fed-HistGBT"][0]
            f_agcdp = [r["macro_f1"] for r in records if r["dataset"] == ds and r["seed"] == seed and r["method"] == "FedAGC-DP"][0]
            print(f"  [{ds:10s} | seed={seed}] FedSPADE={f_spade:.4f} | Fed-HistGBT={f_gbt:.4f} | FedAGC-DP={f_agcdp:.4f} | elapsed={time.perf_counter()-ds_t0:.1f}s")

    df = pd.DataFrame(records)
    metrics_cols = [
        "macro_f1", "bal_acc", "acc", "auroc", "shifted_f1", "client_dispersion",
        "client_worst_f1", "forgetting", "bwt", "aia_f1", "ece", "brier", "nll",
        "ps_ece", "ps_brier", "ood_auroc", "ood_aupr", "ood_fpr95",
        "comm_kb_per_event", "comm_total_mb", "aux_mem_kb", "runtime_s",
    ]
    for col in metrics_cols:
        if col not in df.columns:
            df[col] = float("nan")

    agg_rows = []
    for ds in DATASETS:
        for m in full_methods:
            sub = df[(df["dataset"] == ds) & (df["method"] == m)]
            row = {"dataset": ds, "method": m}
            for col in metrics_cols:
                vals = sub[col].dropna().to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg_rows.append(row)
    for m in full_methods:
        sub_m = df[df["method"] == m]
        per_seed = sub_m.groupby("seed")[metrics_cols].mean()
        row = {"dataset": "AVERAGE", "method": m}
        for col in metrics_cols:
            vals = per_seed[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(TABLES_DIR / "table_main_10seed.csv", index=False)

    eff_cols = ["dataset", "method", "comm_kb_per_event_mean", "comm_total_mb_mean", "aux_mem_kb_mean", "runtime_s_mean", "runtime_s_std"]
    df_agg[eff_cols].to_csv(TABLES_DIR / "table_efficiency.csv", index=False)

    # Paired Holm-Bonferroni significance tests: FedSPADE (eps=4) vs 9 primary 2025-2026 baselines
    # PLUS separately vs DP-matched & tabular references
    sig_rows = []
    primary_baselines = [m for m in ALL_METHODS if m != "FedSPADE"]
    ref_baselines = ["Analytic-FCL-DP", "FedAGC-DP", "Fed-HistGBT"]
    for group_name, b_list in [("primary9", primary_baselines), ("extra_ref3", ref_baselines)]:
        for ds in DATASETS + ["AVERAGE"]:
            for metric in ["macro_f1", "shifted_f1", "forgetting", "ece", "ps_ece", "aia_f1"]:
                if ds == "AVERAGE":
                    sp_vals = df[df["method"] == "FedSPADE"].groupby("seed")[metric].mean().loc[MAIN_SEEDS].to_numpy()
                    base_dict = {
                        b: df[df["method"] == b].groupby("seed")[metric].mean().loc[MAIN_SEEDS].to_numpy()
                        for b in b_list
                    }
                else:
                    sp_vals = df[(df["dataset"] == ds) & (df["method"] == "FedSPADE")].set_index("seed").loc[MAIN_SEEDS, metric].to_numpy()
                    base_dict = {
                        b: df[(df["dataset"] == ds) & (df["method"] == b)].set_index("seed").loc[MAIN_SEEDS, metric].to_numpy()
                        for b in b_list
                    }
                res = holm_bonferroni_paired_tests(sp_vals, base_dict)
                for b, st_b in res.items():
                    sig_rows.append({"group": group_name, "dataset": ds, "metric": metric, "baseline": b, **st_b})
    pd.DataFrame(sig_rows).to_csv(TABLES_DIR / "table_significance_10seed.csv", index=False)

    _save_json(MODELS_DIR / "exp1_main_10seed.json", {
        "records": records,
        "histories": histories,
        "stream_stats": stream_stats,
        "elapsed_s": time.perf_counter() - t0,
    })
    print(f"\n[EXP 1 DONE in {time.perf_counter()-t0:.1f}s] 4-Dataset Macro-Average:")
    avg_disp = df_agg[df_agg["dataset"] == "AVERAGE"][["method", "macro_f1_mean", "macro_f1_std", "shifted_f1_mean", "ece_mean", "ps_ece_mean", "comm_kb_per_event_mean"]]
    print(avg_disp.to_string(index=False))


# =============================================================================
# EXP 2: OPEN-SET / ZERO-DAY DETECTION WITH LOW-FPR OPERATING POINTS (10 SEEDS)
# =============================================================================
def run_exp2_openset(reuse_baselines: bool = False):
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 2: Open-Set / Zero-Day Detection + Low-FPR Operating Points (10 seeds)")
    print("=" * 78)

    records: List[Dict] = []
    os_methods = ALL_METHODS + ["w/o Analytic Calibration & Mahalanobis OOD"]
    unchanged_os = [m for m in ALL_METHODS if m != "FedSPADE"]
    cached_os = {}
    exp2_path = MODELS_DIR / "exp2_openset_10seed.json"
    if reuse_baselines and exp2_path.exists():
        for r in _load_json(exp2_path).get("records", []):
            if r["method"] in unchanged_os:
                cached_os[(r["dataset"], int(r["seed"]), r["method"])] = r
        print(f"  Loaded {len(cached_os)} cached unchanged open-set baseline records for exact reuse.")
    for ds in DATASETS:
        ds_t0 = time.perf_counter()
        holdout = OPENSET_HOLDOUTS[ds]
        for seed in MAIN_SEEDS:
            cfg = ExperimentConfig(dataset=ds, seed=seed, holdout_classes=holdout)
            stream = EventDrivenFederatedStream(cfg)
            steps, diag = stream.generate_event_schedule()
            for m in os_methods:
                key = (ds, seed, m)
                if key in cached_os:
                    records.append(cached_os[key])
                    continue
                s = build_runner(m, cfg, stream).run(steps, diag)["summary"]
                records.append({
                    "dataset": ds,
                    "method": m,
                    "seed": seed,
                    "ood_auroc": s["ood_auroc"],
                    "ood_aupr": s["ood_aupr"],
                    "ood_fpr95": s["ood_fpr95"],
                    "ood_tpr05": s["ood_tpr05"],
                    "ood_tpr10": s["ood_tpr10"],
                    "known_macro_f1": s["macro_f1"],
                })
        sp_auc = np.mean([r["ood_auroc"] for r in records if r["dataset"] == ds and r["method"] == "FedSPADE"])
        sp_t05 = np.mean([r["ood_tpr05"] for r in records if r["dataset"] == ds and r["method"] == "FedSPADE"])
        sp_t10 = np.mean([r["ood_tpr10"] for r in records if r["dataset"] == ds and r["method"] == "FedSPADE"])
        print(f"  [{ds:10s}] Done in {time.perf_counter()-ds_t0:.1f}s | FedSPADE AUROC={sp_auc:.4f} | TPR@5%FPR={sp_t05:.4f} | TPR@10%FPR={sp_t10:.4f}")

    df = pd.DataFrame(records)
    ood_cols = ["ood_auroc", "ood_aupr", "ood_fpr95", "ood_tpr05", "ood_tpr10", "known_macro_f1"]
    agg_rows = []
    for ds in DATASETS:
        for m in os_methods:
            sub = df[(df["dataset"] == ds) & (df["method"] == m)]
            row = {"dataset": ds, "method": m}
            for col in ood_cols:
                vals = sub[col].dropna().to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg_rows.append(row)
    for m in os_methods:
        per_seed = df[df["method"] == m].groupby("seed")[ood_cols].mean()
        row = {"dataset": "AVERAGE", "method": m}
        for col in ood_cols:
            vals = per_seed[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(TABLES_DIR / "table_openset_10seed.csv", index=False)

    sig_rows = []
    baselines = [m for m in ALL_METHODS if m != "FedSPADE"]
    for metric in ["ood_auroc", "ood_tpr05", "ood_tpr10"]:
        for ds in DATASETS + ["AVERAGE"]:
            if ds == "AVERAGE":
                sp_vals = df[df["method"] == "FedSPADE"].groupby("seed")[metric].mean().loc[MAIN_SEEDS].to_numpy()
                bdict = {b: df[df["method"] == b].groupby("seed")[metric].mean().loc[MAIN_SEEDS].to_numpy() for b in baselines}
            else:
                sp_vals = df[(df["dataset"] == ds) & (df["method"] == "FedSPADE")].set_index("seed").loc[MAIN_SEEDS, metric].to_numpy()
                bdict = {b: df[(df["dataset"] == ds) & (df["method"] == b)].set_index("seed").loc[MAIN_SEEDS, metric].to_numpy() for b in baselines}
            res = holm_bonferroni_paired_tests(sp_vals, bdict)
            for b, st_b in res.items():
                sig_rows.append({"dataset": ds, "metric": metric, "baseline": b, **st_b})
    pd.DataFrame(sig_rows).to_csv(TABLES_DIR / "table_openset_significance.csv", index=False)

    _save_json(MODELS_DIR / "exp2_openset_10seed.json", {"records": records, "elapsed_s": time.perf_counter() - t0})
    print(f"\n[EXP 2 DONE in {time.perf_counter()-t0:.1f}s] 4-Dataset Open-Set OOD Average:")
    print(df_agg[df_agg["dataset"] == "AVERAGE"][["method", "ood_auroc_mean", "ood_aupr_mean", "ood_tpr05_mean", "ood_tpr10_mean", "ood_fpr95_mean"]].to_string(index=False))


# =============================================================================
# EXP 3: 10-SEED CONTROLLED COMPONENT ABLATION STUDY (7 VARIANTS)
# =============================================================================
def run_exp3_ablation():
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 3: 10-Seed Component Ablation Study (4 datasets x 7 variants)")
    print("=" * 78)

    records: List[Dict] = []
    for ds in DATASETS:
        ds_t0 = time.perf_counter()
        for seed in MAIN_SEEDS:
            cfg = ExperimentConfig(dataset=ds, seed=seed)
            stream = EventDrivenFederatedStream(cfg)
            steps, diag = stream.generate_event_schedule()
            for v in ABLATION_VARIANTS:
                s = build_runner(v, cfg, stream).run(steps, diag)["summary"]
                records.append(s)
        print(f"  [{ds:10s}] Ablation closed-set 10 seeds done in {time.perf_counter()-ds_t0:.1f}s")

    ood_records: List[Dict] = []
    for ds in DATASETS:
        holdout = OPENSET_HOLDOUTS[ds]
        for seed in MAIN_SEEDS:
            if len(holdout) == 0:
                for v in ABLATION_VARIANTS:
                    m_rec = next(r for r in records if r["dataset"] == ds and r["seed"] == seed and r["method"] == v)
                    ood_records.append({
                        "dataset": ds, "seed": seed, "variant": v,
                        "ood_auroc": m_rec["ood_auroc"],
                        "ood_tpr05": m_rec["ood_tpr05"],
                        "ood_tpr10": m_rec["ood_tpr10"],
                    })
            else:
                cfg_os = ExperimentConfig(dataset=ds, seed=seed, holdout_classes=holdout)
                st_os = EventDrivenFederatedStream(cfg_os)
                steps_os, diag_os = st_os.generate_event_schedule()
                for v in ABLATION_VARIANTS:
                    s_os = build_runner(v, cfg_os, st_os).run(steps_os, diag_os)["summary"]
                    ood_records.append({
                        "dataset": ds, "seed": seed, "variant": v,
                        "ood_auroc": s_os["ood_auroc"],
                        "ood_tpr05": s_os["ood_tpr05"],
                        "ood_tpr10": s_os["ood_tpr10"],
                    })
    df_ood_ab = pd.DataFrame(ood_records)

    df = pd.DataFrame(records)
    ab_metrics = ["macro_f1", "bal_acc", "shifted_f1", "aia_f1", "forgetting", "ece", "ps_ece", "brier"]
    agg_rows = []
    for ds in DATASETS:
        for v in ABLATION_VARIANTS:
            sub = df[(df["dataset"] == ds) & (df["method"] == v)]
            sub_o = df_ood_ab[(df_ood_ab["dataset"] == ds) & (df_ood_ab["variant"] == v)]
            row = {"dataset": ds, "variant": v}
            for col in ab_metrics:
                vals = sub[col].dropna().to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            for ocol in ["ood_auroc", "ood_tpr05", "ood_tpr10"]:
                ovals = sub_o[ocol].dropna().to_numpy(dtype=np.float64)
                row[f"{ocol}_mean"] = float(np.mean(ovals)) if len(ovals) else float("nan")
                row[f"{ocol}_std"] = float(np.std(ovals, ddof=1)) if len(ovals) > 1 else 0.0
            agg_rows.append(row)
    for v in ABLATION_VARIANTS:
        per_seed = df[df["method"] == v].groupby("seed")[ab_metrics].mean()
        per_seed_o = df_ood_ab[df_ood_ab["variant"] == v].groupby("seed")[["ood_auroc", "ood_tpr05", "ood_tpr10"]].mean()
        row = {"dataset": "AVERAGE", "variant": v}
        for col in ab_metrics:
            vals = per_seed[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for ocol in ["ood_auroc", "ood_tpr05", "ood_tpr10"]:
            ovals = per_seed_o[ocol].dropna().to_numpy(dtype=np.float64)
            row[f"{ocol}_mean"] = float(np.mean(ovals)) if len(ovals) else float("nan")
            row[f"{ocol}_std"] = float(np.std(ovals, ddof=1)) if len(ovals) > 1 else 0.0
        agg_rows.append(row)

    ablated = [v for v in ABLATION_VARIANTS if v != "FedSPADE (Full)"]
    sig_ab = {}
    for metric in ["macro_f1", "shifted_f1", "aia_f1", "ece", "ps_ece"]:
        sp_vals = df[df["method"] == "FedSPADE (Full)"].groupby("seed")[metric].mean().loc[MAIN_SEEDS].to_numpy()
        vdict = {v: df[df["method"] == v].groupby("seed")[metric].mean().loc[MAIN_SEEDS].to_numpy() for v in ablated}
        sig_ab[metric] = holm_bonferroni_paired_tests(sp_vals, vdict)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(TABLES_DIR / "table_ablation_10seed.csv", index=False)
    _save_json(MODELS_DIR / "exp3_ablation_10seed.json", {
        "records": records,
        "ood_records": ood_records,
        "significance": sig_ab,
        "elapsed_s": time.perf_counter() - t0,
    })
    print(f"\n[EXP 3 DONE in {time.perf_counter()-t0:.1f}s] 4-Dataset Ablation Average:")
    print(df_agg[df_agg["dataset"] == "AVERAGE"][["variant", "macro_f1_mean", "shifted_f1_mean", "aia_f1_mean", "ece_mean", "ps_ece_mean", "ood_auroc_mean"]].to_string(index=False))


# =============================================================================
# EXP 4: PRIVACY-UTILITY SWEEP & THEOREM 2B WEYL SPECTRAL AUDIT (5 SEEDS)
# =============================================================================
def run_exp4_privacy_weyl():
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 4: Privacy-Utility Sweep & Theorem 2B Weyl Concentration Audit (5 seeds)")
    print("=" * 78)

    epsilons = [1.0, 2.0, 4.0, 8.0, 16.0, float("inf")]
    priv_methods = [
        "FedSPADE",
        "w/o First-Moment & Weyl Shrinkage (PSD Clip Only)",
        "w/o DP Spectral Debiasing & PSD Cone",
        "Analytic-FCL-DP",
    ]
    records = []
    weyl_curves = {ds: {str(e): [] for e in epsilons if not math.isinf(e)} for ds in DATASETS}

    for ds in DATASETS:
        ds_t0 = time.perf_counter()
        for seed in SWEEP_SEEDS:
            base_cfg = ExperimentConfig(dataset=ds, seed=seed)
            stream = EventDrivenFederatedStream(base_cfg)
            steps, diag = stream.generate_event_schedule()
            for eps in epsilons:
                cfg = ExperimentConfig(dataset=ds, seed=seed, epsilon=eps)
                for m in priv_methods:
                    track = (m == "FedSPADE") and (not math.isinf(eps))
                    m_call = "Analytic-FCL" if (m == "Analytic-FCL-DP" and math.isinf(eps)) else m
                    runner = build_runner(m_call, cfg, stream, track_weyl_audit=track)
                    s = runner.run(steps, diag)["summary"]
                    records.append({
                        "dataset": ds,
                        "seed": seed,
                        "epsilon": "inf" if math.isinf(eps) else eps,
                        "method": m,
                        "macro_f1": s["macro_f1"],
                        "bal_acc": s["bal_acc"],
                        "ece": s["ece"],
                        "forgetting": s["forgetting"],
                    })
                    if track and runner.weyl_audit_history:
                        weyl_curves[ds][str(eps)].append(runner.weyl_audit_history)
        print(f"  [{ds:10s}] Privacy sweep + Weyl audit done in {time.perf_counter()-ds_t0:.1f}s")

    _save_json(MODELS_DIR / "exp4_privacy_weyl_5seed.json", {
        "epsilons": ["inf" if math.isinf(e) else e for e in epsilons],
        "records": records,
        "weyl_curves": weyl_curves,
        "elapsed_s": time.perf_counter() - t0,
    })
    df = pd.DataFrame(records)
    print(f"\n[EXP 4 DONE in {time.perf_counter()-t0:.1f}s] 4-Dataset Privacy Sweep Macro-F1:")
    print(df.pivot_table(index="epsilon", columns="method", values="macro_f1", aggfunc="mean").round(4))


# =============================================================================
# EXP 5: EXTREME STALENESS STRESS & HYPERPARAMETER SENSITIVITY
# =============================================================================
def run_exp5_staleness_and_sensitivity(reuse_baselines: bool = False):
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 5A: Extreme Staleness Stress (latency_ratio 1x -> 12x, 5 seeds)")
    print("=" * 78)

    ratios = [1.0, 3.0, 6.0, 12.0]
    stress_datasets = ["edgeiiot", "sensorless"]
    stress_methods = ["FedSPADE", "Analytic-FCL", "C2-AFCL", "FedAGC", "Bregman-OFCL", "FedProTIP"]

    cached_stress = {}
    exp5_path = MODELS_DIR / "exp5_staleness_sensitivity.json"
    if reuse_baselines and exp5_path.exists():
        old5 = _load_json(exp5_path)
        for r in old5.get("stress_records", []):
            if r["method"] != "FedSPADE":
                cached_stress[(r["dataset"], float(r["latency_ratio"]), int(r["seed"]), r["method"])] = r
        print(f"  Loaded {len(cached_stress)} cached staleness baseline records.")

    stress_records = []
    for ds in stress_datasets:
        for ratio in ratios:
            for seed in SWEEP_SEEDS:
                cfg = ExperimentConfig(dataset=ds, seed=seed, latency_ratio=ratio)
                stream = EventDrivenFederatedStream(cfg)
                steps, diag = stream.generate_event_schedule()
                for m in stress_methods:
                    ckey = (ds, float(ratio), seed, m)
                    if ckey in cached_stress:
                        stress_records.append(cached_stress[ckey])
                        continue
                    s = build_runner(m, cfg, stream).run(steps, diag)["summary"]
                    stress_records.append({
                        "dataset": ds,
                        "latency_ratio": ratio,
                        "seed": seed,
                        "method": m,
                        "staleness_mean": diag["staleness_mean"],
                        "staleness_max": diag["staleness_max"],
                        "staleness_p90": diag["staleness_p90"],
                        "macro_f1": s["macro_f1"],
                        "forgetting": s["forgetting"],
                        "ece": s["ece"],
                    })
            sp_f1 = np.mean([r["macro_f1"] for r in stress_records if r["dataset"] == ds and r["latency_ratio"] == ratio and r["method"] == "FedSPADE"])
            m_tau = np.mean([r["staleness_mean"] for r in stress_records if r["dataset"] == ds and r["latency_ratio"] == ratio and r["method"] == "FedSPADE"])
            max_tau = np.max([r["staleness_max"] for r in stress_records if r["dataset"] == ds and r["latency_ratio"] == ratio and r["method"] == "FedSPADE"])
            print(f"  [{ds:10s} | ratio={ratio:4.1f}x | mean_tau={m_tau:.2f}, max_tau={max_tau}] FedSPADE F1={sp_f1:.4f}")

    print("\n" + "=" * 78)
    print("EXP 5B: Hyperparameter Sensitivity Heatmap (d_r x beta_cb, 3 seeds x 4 datasets)")
    print("=" * 78)

    dr_grid = [128, 192, 288, 384, 512]
    beta_grid = [0.0, 0.25, 0.45, 0.58, 0.80, 0.98, 1.0]
    sens_records = []

    for ds in DATASETS:
        ds_t0 = time.perf_counter()
        for seed in GRID_SEEDS:
            base_cfg = ExperimentConfig(dataset=ds, seed=seed)
            stream = EventDrivenFederatedStream(base_cfg)
            steps, diag = stream.generate_event_schedule()
            for dr in dr_grid:
                for bcb in beta_grid:
                    cfg = ExperimentConfig(dataset=ds, seed=seed, rff_dim=dr, beta_cb=bcb)
                    s = build_runner("FedSPADE", cfg, stream).run(steps, diag)["summary"]
                    sens_records.append({
                        "dataset": ds,
                        "seed": seed,
                        "rff_dim": dr,
                        "beta_cb": bcb,
                        "macro_f1": s["macro_f1"],
                        "ece": s["ece"],
                        "forgetting": s["forgetting"],
                        "comm_kb_per_event": s["comm_kb_per_event"],
                    })
        print(f"  [{ds:10s}] 30-cell sensitivity grid (3 seeds) done in {time.perf_counter()-ds_t0:.1f}s")

    _save_json(MODELS_DIR / "exp5_staleness_sensitivity.json", {
        "stress_records": stress_records,
        "sens_records": sens_records,
        "dr_grid": dr_grid,
        "beta_grid": beta_grid,
        "elapsed_s": time.perf_counter() - t0,
    })
    print(f"[EXP 5 DONE in {time.perf_counter()-t0:.1f}s]")


# =============================================================================
# EXP 6: QUALITATIVE & SYSTEM DIAGNOSTIC ARTIFACTS (FIG 3)
# =============================================================================
def run_exp6_qualitative():
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 6: Qualitative Event Timeline & Spectral-Mahalanobis Embedding Diagnostics")
    print("=" * 78)

    cfg_tl = ExperimentConfig(dataset="edgeiiot", seed=2026)
    st_tl = EventDrivenFederatedStream(cfg_tl)
    steps_tl, diag_tl = st_tl.generate_event_schedule()

    cfg_os = ExperimentConfig(dataset="edgeiiot", seed=2026, holdout_classes=OPENSET_HOLDOUTS["edgeiiot"])
    st_os = EventDrivenFederatedStream(cfg_os)
    steps_os, diag_os = st_os.generate_event_schedule()
    runner_os = build_runner("FedSPADE", cfg_os, st_os)
    runner_os.run(steps_os, diag_os)

    diag_id = runner_os.extract_spectral_diagnostics(runner_os.X_te_t)
    diag_ood = runner_os.extract_spectral_diagnostics(runner_os.X_ood_t)

    cfg_nsl = ExperimentConfig(dataset="nslkdd", seed=2026)
    st_nsl = EventDrivenFederatedStream(cfg_nsl)
    steps_nsl, diag_nsl = st_nsl.generate_event_schedule()
    runner_nsl = build_runner("FedSPADE", cfg_nsl, st_nsl)
    runner_nsl.run(steps_nsl, diag_nsl)
    nsl_diag = runner_nsl.extract_spectral_diagnostics(runner_nsl.X_te_t)

    np.savez_compressed(
        MODELS_DIR / "exp6_qualitative_embeddings.npz",
        edge_id_u=diag_id["u"],
        edge_id_logits=diag_id["logits"],
        edge_id_y=st_os.y_test_known,
        edge_id_maha=diag_id["maha_d2"],
        edge_id_ood=diag_id["ood_score"],
        edge_ood_u=diag_ood["u"],
        edge_ood_logits=diag_ood["logits"],
        edge_ood_maha=diag_ood["maha_d2"],
        edge_ood_ood=diag_ood["ood_score"],
        nsl_u=nsl_diag["u"],
        nsl_logits=nsl_diag["logits"],
        nsl_y=st_nsl.y_test_known,
        nsl_unseen_mask=st_nsl.nsl_unseen_mask,
        nsl_maha=nsl_diag["maha_d2"],
        nsl_ood=nsl_diag["ood_score"],
    )
    _save_json(MODELS_DIR / "exp6_qualitative_timeline.json", {
        "edgeiiot_timeline": diag_tl,
        "edgeiiot_class_names": st_tl.meta["class_names"],
        "edgeiiot_os_known_names": [st_os.meta["class_names"][c] for c in st_os.known_classes],
        "edgeiiot_os_holdout_ids": OPENSET_HOLDOUTS["edgeiiot"],
        "nslkdd_class_names": st_nsl.meta["class_names"],
    })
    print(f"[EXP 6 DONE in {time.perf_counter()-t0:.1f}s]")


# =============================================================================
# EXP 7: REALISTIC NATURAL NON-IID CONTINUOUS DRIFT VALIDATION (5 SEEDS)
# =============================================================================
def run_exp7_natural_drift(reuse_baselines: bool = False):
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("EXP 7: Natural Non-IID Continuous Drift Protocol (Dirichlet 0.25, 0 affine shift)")
    print("=" * 78)

    nat_methods = [
        "FedSPADE",
        "FedSPADE (non-DP)",
        "Analytic-FCL",
        "Analytic-FCL-DP",
        "Fed-HistGBT",
        "FedAGC",
        "FedAGC-DP",
        "C2-AFCL",
        "Bregman-OFCL",
        "FedProTIP",
    ]
    cached_nat = {}
    exp7_path = MODELS_DIR / "exp7_natural_drift_5seed.json"
    if reuse_baselines and exp7_path.exists():
        for r in _load_json(exp7_path).get("records", []):
            if not r["method"].startswith("FedSPADE"):
                cached_nat[(r["dataset"], int(r["seed"]), r["method"])] = r
        print(f"  Loaded {len(cached_nat)} cached unchanged natural-drift baseline records for exact reuse.")
    records: List[Dict] = []
    for ds in DATASETS:
        ds_t0 = time.perf_counter()
        for seed in SWEEP_SEEDS:
            cfg = ExperimentConfig(dataset=ds, seed=seed, stream_mode="natural_drift")
            stream = EventDrivenFederatedStream(cfg)
            steps, diag = stream.generate_event_schedule()
            for m in nat_methods:
                key = (ds, seed, m)
                if key in cached_nat:
                    records.append(cached_nat[key])
                    continue
                s = build_runner(m, cfg, stream).run(steps, diag)["summary"]
                records.append({
                    "dataset": ds,
                    "seed": seed,
                    "method": m,
                    "macro_f1": s["macro_f1"],
                    "bal_acc": s["bal_acc"],
                    "auroc": s["auroc"],
                    "ece": s["ece"],
                    "ps_ece": s["ps_ece"],
                    "forgetting": s["forgetting"],
                    "aia_f1": s["aia_f1"],
                })
        sp_f1 = np.mean([r["macro_f1"] for r in records if r["dataset"] == ds and r["method"] == "FedSPADE"])
        af_f1 = np.mean([r["macro_f1"] for r in records if r["dataset"] == ds and r["method"] == "Analytic-FCL"])
        gbt_f1 = np.mean([r["macro_f1"] for r in records if r["dataset"] == ds and r["method"] == "Fed-HistGBT"])
        print(f"  [{ds:10s}] Done in {time.perf_counter()-ds_t0:.1f}s | FedSPADE={sp_f1:.4f} | Analytic-FCL={af_f1:.4f} | Fed-HistGBT={gbt_f1:.4f}")

    df = pd.DataFrame(records)
    cols = ["macro_f1", "bal_acc", "auroc", "ece", "ps_ece", "forgetting", "aia_f1"]
    agg_rows = []
    for ds in DATASETS:
        for m in nat_methods:
            sub = df[(df["dataset"] == ds) & (df["method"] == m)]
            row = {"dataset": ds, "method": m}
            for col in cols:
                vals = sub[col].dropna().to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg_rows.append(row)
    for m in nat_methods:
        per_seed = df[df["method"] == m].groupby("seed")[cols].mean()
        row = {"dataset": "AVERAGE", "method": m}
        for col in cols:
            vals = per_seed[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(TABLES_DIR / "table_natural_drift_5seed.csv", index=False)
    _save_json(MODELS_DIR / "exp7_natural_drift_5seed.json", {
        "records": records,
        "elapsed_s": time.perf_counter() - t0,
    })
    print(f"\n[EXP 7 DONE in {time.perf_counter()-t0:.1f}s] Natural-Drift 4-Dataset Average:")
    print(df_agg[df_agg["dataset"] == "AVERAGE"][["method", "macro_f1_mean", "macro_f1_std", "bal_acc_mean", "ece_mean", "aia_f1_mean"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="all | exp1 | exp2 | exp3 | exp4 | exp5 | exp6 | exp7 (comma-separated allowed)",
    )
    parser.add_argument(
        "--reuse-baselines",
        action="store_true",
        help="Reuse unchanged non-DP 2025-2026 baseline records in exp1/exp5a if cached.",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.only == "all":
        targets = ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7"]
    else:
        targets = [t.strip() for t in args.only.split(",") if t.strip()]

    if "exp1" in targets:
        run_exp1_main(reuse_baselines=args.reuse_baselines)
    if "exp2" in targets:
        run_exp2_openset(reuse_baselines=args.reuse_baselines)
    if "exp3" in targets:
        run_exp3_ablation()
    if "exp4" in targets:
        run_exp4_privacy_weyl()
    if "exp5" in targets:
        run_exp5_staleness_and_sensitivity(reuse_baselines=args.reuse_baselines)
    if "exp6" in targets:
        run_exp6_qualitative()
    if "exp7" in targets:
        run_exp7_natural_drift(reuse_baselines=args.reuse_baselines)
    print(f"\nALL REQUESTED EXPERIMENTS COMPLETED IN {(time.perf_counter() - t_all) / 60.0:.2f} MINUTES.")


if __name__ == "__main__":
    main()
