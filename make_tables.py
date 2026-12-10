"""
Automatically formats verified CSV results from `results/tables/` into LaTeX tables
with exact bold-best and underline-second-best highlighting, cross-seed standard deviations,
and Holm-Bonferroni significance markers. Ensures zero transcription errors between GPU
results and `paper.tex`.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TABLES_DIR = BASE_DIR / "results" / "tables"

PRIMARY_METHODS = [
    "Bregman-OFCL", "FedTA", "FedAGC", "Fed-GCC", "MultiFCL",
    "Analytic-FCL", "FedProTIP", "AFCL-CSC", "C2-AFCL", "FedSPADE",
]

EXTRA_REF_METHODS = [
    "Analytic-FCL-DP",
    "FedAGC-DP",
    "Fed-HistGBT",
    "FedSPADE (non-DP)",
]


def _rank_format(values: dict, higher_is_better: bool = True, decimals: int = 3, stds: dict = None, rank_subset=None):
    pool_keys = rank_subset if rank_subset is not None else list(values.keys())
    valid = {k: values[k] for k in pool_keys if k in values and values[k] is not None and not np.isnan(values[k])}
    sorted_keys = sorted(valid.keys(), key=lambda k: round(valid[k], 12), reverse=higher_is_better)
    best = sorted_keys[0] if len(sorted_keys) >= 1 else None
    second = sorted_keys[1] if len(sorted_keys) >= 2 else None
    out = {}
    for k, v in values.items():
        if v is None or np.isnan(v):
            out[k] = "--"
            continue
        s_val = f"{v:.{decimals}f}"
        if stds is not None and k in stds and not np.isnan(stds[k]):
            s_full = f"{s_val}$\\pm${stds[k]:.{decimals}f}"
        else:
            s_full = s_val
        if k == best:
            out[k] = f"\\textbf{{{s_full}}}"
        elif k == second:
            out[k] = f"\\underline{{{s_full}}}"
        else:
            out[k] = s_full
    return out


def generate_all():
    df_main = pd.read_csv(TABLES_DIR / "table_main_10seed.csv")
    df_sig = pd.read_csv(TABLES_DIR / "table_significance_10seed.csv")
    df_os = pd.read_csv(TABLES_DIR / "table_openset_10seed.csv")
    df_ab = pd.read_csv(TABLES_DIR / "table_ablation_10seed.csv")
    df_eff = pd.read_csv(TABLES_DIR / "table_efficiency.csv")
    nat_path = TABLES_DIR / "table_natural_drift_5seed.csv"
    df_nat = pd.read_csv(nat_path) if nat_path.exists() else None

    out_lines = []

    # --- TABLE 2: MAIN 10-SEED BENCHMARK (PRIMARY 10 + 4 DP-MATCHED/TABULAR REFERENCES) ---
    out_lines.append("% === TABLE 2: MAIN 10-SEED BENCHMARK (WITH CROSS-SEED STD & DP/TABULAR REFS) ===")
    cols_t2 = [
        ("edgeiiot", "macro_f1", True, False),
        ("ciciot", "macro_f1", True, False),
        ("nslkdd", "macro_f1", True, False),
        ("sensorless", "macro_f1", True, False),
        ("AVERAGE", "macro_f1", True, True),
        ("AVERAGE", "bal_acc", True, False),
        ("AVERAGE", "auroc", True, False),
        ("AVERAGE", "shifted_f1", True, False),
        ("AVERAGE", "forgetting", False, False),
        ("AVERAGE", "aia_f1", True, False),
    ]
    all_t2_methods = PRIMARY_METHODS + [m for m in EXTRA_REF_METHODS if m in set(df_main["method"])]
    # Rank primary 10 + DP-matched + Fed-HistGBT (exclude non-DP FedSPADE upper ref from ranking!)
    rank_pool = [m for m in all_t2_methods if m != "FedSPADE (non-DP)"]
    fmt_t2 = {}
    for idx_c, (ds, col, hb, with_std) in enumerate(cols_t2):
        sub = df_main[df_main["dataset"] == ds].set_index("method")
        vals = {m: float(sub.loc[m, f"{col}_mean"]) for m in all_t2_methods if m in sub.index}
        stds = {m: float(sub.loc[m, f"{col}_std"]) for m in all_t2_methods if m in sub.index} if with_std else None
        fmt_t2[idx_c] = _rank_format(vals, higher_is_better=hb, decimals=3, stds=stds, rank_subset=rank_pool)

    for m in all_t2_methods:
        star = ""
        if m not in ("FedSPADE", "FedSPADE (non-DP)"):
            sr = df_sig[(df_sig["dataset"] == "AVERAGE") & (df_sig["metric"] == "macro_f1") & (df_sig["baseline"] == m)]
            if len(sr) > 0:
                ph = float(sr.iloc[0]["p_wilcoxon_holm"])
                if ph < 0.05:
                    star = "$^{\\dagger}$"
        m_lbl = f"\\textbf{{FedSPADE (Ours, $\\varepsilon\\!=\\!4$)}}" if m == "FedSPADE" else f"{m}{star}"
        cells = " & ".join(fmt_t2[i][m] for i in range(len(cols_t2)))
        out_lines.append(f"{m_lbl} & {cells} \\\\")

    # Print paired significance summary block for exact auditing
    out_lines.append("\n% === PAIRED SIGNIFICANCE SUMMARY (AVERAGE, 10 SEEDS) ===")
    for metric in ["macro_f1", "aia_f1", "ece", "ps_ece"]:
        sub_s = df_sig[(df_sig["dataset"] == "AVERAGE") & (df_sig["metric"] == metric)]
        for _, r in sub_s.iterrows():
            out_lines.append(
                f"% [{r['group']}] {metric:10s} vs {r['baseline']:16s}: diff={r['mean_diff']:+.4f}, "
                f"p_W_holm={r['p_wilcoxon_holm']:.4f}, p_t={r['p_ttest']:.2e}, p_t_holm={r['p_ttest_holm']:.2e}"
            )

    # --- TABLE 3: OPEN-SET ZERO-DAY DETECTION + LOW-FPR OPERATING POINTS ---
    out_lines.append("\n% === TABLE 3: OPEN-SET ZERO-DAY DETECTION + LOW-FPR OPERATING POINTS ===")
    cols_t3 = [
        ("edgeiiot", "ood_auroc", True, False),
        ("ciciot", "ood_auroc", True, False),
        ("nslkdd", "ood_auroc", True, False),
        ("sensorless", "ood_auroc", True, False),
        ("AVERAGE", "ood_auroc", True, True),
        ("AVERAGE", "ood_aupr", True, False),
        ("AVERAGE", "ood_tpr05", True, False),
        ("AVERAGE", "ood_tpr10", True, False),
        ("AVERAGE", "ood_fpr95", False, False),
    ]
    fmt_t3 = {}
    for idx_c, (ds, col, hb, with_std) in enumerate(cols_t3):
        sub = df_os[df_os["dataset"] == ds].set_index("method")
        vals = {m: float(sub.loc[m, f"{col}_mean"]) for m in PRIMARY_METHODS}
        stds = {m: float(sub.loc[m, f"{col}_std"]) for m in PRIMARY_METHODS} if with_std else None
        fmt_t3[idx_c] = _rank_format(vals, higher_is_better=hb, decimals=3, stds=stds)
    for m in PRIMARY_METHODS:
        m_lbl = f"\\textbf{{FedSPADE (Ours, $\\varepsilon\\!=\\!4$)}}" if m == "FedSPADE" else m
        cells = " & ".join(fmt_t3[i][m] for i in range(len(cols_t3)))
        out_lines.append(f"{m_lbl} & {cells} \\\\")

    # --- TABLE 4: 10-SEED COMPONENT ABLATION (7 VARIANTS) ---
    out_lines.append("\n% === TABLE 4: 10-SEED COMPONENT ABLATION (7 VARIANTS) ===")
    ab_variants = list(df_ab[df_ab["dataset"] == "AVERAGE"]["variant"].tolist())
    sub_ab = df_ab[df_ab["dataset"] == "AVERAGE"].set_index("variant")
    ab_cols = [
        ("macro_f1", True), ("bal_acc", True), ("shifted_f1", True),
        ("aia_f1", True), ("ece", False), ("ps_ece", False), ("ood_tpr05", True),
    ]
    fmt_t4 = {}
    for col, hb in ab_cols:
        vals = {v: float(sub_ab.loc[v, f"{col}_mean"]) for v in ab_variants}
        stds = {v: float(sub_ab.loc[v, f"{col}_std"]) for v in ab_variants}
        fmt_t4[col] = _rank_format(vals, higher_is_better=hb, decimals=3, stds=(None if col == "ood_tpr05" else stds))
    for v in ab_variants:
        v_lbl = f"\\textbf{{{v}}}" if v == "FedSPADE (Full)" else v.replace("&", "\\&")
        cells = " & ".join(fmt_t4[c][v] for c, _ in ab_cols)
        out_lines.append(f"{v_lbl} & {cells} \\\\")

    # --- TABLE 5: NATURAL NON-IID CONTINUOUS DRIFT VALIDATION (5 SEEDS, FCL/AFCL SUITE) ---
    if df_nat is not None:
        out_lines.append("\n% === TABLE 5: NATURAL NON-IID CONTINUOUS DRIFT VALIDATION (5 SEEDS) ===")
        nat_methods = [m for m in df_nat[df_nat["dataset"] == "AVERAGE"]["method"].tolist() if m != "Fed-HistGBT"]
        rank_nat = [m for m in nat_methods if m != "FedSPADE (non-DP)"]
        cols_nat = [
            ("edgeiiot", "macro_f1", True, False),
            ("ciciot", "macro_f1", True, False),
            ("nslkdd", "macro_f1", True, False),
            ("sensorless", "macro_f1", True, False),
            ("AVERAGE", "macro_f1", True, True),
            ("AVERAGE", "bal_acc", True, False),
            ("AVERAGE", "aia_f1", True, False),
        ]
        fmt_nat = {}
        for idx_c, (ds, col, hb, with_std) in enumerate(cols_nat):
            sub = df_nat[df_nat["dataset"] == ds].set_index("method")
            vals = {m: float(sub.loc[m, f"{col}_mean"]) for m in nat_methods}
            stds = {m: float(sub.loc[m, f"{col}_std"]) for m in nat_methods} if with_std else None
            fmt_nat[idx_c] = _rank_format(vals, higher_is_better=hb, decimals=3, stds=stds, rank_subset=rank_nat)
        for m in nat_methods:
            m_lbl = f"\\textbf{{FedSPADE (Ours, $\\varepsilon\\!=\\!4$)}}" if m == "FedSPADE" else m
            cells = " & ".join(fmt_nat[i][m] for i in range(len(cols_nat)))
            out_lines.append(f"{m_lbl} & {cells} \\\\")

    # --- TABLE 6: SYSTEMS EFFICIENCY ---
    out_lines.append("\n% === TABLE 6: SYSTEMS EFFICIENCY (4-DATASET AVG) ===")
    sub_eff = df_eff[df_eff["dataset"] == "AVERAGE"].set_index("method")
    eff_cols = [
        ("comm_kb_per_event_mean", False, 1),
        ("comm_total_mb_mean", False, 2),
        ("aux_mem_kb_mean", False, 1),
        ("runtime_s_mean", False, 2),
    ]
    fmt_eff = {}
    for col, hb, dec in eff_cols:
        vals = {m: float(sub_eff.loc[m, col]) for m in PRIMARY_METHODS}
        fmt_eff[col] = _rank_format(vals, higher_is_better=hb, decimals=dec)
    for m in PRIMARY_METHODS:
        m_lbl = f"\\textbf{{{m} (Ours)}}" if m == "FedSPADE" else m
        cells = " & ".join(fmt_eff[c][m] for c, _, _ in eff_cols)
        out_lines.append(f"{m_lbl} & {cells} \\\\")

    out_path = TABLES_DIR / "formatted_latex_tables.tex"
    out_path.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"Wrote verified LaTeX table snippets to {out_path}")


if __name__ == "__main__":
    generate_all()
