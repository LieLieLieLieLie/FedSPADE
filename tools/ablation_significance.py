"""Paired Wilcoxon tests between FedSPADE (Full) and each ablation variant.

Reads ``results/models/exp3_ablation_10seed.json`` and reports, for every
variant and metric, the mean Full-minus-variant difference over seeds and the
two-sided Wilcoxon p-value (uncorrected).

Usage (from the ``code`` directory):
    python tools/ablation_significance.py
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parent.parent / "results" / "models" / "exp3_ablation_10seed.json"
METRICS = ["macro_f1", "bal_acc", "shifted_f1", "aia_f1", "ece", "ps_ece", "ood_auroc", "ood_tpr05"]
FULL = "FedSPADE (Full)"


def main():
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    df = pd.DataFrame(data["records"] if "records" in data else data["closed_records"])
    key = "method" if "method" in df else "variant"
    full = df[df[key] == FULL]
    for variant in [v for v in df[key].unique() if v != FULL]:
        sub = df[df[key] == variant]
        for met in [m for m in METRICS if m in df]:
            a = full.groupby("seed")[met].mean().dropna()
            b = sub.groupby("seed")[met].mean().reindex(a.index).dropna()
            a = a.loc[b.index]
            if len(b) < 5:
                continue
            diff = (a - b).mean()
            p = wilcoxon(a.values, b.values).pvalue if (a != b).any() else 1.0
            print(f"{variant:55s} {met:10s} full-variant={diff:+.4f} p={p:.3f}")


if __name__ == "__main__":
    main()
