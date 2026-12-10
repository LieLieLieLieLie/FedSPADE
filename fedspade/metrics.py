"""
Comprehensive evaluation metrics for FedSPADE:
- Predictive: Macro-F1, Balanced Accuracy, Accuracy, Macro-AUROC
- Shifted-Client Generalization: Shifted Macro-F1, Cross-Client Dispersion
- Acquisition-Aligned Continual Retention: Forgetting, BWT, Average Incremental Macro-F1 (AIA-F1)
- Probabilistic Calibration: Standard ECE, Brier, NLL + Prevalence-Shift ECE (psECE) & Brier
- Open-Set / Zero-Day Security: OOD-AUROC, OOD-AUPR, FPR@95%TPR, TPR@5%FPR, TPR@10%FPR
- Statistical Significance: Paired Wilcoxon signed-rank & paired t-test with Holm-Bonferroni correction
"""
from typing import Dict, List, Optional
import numpy as np
from scipy.stats import wilcoxon, ttest_rel
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_brier(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    onehot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def evaluate_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    num_classes: int,
    compute_auroc: bool = True,
) -> Dict[str, float]:
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    acc = float(accuracy_score(y_true, preds))
    ece = compute_ece(probs, y_true)
    brier = compute_brier(probs, y_true, num_classes)
    nll = compute_nll(probs, y_true)

    auroc = float("nan")
    if compute_auroc:
        present = np.unique(y_true)
        if len(present) == num_classes:
            try:
                auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
            except Exception:
                auroc = float("nan")
        else:
            aucs = []
            for c in present:
                y_bin = (y_true == c).astype(int)
                if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                    aucs.append(roc_auc_score(y_bin, probs[:, c]))
            auroc = float(np.mean(aucs)) if aucs else float("nan")

    per_class_recall = {}
    for c in range(num_classes):
        m = (y_true == c)
        per_class_recall[c] = float((preds[m] == c).mean()) if m.sum() > 0 else float("nan")

    return {
        "macro_f1": macro_f1,
        "bal_acc": bal_acc,
        "acc": acc,
        "auroc": auroc,
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "per_class_recall": per_class_recall,
    }


def compute_continual_metrics(
    eval_history: List[Dict],
    class_first_seen_step: Dict[int, Optional[int]],
    num_classes: int,
) -> Dict[str, float]:
    """
    Acquisition-aligned continual retention metrics:
      For each class c acquired at step t_c:
        - First evaluation step e_c >= t_c gives R_c^{e_c}
        - Final evaluation gives R_c^T
        - Forgetting F_c = max_{e >= e_c} R_c^e - R_c^T
        - BWT_c = R_c^T - R_c^{e_c}
      AIA-F1 averages Macro-F1 evaluated strictly over the seen class subset S_t
      across all evaluation checkpoints t in {5, 10, ..., T}.
    """
    forgetting_vals, bwt_vals = [], []
    for c in range(num_classes):
        t_c = class_first_seen_step.get(c, None)
        if t_c is None:
            continue
        post_recalls = [
            rec["per_class_recall"][c]
            for rec in eval_history
            if rec["step"] >= t_c and not np.isnan(rec["per_class_recall"][c])
        ]
        if len(post_recalls) >= 2:
            r_first = post_recalls[0]
            r_final = post_recalls[-1]
            r_max = max(post_recalls)
            forgetting_vals.append(max(0.0, r_max - r_final))
            bwt_vals.append(r_final - r_first)

    aia_vals = [rec["macro_f1_seen"] for rec in eval_history if "macro_f1_seen" in rec]

    return {
        "forgetting": float(np.mean(forgetting_vals)) if forgetting_vals else 0.0,
        "bwt": float(np.mean(bwt_vals)) if bwt_vals else 0.0,
        "aia_f1": float(np.mean(aia_vals)) if aia_vals else 0.0,
    }


def evaluate_ood(scores_id: np.ndarray, scores_ood: np.ndarray) -> Dict[str, float]:
    """
    Evaluate Open-Set / Zero-Day Unknown-Attack detection (higher score = OOD),
    including operational low-FPR SOC detection rates (TPR@5%FPR, TPR@10%FPR).
    """
    y = np.concatenate([np.zeros(len(scores_id), dtype=int), np.ones(len(scores_ood), dtype=int)])
    s = np.concatenate([scores_id, scores_ood]).astype(np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    auroc = float(roc_auc_score(y, s))
    aupr = float(average_precision_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    idx95 = np.searchsorted(tpr, 0.95)
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    idx05 = max(0, int(np.searchsorted(fpr, 0.05, side="right")) - 1)
    idx10 = max(0, int(np.searchsorted(fpr, 0.10, side="right")) - 1)
    tpr05 = float(tpr[min(idx05, len(tpr) - 1)])
    tpr10 = float(tpr[min(idx10, len(tpr) - 1)])
    return {
        "ood_auroc": auroc,
        "ood_aupr": aupr,
        "ood_fpr95": fpr95,
        "ood_tpr05": tpr05,
        "ood_tpr10": tpr10,
    }


def holm_bonferroni_paired_tests(
    ours_vals: np.ndarray,
    baseline_dict: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Two-sided Wilcoxon signed-rank & paired t-test with Holm-Bonferroni correction."""
    names = list(baseline_dict.keys())
    raw_p_w, raw_p_t, diffs = [], [], []
    for name in names:
        b = np.asarray(baseline_dict[name], dtype=np.float64)
        a = np.asarray(ours_vals, dtype=np.float64)
        d = a - b
        diffs.append(float(np.mean(d)))
        if np.allclose(d, 0.0):
            pw, pt = 1.0, 1.0
        else:
            try:
                pw = float(wilcoxon(a, b, alternative="two-sided").pvalue)
            except Exception:
                pw = 1.0
            try:
                pt = float(ttest_rel(a, b).pvalue)
            except Exception:
                pt = 1.0
        raw_p_w.append(pw)
        raw_p_t.append(pt)

    def _holm(pvals):
        m = len(pvals)
        order = np.argsort(pvals)
        adj = np.empty(m, dtype=np.float64)
        running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, pvals[idx] * (m - rank))
            running = max(running, val)
            adj[idx] = running
        return adj

    adj_w = _holm(raw_p_w)
    adj_t = _holm(raw_p_t)
    out = {}
    for i, name in enumerate(names):
        out[name] = {
            "mean_diff": diffs[i],
            "p_wilcoxon": raw_p_w[i],
            "p_wilcoxon_holm": float(adj_w[i]),
            "p_ttest": raw_p_t[i],
            "p_ttest_holm": float(adj_t[i]),
        }
    return out
