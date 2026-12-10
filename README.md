# FedSPADE

Official reproducibility code for the manuscript:

> **FedSPADE: Differentially private spectral-precision debiasing for asynchronous continual intrusion and fault detection in industrial edge systems**  
> Yangzhi Lin, Zilong Yin\*, and Yongshu Li  
> *Submitted to Advanced Engineering Informatics (Elsevier)*

---

## Notice for *Advanced Engineering Informatics* Reviewers and Readers

This repository contains the complete, self-contained implementation of **FedSPADE**, all nine published 2025–2026 federated continual learning (FCL/AFCL) baselines, two DP-matched baselines (`Analytic-FCL-DP`, `FedAGC-DP`), a federated gradient-boosted tree reference (`Fed-HistGBT`), and all scripts required to reproduce **Tables 2–6** and **Figures 3–8** of the manuscript.

To streamline peer review and verification:
- **Preprocessed leak-free benchmarks** (`data/processed/*.npz`, exact-feature-group-disjoint splits) are included directly so reviewers can run the full GPU suite immediately without manually downloading >400 MB of raw CSVs.
- **Exact 10-seed raw experimental records** (`results/models/exp*.json`) and verified tables/figures (`results/tables/`, `results/figures/`) are included so reviewers can independently audit statistical tests (`Holm–Bonferroni` Wilcoxon and paired $t$-tests) or regenerate tables and figures in seconds.
- **Formal DP verification** (`tools/audit_privacy.py`) independently audits the per-record participation cap ($R=4$), zero-leakage full-slot schema, and end-to-end stream-level $(\varepsilon=4.0, \delta=10^{-5})$-GDP budget.

---

## Method Overview

**FedSPADE** (*Federated Spectral-Precision Asynchronous Debiasing for Edge systems*) solves task-free asynchronous federated continual learning under strict **stream-level record $(\varepsilon,\delta)$-DP** without raw replay buffers or synchronization barriers:

1. **Stage 1 — Block-Diagonal Multi-Resolution Tabular Spectral Bank (MR-TSB, $d_r=288$):** Record-local coarse unit scaling $\operatorname{arcsinh}(x_j/s_j)$ followed by a fixed, data-independent $M=5$ block-diagonal hypersphere map combining a dual-scale $\tanh$ direct channel, two periodic Fourier sub-blocks, and two multi-scale global RFF sub-blocks with exact per-block norms $\|u_m\|_2 = \tilde{w}_m$ ($\sum_{m=1}^5 \tilde{w}_m^2 = 1$).
2. **Stage 2 — Fixed-Dimension Full-Slot Block-Diagonal Shared-Gram GDP Capsule (Theorem 1):** Uploads one block-diagonal shared Gram matrix ($c_{\mathrm{blk}} = \sqrt{\sum_m \tilde{w}_m^4} \approx 0.495$ Frobenius sensitivity) alongside unclamped full-schema sums and counts over all $C$ classes at **`25.7 KB/event`** (`5.8×` smaller than `Analytic-FCL`), concealing class support with per-capsule GDP parameter $\mu_e = \mu_{\mathrm{tot}}/\sqrt{R}$ ($R=4$).
3. **Stage 3 — Order-Invariant Per-Block Debiasing & Trace-Debiased Whitened-Cosine Solve (Theorems 2–3):** Commutative monoid accumulation (exact order and staleness invariance), pure server-side DP post-processing active-class discovery, per-block first-moment bias cancellation + Weyl spectral shrinkage + PSD projection, Spectral Wiener–James–Stein denoising, and trace-debiased unit-normalized whitened-cosine precision solving with light prior logit adjustment.
4. **Stage 4 — Calibrated Inference & Tri-Modal Zero-Day Scoring (Theorem 4):** Analytical cardinality temperature scaling with entropy-damped label-shift EM and Tri-Modal block-normalized anisotropic trace-debiased Mahalanobis–Free Energy open-set scoring.

---

## Repository Structure

```text
.
├── fedspade/
│   ├── config.py             # Dataset paths, hyperparameters, method registry, visualization palette
│   ├── models.py             # Block-diagonal MR-TSB (M=5) and shared ResTabularNet backbone
│   ├── privacy_math.py       # Exact GDP calibration, Weyl PSD shrinkage, Wiener-JS, trace debiasing, damped EM
│   ├── stream_engine.py      # Continuous-time priority-queue asynchronous stream with per-record cap R=4
│   ├── methods.py            # FedSPADE (Full + 6 ablations) and all 13 baseline/reference runners
│   └── metrics.py            # Macro-F1, BalAcc, AUROC, AIA-F1, Forgetting, ECE/psECE, OOD, Holm-Bonferroni
├── prepare_datasets.py       # Raw CSV -> leak-free group-disjoint data/processed/*.npz
├── run_experiments.py        # Full GPU campaign for Experiments 1–7
├── make_tables.py            # Generates verified LaTeX rows (results/tables/formatted_latex_tables.tex)
├── make_figures.py           # Generates publication PDFs for Figs. 3–7 (results/figures/)
├── tools/
│   ├── audit_privacy.py      # Audits per-record participation cap R=4 and exact stream-level (eps, delta)-DP
│   ├── ablation_significance.py
│   └── tune_dev.py           # Disjoint development-seed (2016–2018) hyperparameter selection
├── data/processed/           # Leak-free preprocessed benchmarks (*.npz)
├── results/
│   ├── models/               # Saved 10-seed / 5-seed experimental JSON records
│   ├── tables/               # CSV summaries and formatted_latex_tables.tex
│   └── figures/              # Generated PDF figures (Figs. 3–7)
├── requirements.txt
└── LICENSE
```

---

## Environment Setup

Tested on **Python 3.9**, **PyTorch 2.0.0**, and **CUDA 11.8** (NVIDIA GeForce RTX 4080 GPU):

```bash
conda create -n fedspade python=3.9 -y
conda activate fedspade
pip install -r requirements.txt
```

---

## Quick Verification & Full Reproduction

### 1. Audit Privacy Contract (~2 seconds)
Independently verifies that every training record enters at most $R=4$ windows (at most once per window) and confirms exact stream-level $(\varepsilon=4.0, \delta=10^{-5})$-GDP calibration:
```bash
python tools/audit_privacy.py
```

### 2. Regenerate Manuscript Tables & Figures from Saved Records (~10 seconds)
```bash
python make_tables.py                 # -> results/tables/formatted_latex_tables.tex
python run_experiments.py --only exp6 # -> regenerates qualitative embeddings (~2s)
python make_figures.py                # -> results/figures/fig3..fig8.pdf
```

### 3. Re-Run Full GPU Experimental Campaign (Experiments 1–7)
```bash
# Full from-scratch reproduction of FedSPADE + all baselines (~25–35 min on RTX 4080):
python run_experiments.py --only all

# Fast re-run of FedSPADE & ablations reusing cached unchanged baseline records (~12 min):
python run_experiments.py --only all --reuse-baselines

# Run a specific subset of experiments (exp1..exp7):
python run_experiments.py --only exp1,exp3,exp7 --reuse-baselines
```

| Experiment | Manuscript Target | Protocol & Seeds |
|---|---|---|
| `exp1` | Table 2, Table 6, Figs. 4–5 | Staggered-wave benchmark, 4 datasets × 14 methods × 10 seeds (`2026–2035`) |
| `exp2` | Table 3 | Open-set / zero-day detection, 4 datasets × 10 methods × 10 seeds (`2026–2035`) |
| `exp3` | Table 4 | Equal-dimension ($d_r=288$) 7-variant component ablation × 10 seeds (`2026–2035`) |
| `exp4` | Fig. 7(a) | Privacy–utility sweep ($\varepsilon \in \{1, 2, 4, 8, 16, \infty\}$) & Theorem 2B Weyl audit × 5 seeds (`2026–2030`) |
| `exp5` | Fig. 7(b), Fig. 8 | Staleness stress ($1\times\to 12\times$, 5 seeds) & $(d_r \times \beta_{\mathrm{cb}})$ sensitivity grid (3 seeds) |
| `exp6` | Fig. 3 | Asynchronous arrival timeline & spectral-Mahalanobis t-SNE diagnostics |
| `exp7` | Table 5 | Natural non-IID continuous drift ($\mathrm{Dirichlet}(0.25)$, zero affine shift) × 5 seeds (`2026–2030`) |
| `exp8` | Fig. 6 | 10-seed NSL-KDD per-class F1 breakdown & 11-class Sensorless-Drive motor-fault confusion matrix |

---

## Verified Main Results Summary ($\varepsilon=4.0, \delta=10^{-5}, R=4$)

| Benchmark / Metric | FedSPADE (Ours, $\varepsilon=4$) | Best Non-DP FCL Baseline | Best DP-Matched Baseline |
|---|---:|---:|---:|
| **Table 2 — 4-Dataset Avg Macro-F1** | **0.656 ± 0.013** | 0.570 (FedAGC) / 0.583 (Fed-HistGBT) | 0.243 (FedAGC-DP) |
| **Table 2 — Edge-IIoT / CICIoT23 / Sensorless** | **0.654 / 0.686 / 0.702** | 0.588 / 0.569 / 0.680 | 0.263 / 0.193 / 0.139 |
| **Table 2 — BalAcc / Shifted-F1 / AIA-F1** | **0.668 / 0.628 / 0.673** | 0.621 / 0.567 / 0.659 | 0.322 / 0.240 / 0.346 |
| **Fig. 5 — Global ECE / psECE ($\downarrow$)** | **0.084 / 0.131** | 0.127 / 0.173 | 0.211 / 0.289 |
| **Table 3 — Open-Set OOD-AUROC / TPR@5%FPR** | **0.799 ± 0.007 / 41.2%** | 0.721 / 27.7% (FedProTIP) | — |
| **Table 4 — 7-Column Controlled Ablation** | **7/7 #1 (Full)** | — | — |
| **Table 5 — Natural-Drift Avg Macro-F1 / Sensorless** | **0.658 ± 0.008 / 0.714** | 0.562 / 0.663 | 0.260 / 0.147 |
| **Table 6 — Comm./Event / Server Memory ($\downarrow$)** | **25.7 KB / 51.5 KB** | 149.6 KB / 586.5 KB (Analytic-FCL) | 149.6 KB / 586.5 KB |

---

## Rebuilding Preprocessed Datasets from Raw Sources (Optional)

All four benchmarks are publicly available from their original repositories:
1. **Edge-IIoTset** (Ferrag et al., 2022) $\to$ `data/EdgeIIoTset/df_FL_Edge-IIoTset_6_classes.csv`
2. **CICIoT2023** (Neto et al., 2023) $\to$ `data/CICIoT2023/df_FL_CICIoT2023_6_classes.csv`
3. **NSL-KDD** (Tavallaee et al., 2009) $\to$ automatically downloaded by `prepare_datasets.py` into `data/NSL_KDD/`
4. **Sensorless Drive Diagnosis** (UCI ML Repository) $\to$ `data/Sensorless/Sensorless_drive_diagnosis.csv`

Once staged, run:
```bash
python prepare_datasets.py
```

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{lin2026fedspade,
  title={FedSPADE: Differentially private spectral-precision debiasing for asynchronous continual intrusion and fault detection in industrial edge systems},
  author={Lin, Yangzhi and Yin, Zilong and Li, Yongshu},
  journal={Advanced Engineering Informatics},
  year={2026},
  note={Under review}
}
```
