"""
Central configuration for FedSPADE experiments (2025-2026 9-baseline suite
+ DP-matched and tabular IDS/fault reference benchmarks).
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

for _d in (MODELS_DIR, TABLES_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASETS = ["edgeiiot", "ciciot", "nslkdd", "sensorless"]

DATASET_DISPLAY = {
    "edgeiiot": "Edge-IIoTset",
    "ciciot": "CICIoT2023",
    "nslkdd": "NSL-KDD",
    "sensorless": "Sensorless-Drive",
}

# Open-set zero-day holdout class indices per dataset (NSL-KDD uses authentic 3,750 unseen KDDTest+ subtypes!)
OPENSET_HOLDOUTS: Dict[str, List[int]] = {
    "edgeiiot": [3, 4],     # Hold out Injection & MITM/Malware as unseen zero-day families
    "ciciot": [4],          # Hold out Spoofing as unseen zero-day family
    "nslkdd": [],           # Uses authentic 3,750 unseen zero-day attack subtype flows in KDDTest+
    "sensorless": [9, 10],  # Hold out Fault-10 & Fault-11 as unseen industrial fault modes
}

# Primary 10 methods: FedSPADE (formal DP) + 9 formally published 2025-2026 frontier FCL/AFCL baselines
ALL_METHODS = [
    "FedSPADE",
    "Analytic-FCL",
    "C2-AFCL",
    "MultiFCL",
    "Bregman-OFCL",
    "FedTA",
    "FedAGC",
    "Fed-GCC",
    "AFCL-CSC",
    "FedProTIP",
]

# Additional reference comparisons (DP-matched baselines, tabular GBDT reference, non-DP FedSPADE)
EXTRA_REFERENCE_METHODS = [
    "Analytic-FCL-DP",
    "FedAGC-DP",
    "Fed-HistGBT",
    "FedSPADE (non-DP)",
]

# Controlled equal-dimension (d_r=288) ablation variants including PSD-clip-only control
ABLATION_VARIANTS = [
    "FedSPADE (Full)",
    "w/o Periodic Fourier Basis",
    "w/o Multi-Scale Global RFF",
    "w/o Tempered CB & Wiener-JS Denoising",
    "w/o First-Moment & Weyl Shrinkage (PSD Clip Only)",
    "w/o DP Spectral Debiasing & PSD Cone",
    "w/o Analytic Calibration & Mahalanobis OOD",
]

# Exact visualization palette
METHOD_COLORS = {
    "FedSPADE": "#FF6666",         # Ours (formal DP): coral red
    "Analytic-FCL": "#FFAA53",     # Priority 1: warm amber
    "C2-AFCL": "#50CC55",          # Priority 2: fresh green
    "MultiFCL": "#3399FF",         # Priority 3: bright blue
    "Bregman-OFCL": "#6666FF",     # Priority 4: indigo
    "FedTA": "#9933FF",            # Priority 5: violet
    "FedAGC": "#00DDDD",           # Priority 6: cyan
    "Fed-GCC": "#4D4D4D",          # Priority 7: charcoal
    "AFCL-CSC": "#A6761D",         # Muted bronze
    "FedProTIP": "#C74C9C",        # Muted magenta
    "Fed-HistGBT": "#2E8B57",      # Sea green (tabular reference)
    "FedAGC-DP": "#8B4513",        # Saddle brown (DP-matched neural)
    "Analytic-FCL-DP": "#6666FF",  # Indigo (DP-matched analytic)
}


@dataclass
class ExperimentConfig:
    dataset: str = "edgeiiot"
    seed: int = 2026
    stream_mode: str = "staggered_wave"  # "staggered_wave" | "natural_drift"
    num_clients: int = 10
    num_server_events: int = 60          # 60 true event-by-event asynchronous updates (B=1)
    buffer_size: int = 1                 # Event-driven single-arrival updates (zero global barrier!)
    eval_every: int = 5
    local_epochs: int = 3
    batch_size: int = 512
    lr: float = 5.0e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 128
    latent_dim: int = 96
    rff_dim: int = 288                   # Compact block-diagonal MR-TSB width (~26 KB/event, #1 lowest!)
    analytic_expand_dim: int = 384       # Standard ACIL/Analytic-FCL analytic expansion width
    epsilon: float = 4.0                 # Record-level (eps, delta)-GDP budget over the WHOLE stream
    delta: float = 1e-5
    max_record_uses: int = 4             # Participation cap R: each record enters <= R windows (once per window);
                                         # per-capsule GDP parameter is mu_tot / sqrt(R) (GDP composition)
    # Full-class-slot unclamped GDP squared-budget split (Theorem 1)
    alpha_n: float = 0.02                # 2% squared GDP for full-slot class counts
    alpha_s: float = 0.78                # 78% squared GDP for full-slot class sums
    alpha_g: float = 0.20                # 20% squared GDP for block-diagonal shared Gram matrix
    z_act: float = 2.0                   # DP post-processing active-class detection z-threshold
    # FedSPADE core hyperparameters
    beta_cb: float = 0.98                # Tempered class-balancing exponent: w_c ~ N_c^(1 - beta_cb)
    wiener_kappa: float = 0.30           # Empirical-Bayes Spectral Wiener centroid denoising factor
    js_shrink_coeff: float = 0.35        # Thresholded Empirical-Bayes James-Stein rare-class shrinkage
    js_min_rho: float = 0.45             # Lower clamp on JS shrinkage factor
    gamma_base: float = 0.001            # Base per-block precision ridge floor
    gamma_weyl_coeff: float = 0.03       # Per-block noise-floor adaptive ridge multiplier
    weyl_shrink_coeff: float = 0.40      # Per-block Weyl bulk-edge spectral shrinkage factor
    q_deb_floor: float = 0.20            # Trace-debiased quadratic norm floor for whitened cosine head
    tau_la: float = 0.005                # Light Menon prior logit-adjustment scale on unit-cosine margins
    gamma_ood: float = 0.002             # Block-scaled Mahalanobis precision ridge
    ood_energy_weight: float = 1.0       # Calibrated free-energy weight in Tri-Modal Dual-Space OOD score
    em_damping: float = 0.70             # Damped unsupervised label-shift EM contraction factor
    # Asynchronous latency heterogeneity multiplier (default 5.0x = 0.6..3.0 mean latency)
    latency_ratio: float = 5.0
    # Client-specific persistent feature shift (used in staggered_wave; disabled in natural_drift)
    feature_shift_scale: float = 0.22
    feature_shift_bias: float = 0.18
    holdout_classes: List[int] = field(default_factory=list)
    device: str = "cuda"
