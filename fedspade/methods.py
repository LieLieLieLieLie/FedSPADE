"""
Complete GPU-accelerated implementation of FedSPADE (Full + 6 Ablations)
and 9 Formally Published 2025-2026 Frontier Federated Continual / Asynchronous
Learning Baselines:
  1. Analytic-FCL  (Tang et al., CVPR-F 2026)   - Zero-replay frozen-backbone recursive Gram ridge
  2. C2-AFCL       (Li et al., ICML 2026)       - Cross-task two-stage orthogonal calibration for AFCL
  3. MultiFCL      (Yi et al., NeurIPS 2025)    - Multi-scale prototype orchestration + dynamic self-KD
  4. Bregman-OFCL  (Serra & Buettner, ICLR 2025)- Bregman-Information uncertainty-aware online memory
  5. FedTA         (Yu et al., CVPR 2025)       - Tail-anchor latent feature stabilization
  6. FedAGC        (Zhang et al., ICCV 2025)    - Asymmetric gradient correction + centroid rehearsal
  7. Fed-GCC       (Liu et al., KBS 2025)       - Fixed ETF global classifier consensus
  8. AFCL-CSC      (He et al., Displays 2026)   - SAM local flatness + cooperative async aggregation
  9. FedProTIP     (Cha et al., TMLR 2026)      - Strictly replay-free orthogonal gradient projection
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ExperimentConfig
from .metrics import (
    compute_continual_metrics,
    evaluate_ood,
    evaluate_predictions,
)
from .models import MultiResSpectralBank, ResTabularNet, make_fixed_etf_matrix
from .privacy_math import (
    allocate_spectral_gdp_noise,
    calibrate_gdp_mu,
    per_release_mu,
    compute_anisotropic_trace_debias,
    damped_prior_shift_em,
    sample_symmetric_goe_noise,
    solve_tempered_debiased_ridge,
    weyl_spectral_debias_psd,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.func import functional_call, grad as func_grad, vmap
from .stream_engine import ClientArrivalEvent, EventDrivenFederatedStream


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _state_diff(new_sd: Dict[str, torch.Tensor], old_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: (new_sd[k] - old_sd[k]).detach() for k in old_sd.keys()}


def _flatten_sd(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.reshape(-1) for v in sd.values() if v.is_floating_point()])


# Stage-4 cardinality-scaled logit temperature for unit-normalized whitened cosine head
LOGIT_COEF = 32.0
LOGIT_MAX = 130.0
RIDGE_LOGIT_COEF = 5.0
RIDGE_LOGIT_MAX = 20.0

class BaseMethodRunner:
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream, method_name: str):
        self.cfg = cfg
        self.stream = stream
        self.method_name = method_name
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        _set_seed(cfg.seed)

        self.in_dim = stream.num_features
        self.num_classes = stream.num_classes
        self.global_model = ResTabularNet(
            self.in_dim, self.num_classes, cfg.hidden_dim, cfg.latent_dim
        ).to(self.device)
        self.model_history: List[Dict[str, torch.Tensor]] = [
            {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        ]
        self.seen_classes = set()
        self.total_comm_bytes = 0.0
        self.server_aux_bytes = 0.0
        self.param_fp16_bytes = float(_model_param_count(self.global_model) * 2)

        # Running latent-space class prototypes (mean & diagonal var) for fair competitive OOD scoring
        self.proto_mean = torch.zeros((self.num_classes, cfg.latent_dim), device=self.device)
        self.proto_var = torch.ones((self.num_classes, cfg.latent_dim), device=self.device) * 0.25
        self.proto_has = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)

        # Pre-stage test tensors on GPU for fast evaluation
        self.X_te_t = torch.from_numpy(stream.X_test_known).to(self.device)
        self.X_sh_t = torch.from_numpy(stream.X_test_shifted).to(self.device)
        self.X_ood_t = (
            torch.from_numpy(stream.X_test_ood).to(self.device)
            if stream.has_class_ood
            else None
        )

    @torch.no_grad()
    def _update_latent_prototypes(self, X_t: torch.Tensor, y_t: torch.Tensor):
        """Refresh class latent prototypes using the current global encoder (keeps OOD aligned with encoder)."""
        self.global_model.eval()
        _, z = self.global_model(X_t, return_feat=True)
        for c in torch.unique(y_t).tolist():
            mc = (y_t == c)
            zc = z[mc]
            mu_c = zc.mean(dim=0)
            var_c = zc.var(dim=0, unbiased=False) if len(zc) > 1 else torch.full_like(mu_c, 0.20)
            if not self.proto_has[c]:
                self.proto_mean[c] = mu_c
                self.proto_var[c] = var_c
                self.proto_has[c] = True
            else:
                self.proto_mean[c] = 0.55 * self.proto_mean[c] + 0.45 * mu_c
                self.proto_var[c] = 0.55 * self.proto_var[c] + 0.45 * var_c

    @torch.no_grad()
    def predict_probs_and_ood(
        self, X_t: torch.Tensor, prior_shift_adapt: bool = False, need_ood: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Standard neural inference: softmax posteriors + normalized latent-prototype cosine distance OOD."""
        self.global_model.eval()
        logits, z = self.global_model(X_t, return_feat=True)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        if not need_ood:
            return probs, np.zeros(len(probs), dtype=np.float32)
        if self.proto_has.any():
            mu = F.normalize(self.proto_mean[self.proto_has], dim=1)
            zn = F.normalize(z, dim=1)
            ood = (1.0 - (zn @ mu.T).max(dim=1).values).cpu().numpy()
        else:
            ood = (1.0 - probs.max(axis=1)).astype(np.float32)
        return probs, ood

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        raise NotImplementedError

    def run(self, server_steps: List[List[ClientArrivalEvent]], diagnostics: Dict) -> Dict:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        eval_history = []
        T_srv = len(server_steps)
        track_history = getattr(self, "needs_model_history", True)

        for step_idx, events in enumerate(server_steps):
            for ev in events:
                for c in np.unique(ev.y_batch).tolist():
                    self.seen_classes.add(int(c))
            self.step_server(step_idx, events)
            if track_history:
                self.model_history.append(
                    {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
                )

            if ((step_idx + 1) % self.cfg.eval_every == 0) or (step_idx == T_srv - 1):
                probs, _ = self.predict_probs_and_ood(self.X_te_t, need_ood=False)
                ev_res = evaluate_predictions(probs, self.stream.y_test_known, self.num_classes, compute_auroc=False)
                seen_list = sorted(list(self.seen_classes))
                mask_seen = np.isin(self.stream.y_test_known, seen_list)
                if mask_seen.sum() > 0:
                    preds_s = np.argmax(probs[mask_seen], axis=1)
                    y_s = self.stream.y_test_known[mask_seen]
                    f1s = []
                    for c in seen_list:
                        tp = np.sum((preds_s == c) & (y_s == c))
                        fp = np.sum((preds_s == c) & (y_s != c))
                        fn = np.sum((preds_s != c) & (y_s == c))
                        denom = 2 * tp + fp + fn
                        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
                    ev_res["macro_f1_seen"] = float(np.mean(f1s))
                else:
                    ev_res["macro_f1_seen"] = 0.0
                ev_res["step"] = step_idx
                eval_history.append(ev_res)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        probs_global, ood_id_global = self.predict_probs_and_ood(self.X_te_t, need_ood=True)
        res_global = evaluate_predictions(probs_global, self.stream.y_test_known, self.num_classes)

        probs_shifted, _ = self.predict_probs_and_ood(self.X_sh_t, need_ood=False)
        res_shifted = evaluate_predictions(probs_shifted, self.stream.y_test_shifted, self.num_classes, compute_auroc=False)

        client_f1s = []
        for k in range(self.cfg.num_clients):
            mk = (self.stream.test_client_ids == k)
            if mk.sum() > 20:
                res_k = evaluate_predictions(probs_shifted[mk], self.stream.y_test_shifted[mk], self.num_classes, compute_auroc=False)
                client_f1s.append(res_k["macro_f1"])
        client_dispersion = float(np.std(client_f1s)) if client_f1s else 0.0
        client_worst_f1 = float(np.min(client_f1s)) if client_f1s else 0.0

        ps_idx = self.stream.prevalence_shift_idx
        X_ps_t = self.X_te_t[ps_idx]
        y_ps = self.stream.y_test_known[ps_idx]
        probs_ps, _ = self.predict_probs_and_ood(X_ps_t, prior_shift_adapt=True, need_ood=False)
        res_ps = evaluate_predictions(probs_ps, y_ps, self.num_classes, compute_auroc=False)

        cont = compute_continual_metrics(
            eval_history, diagnostics["class_first_seen_step"], self.num_classes
        )

        ood_metrics = {
            "ood_auroc": float("nan"),
            "ood_aupr": float("nan"),
            "ood_fpr95": float("nan"),
            "ood_tpr05": float("nan"),
            "ood_tpr10": float("nan"),
        }
        if self.stream.has_class_ood and self.X_ood_t is not None:
            _, ood_scores_novel = self.predict_probs_and_ood(self.X_ood_t, need_ood=True)
            ood_metrics = evaluate_ood(ood_id_global, ood_scores_novel)
        elif self.stream.nsl_unseen_mask is not None:
            m_unseen = self.stream.nsl_unseen_mask
            if m_unseen.sum() > 10 and (~m_unseen).sum() > 10:
                ood_metrics = evaluate_ood(ood_id_global[~m_unseen], ood_id_global[m_unseen])

        summary = {
            "method": self.method_name,
            "dataset": self.cfg.dataset,
            "seed": self.cfg.seed,
            "epsilon": self.cfg.epsilon,
            "macro_f1": res_global["macro_f1"],
            "bal_acc": res_global["bal_acc"],
            "acc": res_global["acc"],
            "auroc": res_global["auroc"],
            "ece": res_global["ece"],
            "brier": res_global["brier"],
            "nll": res_global["nll"],
            "shifted_f1": res_shifted["macro_f1"],
            "shifted_bal_acc": res_shifted["bal_acc"],
            "client_dispersion": client_dispersion,
            "client_worst_f1": client_worst_f1,
            "ps_ece": res_ps["ece"],
            "ps_brier": res_ps["brier"],
            "ps_f1": res_ps["macro_f1"],
            "forgetting": cont["forgetting"],
            "bwt": cont["bwt"],
            "aia_f1": cont["aia_f1"],
            "ood_auroc": ood_metrics["ood_auroc"],
            "ood_aupr": ood_metrics["ood_aupr"],
            "ood_fpr95": ood_metrics["ood_fpr95"],
            "ood_tpr05": ood_metrics["ood_tpr05"],
            "ood_tpr10": ood_metrics["ood_tpr10"],
            "comm_kb_per_event": float(self.total_comm_bytes / (1024.0 * max(1, T_srv * self.cfg.buffer_size))),
            "comm_total_mb": float(self.total_comm_bytes / (1024.0 * 1024.0)),
            "aux_mem_kb": float(self.server_aux_bytes / 1024.0),
            "runtime_s": float(elapsed),
        }
        return {
            "summary": summary,
            "history": [
                {
                    "step": h["step"],
                    "macro_f1": h["macro_f1"],
                    "macro_f1_seen": h["macro_f1_seen"],
                    "bal_acc": h["bal_acc"],
                    "ece": h["ece"],
                    "brier": h["brier"],
                    "per_class_recall": h["per_class_recall"],
                }
                for h in eval_history
            ],
            "final_probs": probs_global.astype(np.float32),
            "final_ood": ood_id_global.astype(np.float32),
        }


# =============================================================================
# OUR PROPOSED METHOD: FedSPADE
#   Pillar 1: Strictly Record-Local Block-Diagonal MR-TSB (M=5 blocks, d_r=288)
#   Pillar 2: Fixed-Dimension Full-Class-Slot Block-Diagonal Shared-Gram GDP Capsule (Theorem 1)
#   Pillar 3: Per-Block First-Moment Debiasing + Weyl Spectral Shrinkage (Theorem 2B)
#             + Spectral Wiener/JS Denoising & Trace-Debiased Unit-Normalized Whitened Cosine Head (Theorem 3)
#   Pillar 4: Analytical Cardinality Calibration + Entropy-Damped Prior-Shift EM (Theorem 4B)
#             + Tri-Modal Block-Normalized Anisotropic Trace-Debiased Mahalanobis + Energy OOD (Theorem 4A)
# =============================================================================
class FedSPADERunner(BaseMethodRunner):
    def __init__(
        self,
        cfg: ExperimentConfig,
        stream: EventDrivenFederatedStream,
        method_name: str = "FedSPADE",
        use_periodic: bool = True,
        use_multiscale_rff: bool = True,
        use_tempered_cb: bool = True,
        use_spectral_debias: bool = True,
        use_psd_cone: bool = True,
        use_calib_ood: bool = True,
        track_weyl_audit: bool = False,
    ):
        super().__init__(cfg, stream, method_name)
        self.needs_model_history = False
        self.use_periodic = use_periodic
        self.use_multiscale_rff = use_multiscale_rff
        self.use_tempered_cb = use_tempered_cb
        self.use_spectral_debias = use_spectral_debias and use_psd_cone
        self.use_psd_cone = use_psd_cone
        self.use_calib_ood = use_calib_ood
        self.track_weyl_audit = track_weyl_audit

        self.bank = MultiResSpectralBank(
            self.in_dim,
            out_dim=cfg.rff_dim,
            seed=12345,
            use_periodic=use_periodic,
            use_multiscale_rff=use_multiscale_rff,
        ).to(self.device)
        self.d_r = self.bank.out_dim
        self.blocks = self.bank.blocks
        self.c_blk = self.bank.c_blk
        self.ood_block_weights = self.bank.ood_block_weights

        self.noise_cfg = allocate_spectral_gdp_noise(
            cfg.epsilon, cfg.delta,
            alpha_n=cfg.alpha_n, alpha_s=cfg.alpha_s, alpha_g=cfg.alpha_g,
            max_record_uses=cfg.max_record_uses,
        )
        self.dp_gen = torch.Generator(device=self.device).manual_seed(cfg.seed * 31 + 7)

        C = self.num_classes
        self.N_rf = torch.zeros(C, device=self.device)
        self.S_rf = torch.zeros((C, self.d_r), device=self.device)
        self.G_blocks = [
            torch.zeros((e - a, e - a), device=self.device) for a, e, _ in self.blocks
        ]
        self.var_N = 0.0
        self.var_S = 0.0
        self.var_G_blk = 0.0
        self.class_active = torch.zeros(C, dtype=torch.bool, device=self.device)
        self.seen_event_ids = set()

        if self.track_weyl_audit:
            self.N_clean = torch.zeros(C, device=self.device)
            self.S_clean = torch.zeros((C, self.d_r), device=self.device)
            self.G_clean_blocks = [
                torch.zeros((e - a, e - a), device=self.device) for a, e, _ in self.blocks
            ]
            self.weyl_audit_history: List[Dict] = []

        self.spec_W = torch.zeros((self.d_r, C), device=self.device)
        self.spec_b = torch.full((C,), -20.0, device=self.device)
        self.Sigma_pool = torch.eye(self.d_r, device=self.device)
        self.Om_clf: Optional[torch.Tensor] = None
        self._ev_list: List[torch.Tensor] = []
        self._Um_list: List[torch.Tensor] = []
        self._ev_clean = None
        self._evec_s = None
        self._g_cj = None
        self._w_cls = None
        self._act_i = None
        self._N_act = None
        self._ood_cache = None
        self.mu_deb = torch.zeros((C, self.d_r), device=self.device)
        self.logit_scale = 50.0
        self.weyl_radius = 0.0
        self.w_prior_model = np.full(C, 1.0 / C, dtype=np.float64)
        self._dirty = True
        self._u_te_cache = self.bank(self.X_te_t)  # MR-TSB is fixed & record-local: cache once!

        # Exact compact server persistent memory [bytes]: block-diag upper-tri Gram + C means/counts + head
        gram_tri_floats = sum((e - a) * (e - a + 1) // 2 for a, e, _ in self.blocks)
        spec_floats = gram_tri_floats + C * (2 * self.d_r + 3)
        self.server_aux_bytes = float(spec_floats * 4)

    def _active_class_indices(self) -> torch.Tensor:
        """
        Pure server-side DP post-processing active-class discovery (zero support-set leakage!):
          A = {c in {0..C-1} : N_tilde_c >= tau_act(T)},
        where tau_act(T) = max(10.0, z_act * sqrt(nu_n)) under finite DP, or 1.0 at eps=inf.
        """
        tau_act = max(10.0, self.cfg.z_act * math.sqrt(self.var_N)) if self.var_N > 0.0 else 1.0
        act_i = torch.where(self.N_rf >= tau_act)[0]
        if len(act_i) == 0:
            act_i = torch.argmax(self.N_rf).unsqueeze(0)
        self.class_active.zero_()
        self.class_active[act_i] = True
        return act_i

    @torch.no_grad()
    def _solve_precision_head(self):
        act_i = self._active_class_indices()
        if len(act_i) == 0:
            self._dirty = False
            return

        A_cnt = len(act_i)
        d = self.d_r
        N_act = torch.clamp(self.N_rf[act_i], min=1.0)
        # Exact trace-stabilized total count: E[tr(G_blk)] = N_tot since ||u_i||_2 = 1
        tr_G = sum(float(torch.trace(G).item()) for G in self.G_blocks)
        N_tot = max(tr_G, float(N_act.sum().item()), 1.0)
        mu_act = self.S_rf[act_i] / N_act.unsqueeze(1)
        var_S_act = torch.full((A_cnt,), self.var_S, device=self.device, dtype=self.N_rf.dtype)

        ev_list, inv_list, Um_list, gam_list = [], [], [], []
        U_full = torch.zeros((d, d), device=self.device, dtype=self.N_rf.dtype)
        Sig_raw_full = torch.zeros((d, d), device=self.device, dtype=self.N_rf.dtype)
        max_wr = 0.0

        for m, (a, e, _) in enumerate(self.blocks):
            Sig_m, wr_m, ev_m, U_m = weyl_spectral_debias_psd(
                self.G_blocks[m],
                N_tot,
                self.var_G_blk,
                mu_act[:, a:e],
                N_act,
                var_S_act,
                use_psd_cone=self.use_psd_cone,
                use_spectral_debias=self.use_spectral_debias,
                weyl_shrink_coeff=self.cfg.weyl_shrink_coeff,
                min_eig=1e-4,
            )
            Sig_raw_full[a:e, a:e] = Sig_m
            ev_list.append(ev_m)
            Um_list.append(U_m)
            U_full[a:e, a:e] = U_m
            max_wr = max(max_wr, wr_m)
            gam_m = self.cfg.gamma_base + (self.cfg.gamma_weyl_coeff * wr_m if self.use_spectral_debias else 0.0)
            gam_list.append(torch.full_like(ev_m, gam_m))
            inv_list.append(1.0 / (ev_m + gam_m))

        ev_clean = torch.cat(ev_list, dim=0)
        inv_ev = torch.cat(inv_list, dim=0)
        gam_vec = torch.cat(gam_list, dim=0)
        evec_s = U_full
        Sigma_pool = Sig_raw_full if not self.use_psd_cone else (evec_s * ev_clean.unsqueeze(0)) @ evec_s.T
        self.Sigma_pool = Sigma_pool
        self.weyl_radius = max_wr

        gamma = self.cfg.gamma_base + (self.cfg.gamma_weyl_coeff * max_wr if self.use_spectral_debias else 0.0)
        W_r, b_r, w_cls, mu_js, _, g_cj = solve_tempered_debiased_ridge(
            Sigma_pool,
            mu_act,
            N_act,
            var_S_act,
            gamma=gamma,
            beta_cb=self.cfg.beta_cb,
            wiener_kappa=self.cfg.wiener_kappa,
            js_shrink_coeff=self.cfg.js_shrink_coeff,
            js_min_rho=self.cfg.js_min_rho,
            use_tempered_cb=self.use_tempered_cb,
            use_spectral_debias=self.use_spectral_debias,
            ev_clean=ev_clean if self.use_psd_cone else None,
            evec_s=evec_s if self.use_psd_cone else None,
        )

        if not self.use_psd_cone or not self.use_tempered_cb:
            W_act, b_act = W_r, b_r
            self.Om_clf = None
        else:
            Om = (evec_s * inv_ev.unsqueeze(0)) @ evec_s.T
            Om = 0.5 * (Om + Om.T)
            self.Om_clf = Om
            W_raw = Om @ mu_js.T
            Q_raw = torch.sum(mu_js.T * W_raw, dim=0).clamp(min=1e-6)
            if self.use_spectral_debias:
                B_tr = compute_anisotropic_trace_debias(
                    ev_clean, gam_vec, g_cj, w_cls, var_S_act, N_act
                )
                Q_deb = torch.maximum(Q_raw - B_tr, self.cfg.q_deb_floor * Q_raw)
            else:
                Q_deb = Q_raw
            W_act = W_raw / torch.sqrt(Q_deb).unsqueeze(0)
            s_canon = float(
                np.clip(LOGIT_COEF * math.log(max(A_cnt, 2)) * max(1.0, (A_cnt / 6.0) ** 0.75), 15.0, LOGIT_MAX)
            )
            pi_hat = N_act / N_act.sum()
            log_pi = torch.log(torch.clamp(pi_hat, min=1e-3))
            b_act = -(self.cfg.tau_la / s_canon) * (log_pi - log_pi.mean())

        self.mu_deb[act_i] = mu_js
        self.spec_W.zero_()
        self.spec_b.fill_(-20.0)
        w_prior = np.full(self.num_classes, 1e-4, dtype=np.float64)
        for ii, c in enumerate(act_i.tolist()):
            self.spec_W[:, c] = W_act[:, ii]
            self.spec_b[c] = float(b_act[ii].item())
            w_prior[c] = float(w_cls[ii].item())
        self.w_prior_model = w_prior / w_prior.sum()

        if self.use_calib_ood:
            if self.Om_clf is not None:
                self.logit_scale = float(
                    np.clip(LOGIT_COEF * math.log(max(A_cnt, 2)) * max(1.0, (A_cnt / 6.0) ** 0.75), 15.0, LOGIT_MAX)
                )
            else:
                self.logit_scale = float(
                    np.clip(RIDGE_LOGIT_COEF * math.log(max(A_cnt, 2)) * max(1.0, (A_cnt / 6.0) ** 0.75), 4.5, RIDGE_LOGIT_MAX)
                )
        else:
            self.logit_scale = 3.2

        # Cache block eigenbases and exact anisotropic gains g_cj lazily for Stage 4 OOD inference
        self._ev_list = ev_list
        self._Um_list = Um_list
        self._ev_clean = ev_clean
        self._evec_s = evec_s
        self._g_cj = g_cj
        self._w_cls = w_cls
        self._act_i = act_i
        self._N_act = N_act
        self._ood_cache = None
        self._dirty = False

    @torch.no_grad()
    def _ensure_ood_blocks(self):
        if self._ood_cache is not None or self._ev_clean is None:
            return
        act_i = self._act_i
        mu_js = self.mu_deb[act_i]
        mean_tw2 = sum(tw * tw for _, _, tw in self.blocks) / len(self.blocks)
        var_S_act = torch.full((len(act_i),), self.var_S, device=self.device, dtype=self.N_rf.dtype)
        v_c = var_S_act / torch.clamp(self._N_act, min=1.0).pow(2)
        wv_tot = torch.sum((self._w_cls.pow(2)) * v_c)
        other_wv = torch.clamp(wv_tot - (self._w_cls.pow(2)) * v_c, min=0.0).unsqueeze(1)
        sig2 = (
            (self._g_cj + (1.0 - self._g_cj) * self._w_cls.unsqueeze(1)).pow(2) * v_c.unsqueeze(1)
            + (1.0 - self._g_cj).pow(2) * other_wv
        )

        blk_info = []
        for m, (a, e, tw) in enumerate(self.blocks):
            gam_m = self.cfg.gamma_ood * (tw * tw / mean_tw2)
            ev_m = self._ev_list[m]
            U_m = self._Um_list[m]
            inv_m = 1.0 / (ev_m + gam_m)
            nu_m = max(float(torch.sum(ev_m * inv_m).item()), 1e-3)
            Om_m = (U_m * inv_m.unsqueeze(0)) @ U_m.T
            Om_m = 0.5 * (Om_m + Om_m.T)
            mu_m = mu_js[:, a:e]
            W_m = Om_m @ mu_m.T
            q_raw_m = torch.sum(mu_m.T * W_m, dim=0)
            if self.use_spectral_debias:
                b_tr_m = torch.sum(sig2[:, a:e] * inv_m.unsqueeze(0), dim=1)
                q_deb_m = torch.clamp(q_raw_m - b_tr_m, min=0.0)
            else:
                q_deb_m = torch.clamp(q_raw_m, min=0.0)
            blk_info.append((a, e, self.ood_block_weights[m], nu_m, Om_m, W_m, q_deb_m))
        self._ood_cache = blk_info

    @torch.no_grad()
    def _compute_maha_d2(self, u: torch.Tensor) -> torch.Tensor:
        self._ensure_ood_blocks()
        A_cnt = len(self._act_i)
        d2_sum = torch.zeros((u.shape[0], A_cnt), device=self.device, dtype=u.dtype)
        for a, e, mw, nu_m, Om_m, W_m, q_deb_m in self._ood_cache:
            um = u[:, a:e]
            quad_u = torch.sum((um @ Om_m) * um, dim=1, keepdim=True)
            d2_m = torch.clamp(quad_u - 2.0 * (um @ W_m) + q_deb_m.unsqueeze(0), min=0.0) / nu_m
            d2_sum += mw * d2_m
        return d2_sum.min(dim=1).values

    @torch.no_grad()
    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        sig_n = self.noise_cfg["sigma_n"]
        sig_s = self.noise_cfg["sigma_s"]
        sig_g_blk = self.noise_cfg["sigma_g"] * self.c_blk

        # Strictly constant-size fixed-dimension full-class-slot + block-diagonal Gram payload (~26 KB/event!)
        gram_tri_floats = sum((e - a) * (e - a + 1) // 2 for a, e, _ in self.blocks)
        gram_up_bytes = float(gram_tri_floats) * 2.0
        full_class_up_bytes = float(self.num_classes * (self.d_r + 1)) * 2.0
        head_dn_bytes = float((self.d_r + 1) * self.num_classes) * 2.0

        for ev in events:
            ev_key = (ev.client_id, ev.event_idx)
            if ev_key in self.seen_event_ids:
                continue
            self.seen_event_ids.add(ev_key)

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            u = self.bank(X_t)

            Y_oh = F.one_hot(y_t, num_classes=self.num_classes).float()
            nc_vec = Y_oh.sum(dim=0)
            sc_mat = Y_oh.T @ u

            for m, (a, e, _) in enumerate(self.blocks):
                um = u[:, a:e]
                gm_clean = um.T @ um
                if self.track_weyl_audit:
                    self.G_clean_blocks[m] += gm_clean
                    gm = gm_clean.clone()
                else:
                    gm = gm_clean
                if sig_g_blk > 0.0:
                    gm = gm + sample_symmetric_goe_noise(e - a, sig_g_blk, self.device, self.dp_gen)
                self.G_blocks[m] += gm

            if self.track_weyl_audit:
                self.N_clean += nc_vec
                self.S_clean += sc_mat

            # Unclamped full-class-slot Gaussian perturbation across ALL C slots (Theorem 1)
            if sig_n > 0.0:
                nc_priv = nc_vec + torch.randn(self.num_classes, device=self.device, generator=self.dp_gen) * sig_n
                sc_priv = sc_mat + torch.randn((self.num_classes, self.d_r), device=self.device, generator=self.dp_gen) * sig_s
            else:
                nc_priv = nc_vec
                sc_priv = sc_mat

            self.N_rf += nc_priv
            self.S_rf += sc_priv
            self.var_N += sig_n * sig_n
            self.var_S += sig_s * sig_s
            self.var_G_blk += sig_g_blk * sig_g_blk

            self.total_comm_bytes += gram_up_bytes + full_class_up_bytes + head_dn_bytes
            self._dirty = True

        if self.track_weyl_audit and (((step_idx + 1) % self.cfg.eval_every == 0) or (step_idx == self.cfg.num_server_events - 1)):
            self._solve_precision_head()
            act_i = self._act_i
            if act_i is not None and len(act_i) > 0:
                Nc_act = torch.clamp(self.N_clean[act_i], min=1.0)
                Nc_tot = float(Nc_act.sum().item())
                mu_c = self.S_clean[act_i] / Nc_act.unsqueeze(1)
                pi_c = Nc_act / Nc_tot

                N_act = torch.clamp(self.N_rf[act_i], min=1.0)
                tr_G = sum(float(torch.trace(G).item()) for G in self.G_blocks)
                N_tot = max(tr_G, float(N_act.sum().item()), 1.0)
                mu_n = self.S_rf[act_i] / N_act.unsqueeze(1)
                pi_n = N_act / N_act.sum()

                emp_deb = 0.0
                emp_raw = 0.0
                for m, (a, e, _) in enumerate(self.blocks):
                    Gc_m = self.G_clean_blocks[m]
                    Sig_c_m = 0.5 * (Gc_m + Gc_m.T) / Nc_tot - (mu_c[:, a:e].T * pi_c.unsqueeze(0)) @ mu_c[:, a:e]
                    Sig_c_m = 0.5 * (Sig_c_m + Sig_c_m.T)

                    Gn_m = self.G_blocks[m]
                    Sig_r_m = 0.5 * (Gn_m + Gn_m.T) / N_tot - (mu_n[:, a:e].T * pi_n.unsqueeze(0)) @ mu_n[:, a:e]
                    Sig_r_m = 0.5 * (Sig_r_m + Sig_r_m.T)

                    Sig_d_m = self.Sigma_pool[a:e, a:e]
                    emp_deb = max(emp_deb, float(torch.linalg.matrix_norm(Sig_d_m - Sig_c_m, ord=2).item()))
                    emp_raw = max(emp_raw, float(torch.linalg.matrix_norm(Sig_r_m - Sig_c_m, ord=2).item()))

                self.weyl_audit_history.append({
                    "step": step_idx,
                    "N_tot": Nc_tot,
                    "weyl_radius": self.weyl_radius,
                    "emp_deb_op_err": emp_deb,
                    "emp_raw_op_err": emp_raw,
                })

    @torch.no_grad()
    def predict_probs_and_ood(
        self, X_t: torch.Tensor, prior_shift_adapt: bool = False, need_ood: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._dirty:
            self._solve_precision_head()
        u = self._u_te_cache if (X_t is self.X_te_t) else self.bank(X_t)
        if self.Om_clf is not None:
            u_norm = torch.sqrt(torch.sum((u @ self.Om_clf) * u, dim=1, keepdim=True).clamp(min=1e-6))
            z = ((u @ self.spec_W) / u_norm + self.spec_b.unsqueeze(0)) * self.logit_scale
        else:
            z = (u @ self.spec_W + self.spec_b.unsqueeze(0)) * self.logit_scale
        probs = F.softmax(z.double(), dim=1).cpu().numpy()

        if prior_shift_adapt and self.use_calib_ood:
            probs = damped_prior_shift_em(probs, self.w_prior_model, n_iters=15, damp=self.cfg.em_damping)

        if not need_ood:
            return probs, np.zeros(len(probs), dtype=np.float32)

        act_i = self._act_i
        eng = (-torch.logsumexp(z, dim=1)) / max(self.logit_scale, 1.0)
        if self.use_calib_ood and act_i is not None and len(act_i) > 0:
            d2 = self._compute_maha_d2(u)
            ood = (d2 + self.cfg.ood_energy_weight * eng).cpu().numpy()
        else:
            ood = eng.cpu().numpy()
        return probs, ood

    @torch.no_grad()
    def extract_spectral_diagnostics(self, X_t: torch.Tensor) -> Dict[str, np.ndarray]:
        if self._dirty:
            self._solve_precision_head()
        u = self.bank(X_t)
        act_i = self._act_i
        if self.Om_clf is not None:
            u_norm = torch.sqrt(torch.sum((u @ self.Om_clf) * u, dim=1, keepdim=True).clamp(min=1e-6))
            logits = ((u @ self.spec_W) / u_norm + self.spec_b.unsqueeze(0)) * self.logit_scale
        else:
            logits = (u @ self.spec_W + self.spec_b.unsqueeze(0)) * self.logit_scale
        d2 = self._compute_maha_d2(u)
        eng = (-torch.logsumexp(logits, dim=1)) / max(self.logit_scale, 1.0)
        ood = d2 + self.cfg.ood_energy_weight * eng
        return {
            "u": u.cpu().numpy().astype(np.float32),
            "logits": logits.cpu().numpy().astype(np.float32),
            "maha_d2": d2.cpu().numpy().astype(np.float32),
            "ood_score": ood.cpu().numpy().astype(np.float32),
            "centroids": self.mu_deb[act_i].cpu().numpy().astype(np.float32),
            "active_classes": act_i.cpu().numpy().astype(np.int64),
        }


# =============================================================================
# SHARED GPU UTILITIES FOR STRONG 2025-2026 NEURAL FRONTIER BASELINES
# =============================================================================

def _fast_seen_ce(logits: torch.Tensor, y: torch.Tensor, unseen_mask: torch.Tensor, class_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    masked_logits = logits.masked_fill(unseen_mask.unsqueeze(0), -1e4)
    return F.cross_entropy(masked_logits, y, weight=class_weights)


def _fast_seen_kl(logits: torch.Tensor, t_logits: torch.Tensor, unseen_mask: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    lm = logits.masked_fill(unseen_mask.unsqueeze(0), -1e4) / temp
    tm = t_logits.masked_fill(unseen_mask.unsqueeze(0), -1e4) / temp
    return F.kl_div(F.log_softmax(lm, dim=1), F.softmax(tm, dim=1), reduction="batchmean") * (temp * temp)


def _compute_batch_class_weights(y: torch.Tensor, num_classes: int, power: float = 0.65) -> torch.Tensor:
    counts = torch.bincount(y, minlength=num_classes).float()
    present = counts > 0
    w = torch.ones(num_classes, device=y.device, dtype=torch.float32)
    w[present] = 1.0 / counts[present].pow(power)
    s = w[present].sum().clamp(min=1e-6)
    w[present] = w[present] * (present.sum().float() / s)
    return w


class _ClientEpisodicMemory:
    """Strictly client-local bounded episodic buffer (M_client=96 exemplars/client split evenly across classes, never uploaded)."""
    def __init__(self, num_clients: int, m_per_class: int = 16):
        self.m_per_class = m_per_class
        self.mem: Dict[int, Dict[int, np.ndarray]] = {k: {} for k in range(num_clients)}

    def update_and_sample(
        self,
        client_id: int,
        X_batch: np.ndarray,
        y_batch: np.ndarray,
        device: torch.device,
        max_sample: int = 256,
        scores: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        c_mem = self.mem[client_id]
        xs_list, ys_list = [], []
        for c, arr in c_mem.items():
            xs_list.append(arr)
            ys_list.append(np.full(len(arr), c, dtype=np.int64))
        for c in np.unique(y_batch).tolist():
            mc = (y_batch == c)
            xc = X_batch[mc]
            if scores is not None and len(xc) > self.m_per_class:
                sc = scores[mc]
                top_idx = np.argsort(sc)[-self.m_per_class:]
                take = xc[top_idx]
            else:
                take = xc[: self.m_per_class]
            if c not in c_mem:
                c_mem[c] = take.copy()
            else:
                merged = np.vstack([c_mem[c], take])
                c_mem[c] = merged[-self.m_per_class:].copy()
        if not xs_list:
            return None, None
        X_all = np.vstack(xs_list).astype(np.float32)
        y_all = np.concatenate(ys_list).astype(np.int64)
        if len(y_all) > max_sample:
            sel = np.random.choice(len(y_all), size=max_sample, replace=False)
            X_all, y_all = X_all[sel], y_all[sel]
        return torch.from_numpy(X_all).to(device), torch.from_numpy(y_all).to(device)


class _BufferedNeuralBaseline(BaseMethodRunner):
    """
    Fast, realistic 2025-2026 asynchronous neural FCL base:
      - K_buf=2 buffered async updates (30 global updates over 60 events -> well-converged!)
      - Balanced joint mini-batch training (current window + client-local episodic cache)
      - EMA teacher logit + feature distillation to prevent encoder drift
      - Refreshed latent prototypes (current global model) for competitive OOD detection
    """
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream, method_name: str, buf_k: int = 2):
        super().__init__(cfg, stream, method_name)
        self.work_model = ResTabularNet(self.in_dim, self.num_classes, cfg.hidden_dim, cfg.latent_dim).to(self.device)
        self.ema_model = ResTabularNet(self.in_dim, self.num_classes, cfg.hidden_dim, cfg.latent_dim).to(self.device)
        self.ema_model.load_state_dict(self.global_model.state_dict())
        self.seen_mask = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
        self.buf_deltas: List[Tuple[Dict[str, torch.Tensor], float]] = []
        self.buf_k = buf_k
        self.server_mom: Optional[Dict[str, torch.Tensor]] = None
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 2)

    def _flush_buffer(self, curr_sd: Dict[str, torch.Tensor], scale: float = 0.38, mom_beta: float = 0.0, transform_fn=None):
        """
        Contractive buffered FedAsync convex interpolation:
          w_new = (1 - alpha) * w_curr + alpha * sum_i (w_i * w_client_i)
                = w_curr + alpha * (w_avg - w_curr)
        Prevents stale pseudo-gradient double-counting / overshoot under large lag tau_k.
        Note: buf_deltas stores (client_state_dict, weight) tuples.
        """
        w_sum = sum(w for _, w in self.buf_deltas) + 1e-8
        agg = {
            k: sum((w / w_sum) * (sd[k] - curr_sd[k]) for sd, w in self.buf_deltas)
            if curr_sd[k].is_floating_point() else torch.zeros_like(curr_sd[k])
            for k in curr_sd
        }
        if transform_fn is not None:
            agg = transform_fn(agg)
        new_sd = {
            k: (curr_sd[k] + scale * agg[k]) if curr_sd[k].is_floating_point() else curr_sd[k].clone()
            for k in curr_sd
        }
        self.global_model.load_state_dict(new_sd)
        with torch.no_grad():
            for p_e, p_g in zip(self.ema_model.parameters(), self.global_model.parameters()):
                p_e.data.mul_(0.80).add_(p_g.data, alpha=0.20)
        self.buf_deltas.clear()
        return agg

    def _prepare_mixed_batch(self, X_t: torch.Tensor, y_t: torch.Tensor, X_mem: Optional[torch.Tensor], y_mem: Optional[torch.Tensor]):
        """Combine current client window + client-local episodic cache with balanced class weights."""
        if X_mem is not None and len(y_mem) > 0:
            X_mix = torch.cat([X_t, X_mem], dim=0)
            y_mix = torch.cat([y_t, y_mem], dim=0)
        else:
            X_mix, y_mix = X_t, y_t
        cw = _compute_batch_class_weights(y_mix, self.num_classes, power=0.65)
        self._update_latent_prototypes(X_mix, y_mix)
        return X_mix, y_mix, cw


# =============================================================================
# BASELINE 1: C2-AFCL (Li et al., ICML 2026)
# Cross-task Two-Stage Orthogonal Calibration for Asynchronous FCL
# =============================================================================
class C2AFCLRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "C2-AFCL", buf_k=2)
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        self.prev_task_basis: List[torch.Tensor] = []
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 2 + 12 * cfg.latent_dim * 4)

    def _orthogonal_calibrate_delta(self, agg: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.prev_task_basis:
            return agg
        B = torch.stack(self.prev_task_basis, dim=1)
        w_key = "classifier.weight"
        dw = agg[w_key].reshape(-1)
        proj = B @ (B.T @ dw)
        agg[w_key] = (dw - 0.30 * proj).reshape(agg[w_key].shape)
        return agg

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            X_mem, y_mem = self.memory.update_and_sample(ev.client_id, ev.X_batch, ev.y_batch, self.device)
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            with torch.no_grad():
                t_logits, t_z = self.ema_model(X_mix, return_feat=True) if step_idx > 0 else (None, None)

            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits, z = model(X_mix[idx], return_feat=True)
                    loss = _fast_seen_ce(logits, y_mix[idx], unseen, cw)
                    if t_logits is not None:
                        loss = loss + 0.65 * _fast_seen_kl(logits, t_logits[idx], unseen) + 0.25 * F.mse_loss(z, t_z[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            c_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tau = max(0, step_idx - ev.start_version)
            w_tau = 1.0 / math.sqrt(1.0 + 0.06 * tau)
            self.buf_deltas.append((c_sd, w_tau))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            agg = self._flush_buffer(curr_sd, scale=0.40, mom_beta=0.0, transform_fn=self._orthogonal_calibrate_delta)
            dw = agg["classifier.weight"].reshape(-1).detach()
            dn = torch.linalg.norm(dw)
            if dn > 1e-6:
                v = dw / dn
                for b in self.prev_task_basis:
                    v = v - torch.dot(v, b) * b
                vn = torch.linalg.norm(v)
                if vn > 1e-4:
                    self.prev_task_basis.append((v / vn).detach())
                    if len(self.prev_task_basis) > 6:
                        self.prev_task_basis.pop(0)


# =============================================================================
# BASELINE 2: MultiFCL (Yi et al., NeurIPS 2025)
# Multi-Scale Prototype Orchestration + Dynamic Self-Distillation
# =============================================================================
class MultiFCLRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "MultiFCL", buf_k=2)
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        self.global_protos = torch.zeros((self.num_classes, cfg.latent_dim), device=self.device)
        self.gproto_has = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 2 + self.num_classes * cfg.latent_dim * 4)

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes + float(self.num_classes * self.cfg.latent_dim * 2)
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            X_mem, y_mem = self.memory.update_and_sample(ev.client_id, ev.X_batch, ev.y_batch, self.device)
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            with torch.no_grad():
                t_logits, t_z = self.ema_model(X_mix, return_feat=True) if step_idx > 0 else (None, None)

            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits, z = model(X_mix[idx], return_feat=True)
                    loss = _fast_seen_ce(logits, y_mix[idx], unseen, cw)
                    if t_logits is not None:
                        loss = loss + 0.60 * _fast_seen_kl(logits, t_logits[idx], unseen) + 0.30 * F.mse_loss(z, t_z[idx])
                    if self.gproto_has.any():
                        pmask = self.gproto_has[y_mix[idx]]
                        if pmask.any():
                            loss = loss + 0.25 * F.mse_loss(z[pmask], self.global_protos[y_mix[idx][pmask]])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            with torch.no_grad():
                model.eval()
                _, z_end = model(X_mix, return_feat=True)
                for c in torch.unique(y_mix).tolist():
                    mc = (y_mix == c)
                    mu_c = z_end[mc].mean(dim=0)
                    if not self.gproto_has[c]:
                        self.global_protos[c] = mu_c
                        self.gproto_has[c] = True
                    else:
                        self.global_protos[c] = 0.70 * self.global_protos[c] + 0.30 * mu_c

            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, 1.0))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.40, mom_beta=0.0)


# =============================================================================
# BASELINE 3: Bregman-OFCL (Serra & Buettner, ICLR 2025)
# Online FCL with Bregman-Information Uncertainty-Aware Memory Management
# =============================================================================
class BregmanOFCLRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "Bregman-OFCL", buf_k=2)
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask

            # Bregman-Information predictive variance score via stochastic forward passes
            model.train()
            with torch.no_grad():
                p1 = F.softmax(model(X_t), dim=1)
                p2 = F.softmax(model(X_t), dim=1)
                p_bar = 0.5 * (p1 + p2).clamp(min=1e-7)
                bi_scores = (
                    0.5 * (p1 * torch.log(p1.clamp(min=1e-7) / p_bar)).sum(dim=1)
                    + 0.5 * (p2 * torch.log(p2.clamp(min=1e-7) / p_bar)).sum(dim=1)
                ).cpu().numpy()

            X_mem, y_mem = self.memory.update_and_sample(
                ev.client_id, ev.X_batch, ev.y_batch, self.device, scores=bi_scores
            )
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            with torch.no_grad():
                t_logits = self.ema_model(X_mix) if step_idx > 0 else None

            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits = model(X_mix[idx])
                    loss = _fast_seen_ce(logits, y_mix[idx], unseen, cw)
                    if t_logits is not None:
                        loss = loss + 0.55 * _fast_seen_kl(logits, t_logits[idx], unseen)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, 1.0))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.38, mom_beta=0.0)


# =============================================================================
# BASELINE 4: FedTA (Yu et al., CVPR 2025)
# Tail-Anchor Latent Feature Stabilization
# =============================================================================
class FedTARunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "FedTA", buf_k=2)
        self.anchors = torch.zeros((self.num_classes, cfg.latent_dim), device=self.device)
        self.anchor_cnt = torch.zeros(self.num_classes, device=self.device)
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 2 + self.num_classes * cfg.latent_dim * 4)

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes + float(self.num_classes * self.cfg.latent_dim * 2)
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            X_mem, y_mem = self.memory.update_and_sample(ev.client_id, ev.X_batch, ev.y_batch, self.device)
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            has_anchor = self.anchor_cnt > 0
            with torch.no_grad():
                t_logits = self.ema_model(X_mix) if step_idx > 0 else None

            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits, z = model(X_mix[idx], return_feat=True)
                    loss = _fast_seen_ce(logits, y_mix[idx], unseen, cw)
                    if t_logits is not None:
                        loss = loss + 0.55 * _fast_seen_kl(logits, t_logits[idx], unseen)
                    if has_anchor.any():
                        amask = has_anchor[y_mix[idx]]
                        if amask.any():
                            loss = loss + 0.40 * F.mse_loss(z[amask], self.anchors[y_mix[idx][amask]])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            with torch.no_grad():
                model.eval()
                _, z_end = model(X_mix, return_feat=True)
                for c in torch.unique(y_mix).tolist():
                    mc = (y_mix == c)
                    mu_c = z_end[mc].mean(dim=0)
                    if self.anchor_cnt[c] == 0:
                        self.anchors[c] = mu_c
                    else:
                        self.anchors[c] = 0.70 * self.anchors[c] + 0.30 * mu_c
                    self.anchor_cnt[c] += 1.0

            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, 1.0))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.38, mom_beta=0.0)


# =============================================================================
# BASELINE 5: FedAGC (Zhang et al., ICCV 2025)
# Asymmetric Gradient Correction + Centroid-Based Historical Rehearsal
# =============================================================================
class FedAGCRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "FedAGC", buf_k=2)
        self.centroids = torch.zeros((self.num_classes, cfg.latent_dim), device=self.device)
        self.c_has = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 2 + self.num_classes * cfg.latent_dim * 4)

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes + float(self.num_classes * self.cfg.latent_dim * 2)
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            X_mem, y_mem = self.memory.update_and_sample(ev.client_id, ev.X_batch, ev.y_batch, self.device)
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            with torch.no_grad():
                t_logits = self.ema_model(X_mix) if step_idx > 0 else None

            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits = model(X_mix[idx])
                    loss = _fast_seen_ce(logits, y_mix[idx], unseen, cw)
                    if t_logits is not None:
                        loss = loss + 0.55 * _fast_seen_kl(logits, t_logits[idx], unseen)
                    if self.c_has.any():
                        c_idx = torch.where(self.c_has)[0]
                        loss = loss + 0.50 * _fast_seen_ce(model.classifier(self.centroids[c_idx]), c_idx, unseen)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            with torch.no_grad():
                model.eval()
                _, z_end = model(X_mix, return_feat=True)
                for c in torch.unique(y_mix).tolist():
                    mc = (y_mix == c)
                    mu_c = z_end[mc].mean(dim=0)
                    if not self.c_has[c]:
                        self.centroids[c] = mu_c
                        self.c_has[c] = True
                    else:
                        self.centroids[c] = 0.70 * self.centroids[c] + 0.30 * mu_c

            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, 1.0))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.38, mom_beta=0.0)


# =============================================================================
# BASELINE 6: Fed-GCC (Liu et al., KBS 2025)
# Fixed Equiangular Tight Frame (ETF) Global Classifier Consensus
# =============================================================================
class FedGCCRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "Fed-GCC", buf_k=2)
        self.etf = make_fixed_etf_matrix(self.num_classes, cfg.latent_dim, self.device)
        self.etf_scale = 8.0
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        with torch.no_grad():
            self.global_model.classifier.weight.copy_(self.etf * self.etf_scale)
            self.global_model.classifier.bias.zero_()
            self.global_model.classifier.weight.requires_grad_(False)
            self.global_model.classifier.bias.requires_grad_(False)
            self.work_model.classifier.weight.copy_(self.etf * self.etf_scale)
            self.work_model.classifier.bias.zero_()
            self.work_model.classifier.weight.requires_grad_(False)
            self.work_model.classifier.bias.requires_grad_(False)
            self.ema_model.load_state_dict(self.global_model.state_dict())
        self.model_history[0] = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}

    def _etf_logits(self, model: ResTabularNet, x: torch.Tensor):
        z = model.encode(x)
        zn = F.normalize(z, dim=1)
        return (zn @ self.etf.T) * self.etf_scale, zn

    @torch.no_grad()
    def predict_probs_and_ood(
        self, X_t: torch.Tensor, prior_shift_adapt: bool = False, need_ood: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.global_model.eval()
        logits, zn = self._etf_logits(self.global_model, X_t)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        if not need_ood:
            return probs, np.zeros(len(probs), dtype=np.float32)
        if self.proto_has.any():
            z = self.global_model.encode(X_t)
            mu = F.normalize(self.proto_mean[self.proto_has], dim=1)
            zn2 = F.normalize(z, dim=1)
            ood = (1.0 - (zn2 @ mu.T).max(dim=1).values).cpu().numpy()
        else:
            ood = (1.0 - probs.max(axis=1)).astype(np.float32)
        return probs, ood

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.classifier.weight.requires_grad_(False)
            model.classifier.bias.requires_grad_(False)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            X_mem, y_mem = self.memory.update_and_sample(ev.client_id, ev.X_batch, ev.y_batch, self.device)
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            with torch.no_grad():
                t_logits, _ = self._etf_logits(self.ema_model, X_mix) if step_idx > 0 else (None, None)

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits, zn = self._etf_logits(model, X_mix[idx])
                    loss = _fast_seen_ce(logits, y_mix[idx], unseen, cw) + 0.35 * F.mse_loss(zn, self.etf[y_mix[idx]])
                    if t_logits is not None:
                        loss = loss + 0.50 * _fast_seen_kl(logits, t_logits[idx], unseen)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, 1.0))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.38, mom_beta=0.0)
            with torch.no_grad():
                self.global_model.classifier.weight.copy_(self.etf * self.etf_scale)
                self.global_model.classifier.bias.zero_()


# =============================================================================
# BASELINE 7: AFCL-CSC (He et al., Displays 2026)
# Sharpness-Aware Minimization (SAM) + Similarity/Staleness Cooperative Async Agg
# =============================================================================
class AFCLCSCRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "AFCL-CSC", buf_k=2)
        self.prev_delta_flat: Optional[torch.Tensor] = None
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 3)

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            X_mem, y_mem = self.memory.update_and_sample(ev.client_id, ev.X_batch, ev.y_batch, self.device)
            X_mix, y_mix, cw = self._prepare_mixed_batch(X_t, y_t, X_mem, y_mem)
            with torch.no_grad():
                t_logits = self.ema_model(X_mix) if step_idx > 0 else None

            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=self.cfg.weight_decay)
            rho = 0.025
            n = len(X_mix)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    xb, yb = X_mix[idx], y_mix[idx]

                    opt.zero_grad()
                    l1 = model(xb)
                    loss1 = _fast_seen_ce(l1, yb, unseen, cw)
                    if t_logits is not None:
                        loss1 = loss1 + 0.55 * _fast_seen_kl(l1, t_logits[idx], unseen)
                    loss1.backward()
                    grad_norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None) + 1e-12)
                    e_ws = {}
                    with torch.no_grad():
                        for nm, p in model.named_parameters():
                            if p.grad is not None:
                                ew = p.grad * (rho / grad_norm)
                                p.add_(ew)
                                e_ws[nm] = ew

                    opt.zero_grad()
                    l2 = model(xb)
                    loss2 = _fast_seen_ce(l2, yb, unseen, cw)
                    if t_logits is not None:
                        loss2 = loss2 + 0.55 * _fast_seen_kl(l2, t_logits[idx], unseen)
                    loss2.backward()
                    with torch.no_grad():
                        for nm, p in model.named_parameters():
                            if nm in e_ws:
                                p.sub_(e_ws[nm])
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            d_sd = _state_diff(model.state_dict(), start_sd)
            tau = max(0, step_idx - ev.start_version)
            sim = 1.0
            if self.prev_delta_flat is not None:
                df = _flatten_sd(d_sd)
                cos = F.cosine_similarity(df.unsqueeze(0), self.prev_delta_flat.unsqueeze(0)).item()
                sim = 0.60 + 0.40 * max(-0.5, cos)
            w_coop = max(0.15, sim * math.exp(-0.04 * tau))
            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, w_coop))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            agg = self._flush_buffer(curr_sd, scale=0.38, mom_beta=0.0)
            self.prev_delta_flat = _flatten_sd(agg).detach().clone()


# =============================================================================
# BASELINE 8: FedProTIP (Cha et al., TMLR 2026)
# Task-Agnostic Strictly Replay-Free FCL via Orthogonal Gradient Projection
# + Stabilized-Encoder Latent Gaussian Prototype Rehearsal (Zero Raw Replay!)
# =============================================================================
class FedProTIPRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "FedProTIP", buf_k=2)
        self.U_basis: Optional[torch.Tensor] = None
        self.server_aux_bytes = float(_model_param_count(self.global_model) * 4 * 2 + 24 * cfg.latent_dim * 4)

    def _project_delta(self, agg: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.U_basis is None:
            return agg
        P = self.U_basis @ self.U_basis.T
        w_key = "classifier.weight"
        agg[w_key] = agg[w_key] - 0.45 * (agg[w_key] @ P)
        return agg

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes + float(self.num_classes * self.cfg.latent_dim * 4)
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            model.train()
            self.ema_model.eval()

            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            self._update_latent_prototypes(X_t, y_t)
            for c in torch.unique(y_t).tolist():
                self.seen_mask[int(c)] = True
            unseen = ~self.seen_mask
            cw = _compute_batch_class_weights(y_t, self.num_classes, power=0.65)
            with torch.no_grad():
                t_logits, t_z = self.ema_model(X_t, return_feat=True) if step_idx > 0 else (None, None)

            # Differential LR: slower encoder once initial structure forms -> keeps latent prototypes aligned (zero replay!)
            enc_lr = 3.5e-3 if step_idx < 10 else 1.2e-3
            opt = torch.optim.AdamW([
                {"params": [p for n, p in model.named_parameters() if "classifier" not in n], "lr": enc_lr},
                {"params": model.classifier.parameters(), "lr": 4.0e-3},
            ], weight_decay=self.cfg.weight_decay)
            n = len(X_t)
            for _ in range(3):
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    logits, z = model(X_t[idx], return_feat=True)
                    loss = _fast_seen_ce(logits, y_t[idx], unseen, cw)
                    if t_logits is not None:
                        loss = loss + 0.70 * _fast_seen_kl(logits, t_logits[idx], unseen) + 0.60 * F.mse_loss(z, t_z[idx])
                    if self.proto_has.any():
                        p_idx = torch.where(self.proto_has)[0]
                        z_syn = self.proto_mean[p_idx].repeat_interleave(12, dim=0)
                        s_syn = torch.sqrt(self.proto_var[p_idx].clamp(min=0.05)).repeat_interleave(12, dim=0)
                        z_syn = z_syn + torch.randn_like(z_syn) * s_syn * 0.6
                        y_syn = p_idx.repeat_interleave(12)
                        loss = loss + 1.35 * _fast_seen_ce(model.classifier(z_syn), y_syn, unseen)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()

            with torch.no_grad():
                model.eval()
                _, z_end = model(X_t, return_feat=True)
                Zc = z_end - z_end.mean(dim=0, keepdim=True)
                _, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
                k_new = min(4, len(S))
                V_new = Vh[:k_new].T
                if self.U_basis is None:
                    self.U_basis = V_new
                else:
                    Q, _ = torch.linalg.qr(torch.cat([self.U_basis, V_new], dim=1))
                    self.U_basis = Q[:, : min(20, Q.shape[1])]

            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, 1.0))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.35, mom_beta=0.0, transform_fn=self._project_delta)


# =============================================================================
# BASELINE 9: Analytic-FCL / AFCL (Tang et al., CVPR Findings 2026)
# Strictly Zero-Replay, Exact Staleness-Invariant Frozen-Backbone Recursive Ridge
# =============================================================================
class AnalyticFCLRunner(BaseMethodRunner):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream, apply_dp: bool = False):
        super().__init__(cfg, stream, "Analytic-FCL-DP" if apply_dp else "Analytic-FCL")
        self.needs_model_history = False
        self.apply_dp = apply_dp
        self.base_trained = False
        self.expand_dim = cfg.analytic_expand_dim  # standard 384-dim analytic expansion buffer
        gen = torch.Generator().manual_seed(cfg.seed + 999)
        self.W_exp = (torch.randn((cfg.latent_dim, self.expand_dim), generator=gen) / math.sqrt(cfg.latent_dim)).to(self.device)
        self.G = torch.zeros((self.expand_dim, self.expand_dim), device=self.device)
        self.C_mat = torch.zeros((self.expand_dim, self.num_classes), device=self.device)
        self.W_ana = torch.zeros((self.expand_dim, self.num_classes), device=self.device)
        self.ana_proto_sum = torch.zeros((self.num_classes, self.expand_dim), device=self.device)
        self.ana_proto_sq = torch.zeros((self.num_classes, self.expand_dim), device=self.device)
        self.ana_proto_cnt = torch.zeros(self.num_classes, device=self.device)
        self.gamma = 0.5
        self.server_aux_bytes = float((self.expand_dim * self.expand_dim + self.expand_dim * self.num_classes) * 4)
        if apply_dp:
            mu_tot = per_release_mu(cfg.epsilon, cfg.delta, cfg.max_record_uses)
            if math.isinf(mu_tot):
                self.noise_cfg = {"mu_tot": float("inf"), "sigma_s": 0.0, "sigma_g": 0.0}
            else:
                # Exact full-slot GDP budget split across G (30%) and C = Phi^T Y (70%)
                self.noise_cfg = {
                    "mu_tot": mu_tot,
                    "sigma_s": 1.0 / (math.sqrt(0.70) * mu_tot),
                    "sigma_g": 1.0 / (math.sqrt(0.30) * mu_tot),
                }
        else:
            self.noise_cfg = None
        self.dp_gen = torch.Generator(device=self.device).manual_seed(cfg.seed * 17 + 3)

    @torch.no_grad()
    def _phi(self, X_t: torch.Tensor) -> torch.Tensor:
        self.global_model.eval()
        _, z = self.global_model(X_t, return_feat=True)
        h = F.relu(z @ self.W_exp)
        norm = torch.linalg.norm(h, dim=1, keepdim=True).clamp(min=1.0)
        return h / norm

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        if not self.base_trained:
            X0 = torch.cat([torch.from_numpy(ev.X_batch) for ev in events], dim=0).to(self.device)
            y0 = torch.cat([torch.from_numpy(ev.y_batch) for ev in events], dim=0).to(self.device)
            self.global_model.train()
            opt = torch.optim.AdamW(self.global_model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
            n0 = len(X0)
            for _ in range(self.cfg.local_epochs * 2):
                perm = torch.randperm(n0, device=self.device)
                for i in range(0, n0, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    loss = F.cross_entropy(self.global_model(X0[idx]), y0[idx])
                    loss.backward()
                    opt.step()
            self.global_model.eval()
            for p in self.global_model.parameters():
                p.requires_grad_(False)
            self.base_trained = True

        gram_bytes = float((self.expand_dim * (self.expand_dim + 1) // 2 + self.expand_dim * self.num_classes) * 2)
        for ev in events:
            self.total_comm_bytes += gram_bytes
            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            Phi = self._phi(X_t)
            Y_oh = F.one_hot(y_t, num_classes=self.num_classes).float()
            dG = Phi.T @ Phi
            dC = Phi.T @ Y_oh
            if self.apply_dp and self.noise_cfg is not None and self.noise_cfg["sigma_g"] > 0:
                dG = dG + sample_symmetric_goe_noise(self.expand_dim, self.noise_cfg["sigma_g"], self.device, self.dp_gen)
                dC = dC + torch.randn(dC.shape, device=self.device, generator=self.dp_gen) * self.noise_cfg["sigma_s"]
            self.G += dG
            self.C_mat += dC
            self.ana_proto_sum += Y_oh.T @ Phi
            self.ana_proto_sq += Y_oh.T @ (Phi.pow(2))
            self.ana_proto_cnt += Y_oh.sum(dim=0)

        A = 0.5 * (self.G + self.G.T) + self.gamma * torch.eye(self.expand_dim, device=self.device)
        self.W_ana = torch.linalg.solve(A, self.C_mat)

    @torch.no_grad()
    def predict_probs_and_ood(
        self, X_t: torch.Tensor, prior_shift_adapt: bool = False, need_ood: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        Phi = self._phi(X_t)
        scores = Phi @ self.W_ana
        probs = F.softmax(scores * 4.0, dim=1).cpu().numpy()
        if not need_ood:
            return probs, np.zeros(len(probs), dtype=np.float32)
        act = self.ana_proto_cnt > 0
        if act.any():
            mu = F.normalize(self.ana_proto_sum[act] / self.ana_proto_cnt[act].unsqueeze(1), dim=1)
            pn = F.normalize(Phi, dim=1)
            ood = (1.0 - (pn @ mu.T).max(dim=1).values).cpu().numpy()
        else:
            ood = (1.0 - probs.max(axis=1)).astype(np.float32)
        return probs, ood


# =============================================================================
# REFERENCE 10: FedAGC-DP (DP-Matched Neural AFCL Baseline, formal (eps, delta)-GDP)
# Exact per-sample clipped DP-GD on each disjoint window (zero raw replay so
# record-level parallel composition holds) + public EMA teacher distillation.
# =============================================================================
class FedAGCDPRunner(_BufferedNeuralBaseline):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "FedAGC-DP", buf_k=2)
        self.dp_gen = torch.Generator(device=self.device).manual_seed(cfg.seed * 29 + 5)
        self.s_steps = 6
        self.clip_c = 2.0
        mu_tot = per_release_mu(cfg.epsilon, cfg.delta, cfg.max_record_uses)
        self.sigma_step = 0.0 if math.isinf(mu_tot) else (math.sqrt(self.s_steps) / mu_tot)

    def _dp_grad_step(
        self,
        model: nn.Module,
        X_t: torch.Tensor,
        y_t: torch.Tensor,
        t_probs: torch.Tensor,
        kd_w: float,
    ) -> Dict[str, torch.Tensor]:
        model.eval()
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())

        def loss_single(p, b, x1, y1, tp1):
            logits = functional_call(model, (p, b), (x1.unsqueeze(0),))
            ce = F.cross_entropy(logits, y1.unsqueeze(0))
            if kd_w > 0.0:
                log_p = F.log_softmax(logits / 2.0, dim=1)
                kl = F.kl_div(log_p, tp1.unsqueeze(0), reduction="batchmean") * 4.0
                return ce + kd_w * kl
            return ce

        per_grads = vmap(func_grad(loss_single), in_dims=(None, None, 0, 0, 0))(
            params, buffers, X_t, y_t, t_probs
        )
        n = X_t.shape[0]
        sq_norms = torch.zeros(n, device=X_t.device)
        for g in per_grads.values():
            sq_norms += g.reshape(n, -1).pow(2).sum(dim=1)
        norms = torch.sqrt(sq_norms.clamp(min=1e-12))
        scales = (self.clip_c / norms).clamp(max=1.0)
        out_grads = {}
        for k, g in per_grads.items():
            view_shape = [n] + [1] * (g.ndim - 1)
            summed = (g * scales.view(*view_shape)).sum(dim=0)
            if self.sigma_step > 0.0:
                noise = torch.randn(summed.shape, device=summed.device, generator=self.dp_gen) * (
                    self.clip_c * self.sigma_step
                )
                summed = summed + noise
            out_grads[k] = summed / float(n)
        return out_grads

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        curr_sd = {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}
        for ev in events:
            self.total_comm_bytes += 2.0 * self.param_fp16_bytes
            start_sd = self.model_history[min(ev.start_version, len(self.model_history) - 1)]
            model = self.work_model
            model.load_state_dict(start_sd)
            X_t = torch.from_numpy(ev.X_batch).to(self.device)
            y_t = torch.from_numpy(ev.y_batch).to(self.device)
            self.ema_model.eval()
            with torch.no_grad():
                t_probs = F.softmax(self.ema_model(X_t) / 2.0, dim=1)
            opt = torch.optim.AdamW(model.parameters(), lr=1.0e-2, weight_decay=self.cfg.weight_decay)
            kd_w = 0.70 if step_idx > 0 else 0.0
            for _ in range(self.s_steps):
                opt.zero_grad()
                gd = self._dp_grad_step(model, X_t, y_t, t_probs, kd_w)
                for n_p, p in model.named_parameters():
                    p.grad = gd[n_p]
                opt.step()
            tau = max(0, step_idx - ev.start_version)
            w_agc = max(0.25, math.exp(-0.025 * tau))
            self.buf_deltas.append(({k: v.detach().clone() for k, v in model.state_dict().items()}, w_agc))

        if len(self.buf_deltas) >= self.buf_k or step_idx == self.cfg.num_server_events - 1:
            self._flush_buffer(curr_sd, scale=0.42, mom_beta=0.0)


# =============================================================================
# REFERENCE 11: Fed-HistGBT (Non-DP Tabular Gradient-Boosted Trees Reference)
# Asynchronous federated tree ensemble with matched M_client=96 local episodic
# cache and sliding window of 20 local HistGradientBoosting models.
# =============================================================================
class FedHistGBTRunner(BaseMethodRunner):
    def __init__(self, cfg: ExperimentConfig, stream: EventDrivenFederatedStream):
        super().__init__(cfg, stream, "Fed-HistGBT")
        self.needs_model_history = False
        self.memory = _ClientEpisodicMemory(cfg.num_clients, m_per_class=max(6, 96 // self.num_classes))
        self.tree_buf: List[HistGradientBoostingClassifier] = []
        self.max_trees = 20
        # Approximate compact serialized tree payload: ~24 KB per 16-iter depth-5 tree ensemble
        self.tree_bytes = float(16 * 32 * 24)
        self.server_aux_bytes = float(self.max_trees * self.tree_bytes)

    def step_server(self, step_idx: int, events: List[ClientArrivalEvent]):
        for ev in events:
            self.total_comm_bytes += self.tree_bytes * 2.0
            X_m, y_m = self.memory.update_and_sample(
                ev.client_id, ev.X_batch, ev.y_batch, torch.device("cpu"), max_sample=256
            )
            if X_m is not None:
                X_tr = np.vstack([ev.X_batch, X_m.numpy()])
                y_tr = np.concatenate([ev.y_batch, y_m.numpy()])
            else:
                X_tr, y_tr = ev.X_batch, ev.y_batch
            clf = HistGradientBoostingClassifier(
                max_iter=16,
                max_depth=5,
                learning_rate=0.10,
                class_weight="balanced",
                random_state=self.cfg.seed + ev.event_idx,
            )
            clf.fit(X_tr, y_tr)
            self.tree_buf.append(clf)
            if len(self.tree_buf) > self.max_trees:
                self.tree_buf.pop(0)

    def predict_probs_and_ood(
        self, X_t: torch.Tensor, prior_shift_adapt: bool = False, need_ood: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_np = X_t.detach().cpu().numpy()
        C = self.num_classes
        if not self.tree_buf:
            probs = np.full((len(X_np), C), 1.0 / C, dtype=np.float32)
            return probs, np.ones(len(X_np), dtype=np.float32)
        prob_sum = np.zeros((len(X_np), C), dtype=np.float64)
        prob_cnt = np.zeros(C, dtype=np.float64)
        for clf in self.tree_buf:
            p = clf.predict_proba(X_np)
            for j, c in enumerate(clf.classes_):
                prob_sum[:, int(c)] += p[:, j]
                prob_cnt[int(c)] += 1.0
        probs = prob_sum / np.maximum(prob_cnt[None, :], 1.0)
        probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        if not need_ood:
            return probs.astype(np.float32), np.zeros(len(X_np), dtype=np.float32)
        # Predictive entropy OOD score for tree ensemble
        p_clip = np.clip(probs, 1e-8, 1.0)
        ent = -np.sum(p_clip * np.log(p_clip), axis=1) / max(math.log(max(C, 2)), 1e-6)
        return probs.astype(np.float32), ent.astype(np.float32)


def build_runner(
    method_name: str,
    cfg: ExperimentConfig,
    stream: EventDrivenFederatedStream,
    track_weyl_audit: bool = False,
) -> BaseMethodRunner:
    if method_name in ("FedSPADE", "FedSPADE (Full)"):
        return FedSPADERunner(cfg, stream, method_name=method_name, track_weyl_audit=track_weyl_audit)
    elif method_name == "FedSPADE (non-DP)":
        cfg_ndp = ExperimentConfig(**{**cfg.__dict__, "epsilon": float("inf")})
        return FedSPADERunner(cfg_ndp, stream, method_name=method_name, track_weyl_audit=track_weyl_audit)
    elif method_name == "w/o Periodic Fourier Basis":
        return FedSPADERunner(cfg, stream, method_name=method_name, use_periodic=False)
    elif method_name == "w/o Multi-Scale Global RFF":
        return FedSPADERunner(cfg, stream, method_name=method_name, use_multiscale_rff=False)
    elif method_name in ("w/o Tempered CB & Wiener-JS Denoising", "w/o Tempered CB & JS Shrinkage", "w/o Tempered Class-Balancing"):
        return FedSPADERunner(cfg, stream, method_name=method_name, use_tempered_cb=False)
    elif method_name in ("w/o First-Moment & Weyl Shrinkage (PSD Clip Only)", "w/o Gavish-Donoho & First-Moment Debiasing"):
        return FedSPADERunner(cfg, stream, method_name=method_name, use_spectral_debias=False, use_psd_cone=True, track_weyl_audit=track_weyl_audit)
    elif method_name == "w/o DP Spectral Debiasing & PSD Cone":
        return FedSPADERunner(cfg, stream, method_name=method_name, use_spectral_debias=False, use_psd_cone=False, track_weyl_audit=track_weyl_audit)
    elif method_name == "w/o Analytic Calibration & Mahalanobis OOD":
        return FedSPADERunner(cfg, stream, method_name=method_name, use_calib_ood=False)
    elif method_name == "C2-AFCL":
        return C2AFCLRunner(cfg, stream)
    elif method_name == "MultiFCL":
        return MultiFCLRunner(cfg, stream)
    elif method_name == "Bregman-OFCL":
        return BregmanOFCLRunner(cfg, stream)
    elif method_name == "FedTA":
        return FedTARunner(cfg, stream)
    elif method_name == "FedAGC":
        return FedAGCRunner(cfg, stream)
    elif method_name == "FedAGC-DP":
        return FedAGCDPRunner(cfg, stream)
    elif method_name == "Fed-GCC":
        return FedGCCRunner(cfg, stream)
    elif method_name == "AFCL-CSC":
        return AFCLCSCRunner(cfg, stream)
    elif method_name == "FedProTIP":
        return FedProTIPRunner(cfg, stream)
    elif method_name == "Analytic-FCL":
        return AnalyticFCLRunner(cfg, stream, apply_dp=False)
    elif method_name == "Analytic-FCL-DP":
        return AnalyticFCLRunner(cfg, stream, apply_dp=True)
    elif method_name == "Fed-HistGBT":
        return FedHistGBTRunner(cfg, stream)
    else:
        raise ValueError(f"Unknown method: {method_name}")
