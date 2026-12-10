"""
Exact Gaussian Differential Privacy (GDP) calibration for fixed-dimension
full-class-slot unclamped statistics (Theorem 1), First-Moment Debiasing &
Weyl-Calibrated PSD Spectral Shrinkage (Theorem 2B), Empirical-Bayes Spectral
Wiener & Thresholded James-Stein Centroid Denoising with Fast Rank-A Tempered
Precision Solving (Theorem 3), Exact Anisotropic Omega-Weighted Trace Debiasing
(Theorem 4A), and Entropy-Damped Label-Shift EM (Theorem 4B).
"""
import math
from typing import Dict, Tuple
import numpy as np
import torch
from scipy.special import ndtr


def gdp_delta(mu: float, eps: float) -> float:
    """Exact (eps, delta) trade-off of mu-GDP (Balle & Wang 2018; Dong et al. 2022)."""
    if mu <= 0.0:
        return 0.0
    t1 = ndtr(-eps / mu + mu / 2.0)
    t2 = ndtr(-eps / mu - mu / 2.0)
    return float(max(0.0, t1 - math.exp(eps) * t2))


def calibrate_gdp_mu(eps: float, delta: float, tol: float = 1e-10) -> float:
    """Find exact mu_tot > 0 such that mu-GDP satisfies (eps, delta)-DP."""
    if eps is None or eps <= 0.0 or math.isinf(eps):
        return float("inf")
    lo, hi = 1e-6, 50.0
    while gdp_delta(hi, eps) < delta and hi < 1e4:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if gdp_delta(mid, eps) <= delta:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def per_release_mu(eps: float, delta: float, max_record_uses: int = 1) -> float:
    """Per-capsule GDP parameter when every record enters at most R releases (once per release).

    By GDP composition (Dong et al., 2022), R releases of a mu_e-GDP mechanism are sqrt(R)*mu_e-GDP,
    and releases that do not contain the record contribute nothing (parallel composition); hence
    mu_e = mu_tot / sqrt(R) yields stream-level mu_tot-GDP, i.e. (eps, delta)-DP for the whole stream.
    """
    mu_tot = calibrate_gdp_mu(eps, delta)
    if math.isinf(mu_tot):
        return mu_tot
    return mu_tot / math.sqrt(max(1, int(max_record_uses)))


def allocate_spectral_gdp_noise(
    eps: float,
    delta: float,
    alpha_n: float = 0.04,
    alpha_s: float = 0.68,
    alpha_g: float = 0.28,
    max_record_uses: int = 1,
) -> Dict[str, float]:
    """
    SNR-balanced exact squared GDP budget allocation per client arrival under standard
    add/remove record-level adjacency D_e ~ D'_e with ||u_i||_2 = 1 and fixed-dimension
    full-class-slot unclamped uploads across all C classes (Theorem 1):
      - full-slot class counts n in R^C       : l2 sensitivity 1.0  (alpha_n)
      - full-slot class sums S in R^{C x d_r} : Frob. sens.    1.0  (alpha_s)
      - single shared Gram G in R^{d_r x d_r} : Frob. sens.    1.0  (alpha_g)
    Requires alpha_n + alpha_s + alpha_g == 1.0.
    """
    if not math.isclose(alpha_n + alpha_s + alpha_g, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("GDP squared budget fractions must sum to 1.0")
    mu_tot = per_release_mu(eps, delta, max_record_uses)
    if math.isinf(mu_tot):
        return {"mu_tot": float("inf"), "sigma_n": 0.0, "sigma_s": 0.0, "sigma_g": 0.0}
    return {
        "mu_tot": mu_tot,
        "sigma_n": 1.0 / (math.sqrt(alpha_n) * mu_tot),
        "sigma_s": 1.0 / (math.sqrt(alpha_s) * mu_tot),
        "sigma_g": 1.0 / (math.sqrt(alpha_g) * mu_tot),
    }


def sample_symmetric_goe_noise(
    d: int,
    sigma: float,
    device: torch.device,
    generator: torch.Generator = None,
) -> torch.Tensor:
    """Symmetric GOE noise with diag var = sigma^2 and off-diag var = sigma^2 / 2."""
    if sigma <= 0.0:
        return torch.zeros((d, d), device=device, dtype=torch.float32)
    raw = torch.randn((d, d), device=device, dtype=torch.float32, generator=generator)
    return 0.5 * (raw + raw.T) * sigma


def weyl_spectral_debias_psd(
    G_tot: torch.Tensor,
    N_tot: float,
    var_G_tot: float,
    mu_act: torch.Tensor,
    N_act: torch.Tensor,
    var_S_act: torch.Tensor,
    use_psd_cone: bool = True,
    use_spectral_debias: bool = True,
    weyl_shrink_coeff: float = 0.16,
    min_eig: float = 1e-4,
) -> Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """
    Shared-Gram First-Moment Debiasing + Noise-Adaptive Weyl Spectral Shrinkage
    (inspired by Gavish-Donoho bulk-edge denoising) & PSD Cone Projection (Theorem 2B).
    Satisfies exact deterministic perturbation bound |lambda_tilde_j - lambda_j^+| <= 0.75 * tau_MP + min_eig.

    Returns (Sigma_pool, weyl_r, ev_clean, evec_s) so the eigenbasis U is reused
    directly in Stage 3 (Woodbury solve) and Stage 4 (exact anisotropic trace debiasing).
    """
    d = G_tot.shape[0]
    N_safe = max(float(N_tot), 1.0)
    Q_tot = 0.5 * (G_tot + G_tot.T) / N_safe
    pi = N_act / torch.clamp(N_act.sum(), min=1.0)
    B_raw = (mu_act.T * pi.unsqueeze(0)) @ mu_act
    weyl_r = 2.0 * math.sqrt(d) * math.sqrt(max(var_G_tot, 0.0)) / N_safe

    if not use_psd_cone:
        S_raw = 0.5 * ((Q_tot - B_raw) + (Q_tot - B_raw).T)
        ev_r, evec_r = torch.linalg.eigh(S_raw)
        return S_raw, weyl_r, torch.clamp(ev_r, min=min_eig), evec_r

    if not use_spectral_debias:
        S_sym = 0.5 * ((Q_tot - B_raw) + (Q_tot - B_raw).T)
        ev, evec = torch.linalg.eigh(S_sym)
        ev_c = torch.clamp(ev, min=min_eig)
        Sig_p = (evec * ev_c.unsqueeze(0)) @ evec.T
        return 0.5 * (Sig_p + Sig_p.T), weyl_r, ev_c, evec

    # Exact conditional first-moment outer-product bias cancellation: sum_c pi_c * (var_S_c / N_c^2)
    bias_iso = float(torch.sum(pi * (var_S_act / torch.clamp(N_act, min=1.0).pow(2))).item())
    S_raw = Q_tot - B_raw + bias_iso * torch.eye(d, device=G_tot.device, dtype=G_tot.dtype)
    S_sym = 0.5 * (S_raw + S_raw.T)

    ev_s, evec_s = torch.linalg.eigh(S_sym)
    tau_mp = min(weyl_shrink_coeff * weyl_r, 0.30 * float(torch.clamp(ev_s.max(), min=1e-4).item()))
    ev_pos = torch.clamp(ev_s, min=0.0)
    ev_clean = torch.where(
        ev_pos > tau_mp,
        0.5 * (ev_pos + torch.sqrt(torch.clamp(ev_pos.pow(2) - 0.5 * (tau_mp ** 2), min=0.0))),
        ev_pos * 0.25,
    )
    ev_clean = torch.clamp(ev_clean, min=min_eig)
    Sig_p = (evec_s * ev_clean.unsqueeze(0)) @ evec_s.T
    return 0.5 * (Sig_p + Sig_p.T), weyl_r, ev_clean, evec_s


def solve_tempered_debiased_ridge(
    Sigma_pool: torch.Tensor,
    mu_act: torch.Tensor,
    N_act: torch.Tensor,
    var_S_act: torch.Tensor,
    gamma: float,
    beta_cb: float = 0.58,
    wiener_kappa: float = 0.15,
    js_shrink_coeff: float = 0.45,
    js_min_rho: float = 0.45,
    use_tempered_cb: bool = True,
    use_spectral_debias: bool = True,
    ev_clean: torch.Tensor = None,
    evec_s: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Centered Tempered-Class-Balanced + Spectral Wiener & Thresholded James-Stein
    Debiased Analytic Ridge Classifier (Theorem 3), accelerated via exact O(A d^2)
    rank-A Woodbury inversion using the reused eigenbasis U of Sigma_pool.

    Returns (W_act, b_act, w_cls, mu_js, rho_eff, g_cj), where g_cj (A x d_r) holds
    the exact anisotropic per-class, per-eigenmode spectral gains for Theorem 4A.
    """
    A_cnt, d = mu_act.shape
    N_safe = torch.clamp(N_act, min=1.0)
    if use_tempered_cb:
        w_raw = N_safe.pow(1.0 - beta_cb)
        w_cls = w_raw / w_raw.sum()
    else:
        w_cls = N_safe / N_safe.sum()

    mu_bar = torch.sum(w_cls.unsqueeze(1) * mu_act, dim=0)
    d_raw = mu_act - mu_bar.unsqueeze(0)

    # Combined Empirical-Bayes Spectral Wiener + Thresholded James-Stein denoising (DP post-processing)
    if use_tempered_cb and use_spectral_debias and A_cnt > 1 and (ev_clean is not None) and (evec_s is not None):
        proj = d_raw @ evec_s  # (A, d)
        v_c = var_S_act / N_safe.pow(2)
        p_noise = v_c.unsqueeze(1)  # (A, 1)
        b_pow = torch.clamp(
            torch.sum(w_cls.unsqueeze(1) * proj.pow(2), dim=0)
            - torch.sum(w_cls * (1.0 - w_cls) * v_c),
            min=0.0,
        )
        sig_pow = (b_pow + 0.12 * ev_clean).unsqueeze(0)
        h_cj = sig_pow / (sig_pow + wiener_kappa * p_noise + 1e-12)

        noise_sq = float(d) * v_c
        sig_sq = torch.sum(d_raw.pow(2), dim=1).clamp(min=1e-6)
        rho_js = torch.clamp(
            1.0 - js_shrink_coeff * torch.clamp(noise_sq / sig_sq - 0.08, min=0.0),
            min=js_min_rho,
            max=1.0,
        )

        g_cj = h_cj * rho_js.unsqueeze(1)
        mu_js = mu_bar.unsqueeze(0) + (proj * g_cj) @ evec_s.T
        rho_eff = torch.sqrt(torch.mean(g_cj.pow(2), dim=1)).clamp(min=0.1, max=1.0)
    else:
        mu_js = mu_act
        g_cj = torch.ones((A_cnt, d), device=mu_act.device, dtype=mu_act.dtype)
        rho_eff = torch.ones(A_cnt, device=mu_act.device, dtype=mu_act.dtype)

    mu_bar_js = torch.sum(w_cls.unsqueeze(1) * mu_js, dim=0)
    d_mu = mu_js - mu_bar_js.unsqueeze(0)

    # Fast rank-A factor U_B (d x A) such that B_bal = U_B U_B^T exactly
    M = torch.sqrt(w_cls).unsqueeze(1) * d_mu  # (A, d)
    if use_spectral_debias:
        eff_var = (rho_eff.pow(2)) * (var_S_act / N_safe.pow(2))
        bias_b = float(torch.sum(w_cls * (1.0 - w_cls) * eff_var).item())
        G_A = M @ M.T
        G_A = 0.5 * (G_A + G_A.T)
        ev_a, vec_a = torch.linalg.eigh(G_A)
        ev_pos = torch.clamp(ev_a, min=1e-12)
        sqrt_scale = torch.sqrt(torch.clamp(ev_a - bias_b, min=0.0) / ev_pos)
        U_B = (M.T @ vec_a) * sqrt_scale.unsqueeze(0)
    else:
        U_B = M.T

    RHS = d_mu.T * w_cls.unsqueeze(0)

    # Exact rank-A Woodbury solve when Sigma_pool eigenbasis (ev_clean, evec_s) is available and PSD
    if (ev_clean is not None) and (evec_s is not None) and use_spectral_debias:
        inv_d = 1.0 / (ev_clean + gamma)
        RU = torch.cat([RHS, U_B], dim=1)
        Dinv_RU = evec_s @ (inv_d.unsqueeze(1) * (evec_s.T @ RU))
        Dinv_R, Dinv_U = Dinv_RU[:, :A_cnt], Dinv_RU[:, A_cnt:]
        cap = torch.eye(A_cnt, device=mu_act.device, dtype=mu_act.dtype) + U_B.T @ Dinv_U
        Z = torch.linalg.solve(cap, U_B.T @ Dinv_R)
        W_act = Dinv_R - Dinv_U @ Z
    else:
        B_bal = U_B @ U_B.T
        C_total = 0.5 * ((Sigma_pool + B_bal) + (Sigma_pool + B_bal).T)
        mat = C_total + gamma * torch.eye(d, device=mu_act.device)
        try:
            W_act = torch.linalg.solve(mat, RHS)
        except RuntimeError:
            W_act = torch.linalg.lstsq(mat, RHS).solution

    b_act = w_cls - (mu_bar_js @ W_act)
    return W_act, b_act, w_cls, mu_js, rho_eff, g_cj


def compute_anisotropic_trace_debias(
    ev_clean: torch.Tensor,
    gamma_ood,
    g_cj: torch.Tensor,
    w_cls: torch.Tensor,
    var_S_act: torch.Tensor,
    N_act: torch.Tensor,
) -> torch.Tensor:
    """
    Exact Anisotropic Omega-Weighted Quadratic Trace Debiasing (Theorem 4A).

    Because Omega = U diag((ev_j + gamma_j)^{-1}) U^T and the denoised centroid error
    eta_tilde_c = bar_eta + U diag(g_c) U^T (eta_c - bar_eta) commute in the shared
    block-diagonal eigenbasis U, the exact conditional covariance diagonal along mode j
    (including both anisotropic spectral gains g_{c,j} and shared weighted-mean noise bar_eta) is:
      sigma^2_{eta_tilde, c, j} = (g_{c,j} + (1 - g_{c,j}) w_c)^2 * v_c
                                + (1 - g_{c,j})^2 * sum_{a != c} w_a^2 * v_a,
    where v_c = var_S_c / N_c^2, yielding exact trace correction:
      b_{tr, c} = tr(Omega Cov(eta_tilde_c | F_N)) = sum_j sigma^2_{eta_tilde, c, j} / (ev_j + gamma_j).
    Accepts either scalar float or per-mode tensor for gamma_ood.
    """
    v_c = var_S_act / torch.clamp(N_act, min=1.0).pow(2)  # (A,)
    wv_tot = torch.sum((w_cls.pow(2)) * v_c)              # scalar sum_a w_a^2 v_a
    other_wv = torch.clamp(wv_tot - (w_cls.pow(2)) * v_c, min=0.0).unsqueeze(1)  # (A, 1)
    wc_col = w_cls.unsqueeze(1)                           # (A, 1)
    vc_col = v_c.unsqueeze(1)                             # (A, 1)
    sig2_tilde = (g_cj + (1.0 - g_cj) * wc_col).pow(2) * vc_col + (1.0 - g_cj).pow(2) * other_wv
    inv_ev = 1.0 / (ev_clean + gamma_ood)                 # (d_r,)
    return torch.sum(sig2_tilde * inv_ev.unsqueeze(0), dim=1)  # (A,)


def damped_prior_shift_em(
    probs: np.ndarray,
    pi_train: np.ndarray,
    n_iters: int = 15,
    damp: float = 0.70,
) -> np.ndarray:
    """
    Entropy-Regularized Damped Unsupervised Label-Shift EM (Theorem 4B).
    Attenuates prior reweighting smoothly as predictive entropy rises, providing a
    guaranteed posterior total-variation drift contraction bound under covariate or
    open-set shift while preserving strong empirical calibration under label shift.
    """
    probs = np.clip(probs, 1e-8, 1.0)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    C = probs.shape[1]
    pi_tr = np.clip(pi_train, 1e-5, 1.0)
    pi_tr = pi_tr / pi_tr.sum()

    h_mean = float(-np.mean(np.sum(probs * np.log(probs), axis=1)))
    h_norm = np.clip(h_mean / max(math.log(max(C, 2)), 1e-6), 0.0, 1.0)
    eff_damp = float(damp * ((1.0 - h_norm) ** 2.0))

    pi_te = pi_tr.copy()
    for _ in range(n_iters):
        ratio = np.clip(pi_te / pi_tr, 0.35, 2.8)
        q = probs * ratio[None, :]
        q = q / np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)
        pi_new = np.clip(q.mean(axis=0), 1e-4, 1.0)
        pi_new = pi_new / pi_new.sum()
        if np.max(np.abs(pi_new - pi_te)) < 1e-5:
            pi_te = pi_new
            break
        pi_te = pi_new
    pi_final = eff_damp * pi_te + (1.0 - eff_damp) * pi_tr
    ratio = np.clip(pi_final / pi_tr, 0.45, 2.2)
    q = probs * ratio[None, :]
    return q / np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)
