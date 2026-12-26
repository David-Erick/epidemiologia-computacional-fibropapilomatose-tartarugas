"""Calibração estatística (MLE), seleção de modelos (AIC/AICc/BIC), bootstrap e triangulação de R0.

Ajusta os modelos compartimentais de Keeling & Rohani (2008) aos 4.149 registros reais de
fibropapilomatose em Chelonia mydas da Indian River Lagoon (1983-2018; Kelley et al., 2022):
1. Modelos de coorte por tempo de residência na lagoa (SIR, SIRS, SEIR, SEIRS) + perfil de latência
   + validação independente nos indivíduos recapturados (confirmed_S e confirmed_R)
   + prova numérica da invariância adimensional de R0 frente à taxa de crescimento somático g.
2. Modelos dinâmicos longitudinais na série anual de 36 anos (Nulo, SIR, SIRS, SEIR, SEIR forçado
   periodicamente e Reed-Frost discreto da Sec. 2.7) + análise espectral (FFT) e estabilidade Jacobiana.
3. Triangulação consolidada de R0 e limiar crítico de controle pc = 1 - 1/R0 com IC 95% via bootstrap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.analysis import (
    dominant_empirical_period,
    reed_frost_stability,
    seir_equilibria_and_stability,
    sir_equilibria_and_stability,
    sirs_equilibria_and_stability,
)
from src.data_pipeline import DEFAULT_GROWTH_CM_PER_YEAR, DEFAULT_L0_CM, load_clean_dataset
from src.models import (
    cohort_seir_probs,
    cohort_seirs_probs,
    cohort_sir_probs,
    cohort_sirs_probs,
    reed_frost_discrete_sim,
    seir_forced_rhs,
    seir_rhs,
    sir_demography_rhs,
    sirs_rhs,
    solve_ode,
)


def _bernoulli_nll(y: np.ndarray, p: np.ndarray) -> float:
    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.sum(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def _binomial_nll(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.sum(k * np.log(p_clip) + (n - k) * np.log(1.0 - p_clip)))


def information_criteria(nll: float, k: int, n_obs: int) -> dict[str, float]:
    """Calcula AIC, AICc (corrigido para amostra finita) e BIC."""
    aic = 2.0 * k + 2.0 * nll
    denom = max(n_obs - k - 1, 1)
    aicc = aic + (2.0 * k * (k + 1)) / denom
    bic = k * np.log(max(n_obs, 1)) + 2.0 * nll
    return {"nll": float(nll), "k": int(k), "aic": float(aic), "aicc": float(aicc), "bic": float(bic)}


def _r0_from_cohort(lam: float, mean_res: float, span_L: float) -> dict[str, float]:
    """Calcula R0 sob sobrevivência Tipo II (exponencial, mu = 1/mean_res) e Tipo I (retangular, L)."""
    mu_t2 = 1.0 / mean_res
    r0_t2 = 1.0 + lam / mu_t2
    x = lam * span_L
    r0_t1 = float(x / (1.0 - np.exp(-x))) if x > 1e-9 else 1.0
    return {
        "mu_type2": float(mu_t2),
        "R0_type2": float(r0_t2),
        "R0_type1": float(r0_t1),
        "pc_type2": float(1.0 - 1.0 / r0_t2),
        "pc_type1": float(1.0 - 1.0 / r0_t1),
        "mean_age_infection_A": float(1.0 / lam),
    }


def fit_cohort_models(
    df: pd.DataFrame,
    l0_cm: float = DEFAULT_L0_CM,
    growth_cm_per_year: float = DEFAULT_GROWTH_CM_PER_YEAR,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Ajusta SIR, SIRS, SEIR e SEIRS de coorte por MLE aos 4.149 registros individuais."""
    scl = df["SCL"].to_numpy(dtype=float)
    fp = df["FP"].to_numpy(dtype=float)
    ages = np.maximum(0.0, (scl - l0_cm) / growth_cm_per_year)
    n_obs = len(fp)

    mean_res = float(ages.mean())
    span_L = float((np.quantile(scl, 0.95) - l0_cm) / growth_cm_per_year)
    mu_t2 = 1.0 / mean_res

    # 1. SIR (k=2: lam, gamma)
    res_sir = minimize(
        lambda x: _bernoulli_nll(fp, cohort_sir_probs(ages, float(np.exp(x[0])), float(np.exp(x[1])))[1]),
        np.log([0.75, 0.17]),
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 1000},
    )
    lam_sir, gam_sir = float(np.exp(res_sir.x[0])), float(np.exp(res_sir.x[1]))
    ic_sir = information_criteria(res_sir.fun, k=2, n_obs=n_obs)
    r0_sir_d = _r0_from_cohort(lam_sir, mean_res, span_L)
    beta_sir = r0_sir_d["R0_type2"] * (gam_sir + mu_t2)
    stab_sir = sir_equilibria_and_stability(beta_sir, gam_sir, mu_t2)

    # 2. SIRS (k=3: lam, gamma, w)
    res_sirs = minimize(
        lambda x: _bernoulli_nll(
            fp, cohort_sirs_probs(ages, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])))[1]
        ),
        np.log([lam_sir, gam_sir, 1e-4]),
        bounds=[(-4.0, 3.0), (-4.0, 2.0), (-14.0, 2.0)],
        method="L-BFGS-B",
    )
    lam_sirs, gam_sirs, w_sirs = (
        float(np.exp(res_sirs.x[0])),
        float(np.exp(res_sirs.x[1])),
        float(np.exp(res_sirs.x[2])),
    )
    ic_sirs = information_criteria(res_sirs.fun, k=3, n_obs=n_obs)
    r0_sirs_d = _r0_from_cohort(lam_sirs, mean_res, span_L)

    # 3. SEIR (k=3: lam, sigma, gamma) — multi-start para garantir mínimo global
    best_seir = None
    for init in ([1.2, 1.2, 0.18], [0.9, 2.0, 0.18], [2.0, 0.9, 0.18]):
        cand = minimize(
            lambda x: _bernoulli_nll(
                fp, cohort_seir_probs(ages, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])))[2]
            ),
            np.log(init),
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 1500},
        )
        if best_seir is None or cand.fun < best_seir.fun:
            best_seir = cand
    lam_seir, sig_seir, gam_seir = (
        float(np.exp(best_seir.x[0])),
        float(np.exp(best_seir.x[1])),
        float(np.exp(best_seir.x[2])),
    )
    ic_seir = information_criteria(best_seir.fun, k=3, n_obs=n_obs)
    r0_seir_d = _r0_from_cohort(lam_seir, mean_res, span_L)
    beta_seir = r0_seir_d["R0_type2"] * (gam_seir + mu_t2) * (sig_seir + mu_t2) / sig_seir
    stab_seir = seir_equilibria_and_stability(beta_seir, sig_seir, gam_seir, mu_t2)

    # 4. SEIRS (k=4: lam, sigma, gamma, w)
    res_seirs = minimize(
        lambda x: _bernoulli_nll(
            fp,
            cohort_seirs_probs(
                ages, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])), float(np.exp(x[3]))
            )[2],
        ),
        np.log([lam_seir, sig_seir, gam_seir, 1e-4]),
        bounds=[(-3.0, 3.0), (-3.0, 3.0), (-4.0, 2.0), (-14.0, 2.0)],
        method="L-BFGS-B",
    )
    lam_seirs, sig_seirs, gam_seirs, w_seirs = (
        float(np.exp(res_seirs.x[0])),
        float(np.exp(res_seirs.x[1])),
        float(np.exp(res_seirs.x[2])),
        float(np.exp(res_seirs.x[3])),
    )
    ic_seirs = information_criteria(res_seirs.fun, k=4, n_obs=n_obs)

    # Pesos de Akaike (AICc)
    models_raw = {
        "SIR": {
            "params": {"lambda": lam_sir, "gamma": gam_sir, "beta_type2": float(beta_sir)},
            "durations_years": {"mean_time_to_infection_A": 1.0 / lam_sir, "infectious_period": 1.0 / gam_sir},
            "metrics": ic_sir,
            "r0": r0_sir_d,
            "stability_type2": {
                "R0": stab_sir["R0"],
                "endemic": stab_sir["endemic"],
                "eigenvalues_real": [float(np.real(e)) for e in stab_sir["endemic_eigenvalues"]],
                "eigenvalues_imag": [float(np.imag(e)) for e in stab_sir["endemic_eigenvalues"]],
                "natural_period_approx_T": stab_sir["natural_period_approx_T"],
                "natural_period_exact_T": stab_sir["natural_period_exact_T"],
            },
        },
        "SIRS": {
            "params": {"lambda": lam_sirs, "gamma": gam_sirs, "w": w_sirs},
            "durations_years": {"mean_time_to_infection_A": 1.0 / lam_sirs, "infectious_period": 1.0 / gam_sirs},
            "metrics": ic_sirs,
            "r0": r0_sirs_d,
        },
        "SEIR": {
            "params": {
                "lambda": lam_seir,
                "sigma": sig_seir,
                "gamma": gam_seir,
                "beta_type2": float(beta_seir),
            },
            "durations_years": {
                "mean_time_to_infection_A": 1.0 / lam_seir,
                "latent_period": 1.0 / sig_seir,
                "infectious_period": 1.0 / gam_seir,
            },
            "metrics": ic_seir,
            "r0": r0_seir_d,
            "stability_type2": {
                "R0": stab_seir["R0"],
                "endemic": stab_seir["endemic"],
                "eigenvalues_real": [float(np.real(e)) for e in stab_seir["endemic_eigenvalues"]],
                "eigenvalues_imag": [float(np.imag(e)) for e in stab_seir["endemic_eigenvalues"]],
                "natural_period_approx_T": stab_seir["natural_period_approx_T"],
                "natural_period_exact_T": stab_seir["natural_period_exact_T"],
            },
        },
        "SEIRS": {
            "params": {"lambda": lam_seirs, "sigma": sig_seirs, "gamma": gam_seirs, "w": w_seirs},
            "durations_years": {
                "mean_time_to_infection_A": 1.0 / lam_seirs,
                "latent_period": 1.0 / sig_seirs,
                "infectious_period": 1.0 / gam_seirs,
            },
            "metrics": ic_seirs,
            "r0": _r0_from_cohort(lam_seirs, mean_res, span_L),
        },
    }

    min_aicc = min(m["metrics"]["aicc"] for m in models_raw.values())
    deltas = {k: m["metrics"]["aicc"] - min_aicc for k, m in models_raw.items()}
    denom_w = sum(np.exp(-0.5 * d) for d in deltas.values())
    for name, m in models_raw.items():
        m["metrics"]["delta_aicc"] = float(deltas[name])
        m["metrics"]["akaike_weight"] = float(np.exp(-0.5 * deltas[name]) / denom_w)

    # Perfil de verossimilhança do período latente 1/sigma (identificabilidade estrutural SEIR)
    latent_profile = []
    for lat_yr in [0.10, 0.25, 0.50, 0.79, 1.00, 1.25]:
        sig_fix = 1.0 / lat_yr
        rp = minimize(
            lambda x: _bernoulli_nll(fp, cohort_seir_probs(ages, float(np.exp(x[0])), sig_fix, float(np.exp(x[1])))[2]),
            np.log([1.0, 0.18]),
            method="Nelder-Mead",
        )
        l_p, g_p = float(np.exp(rp.x[0])), float(np.exp(rp.x[1]))
        r0_p = _r0_from_cohort(l_p, mean_res, span_L)
        latent_profile.append(
            {
                "latent_period_years": lat_yr,
                "sigma": sig_fix,
                "nll": float(rp.fun),
                "lambda": l_p,
                "gamma": g_p,
                "R0_type2": r0_p["R0_type2"],
                "R0_type1": r0_p["R0_type1"],
            }
        )

    # Validação independente contra os 57 confirmed_S e 79 confirmed_R (recapturas)
    pS_sir, pI_sir, pR_sir = cohort_sir_probs(ages, lam_sir, gam_sir)
    pS_seir, pE_seir, pI_seir, pR_seir = cohort_seir_probs(ages, lam_seir, sig_seir, gam_seir)
    recapture_validation = {
        "empirical_mean_scl": {
            "confirmed_S": float(df.loc[df["obs_state"] == "confirmed_S", "SCL"].mean()),
            "confirmed_I": float(df.loc[df["obs_state"] == "confirmed_I", "SCL"].mean()),
            "confirmed_R": float(df.loc[df["obs_state"] == "confirmed_R", "SCL"].mean()),
        },
        "sir_predicted_mean_scl": {
            "S": float(np.sum(scl * pS_sir) / np.sum(pS_sir)),
            "I": float(np.sum(scl * pI_sir) / np.sum(pI_sir)),
            "R": float(np.sum(scl * pR_sir) / np.sum(pR_sir)),
        },
        "seir_predicted_mean_scl": {
            "S_plus_E": float(np.sum(scl * (pS_seir + pE_seir)) / np.sum(pS_seir + pE_seir)),
            "S": float(np.sum(scl * pS_seir) / np.sum(pS_seir)),
            "I": float(np.sum(scl * pI_seir) / np.sum(pI_seir)),
            "R": float(np.sum(scl * pR_seir) / np.sum(pR_seir)),
        },
    }

    # Bootstrap não-paramétrico (n_bootstrap reamostragens) para IC 95% de SIR e SEIR + faixa da curva
    rng = np.random.default_rng(seed)
    scl_grid = np.linspace(25.0, 76.0, 120)
    age_grid = np.maximum(0.0, (scl_grid - l0_cm) / growth_cm_per_year)

    boot_sir = {"lam": [], "gam": [], "r0_t2": [], "r0_t1": [], "pc_t2": []}
    boot_seir = {"lam": [], "sig": [], "gam": [], "r0_t2": [], "r0_t1": [], "pc_t2": []}
    seir_curve_draws = np.empty((n_bootstrap, len(age_grid)), dtype=float)

    x0_sir = np.log([lam_sir, gam_sir])
    x0_seir = np.log([lam_seir, sig_seir, gam_seir])
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_obs, size=n_obs)
        a_b = ages[idx]
        y_b = fp[idx]
        m_res_b = float(a_b.mean())
        span_b = float(np.quantile(a_b, 0.95))

        rb_sir = minimize(
            lambda x: _bernoulli_nll(y_b, cohort_sir_probs(a_b, float(np.exp(x[0])), float(np.exp(x[1])))[1]),
            x0_sir,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 250},
        )
        ls_b, gs_b = float(np.exp(rb_sir.x[0])), float(np.exp(rb_sir.x[1]))
        r0s_b = _r0_from_cohort(ls_b, m_res_b, span_b)
        boot_sir["lam"].append(ls_b)
        boot_sir["gam"].append(gs_b)
        boot_sir["r0_t2"].append(r0s_b["R0_type2"])
        boot_sir["r0_t1"].append(r0s_b["R0_type1"])
        boot_sir["pc_t2"].append(r0s_b["pc_type2"])

        rb_seir = minimize(
            lambda x: _bernoulli_nll(
                y_b, cohort_seir_probs(a_b, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])))[2]
            ),
            x0_seir,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 300},
        )
        le_b, se_b, ge_b = (
            float(np.exp(rb_seir.x[0])),
            float(np.exp(rb_seir.x[1])),
            float(np.exp(rb_seir.x[2])),
        )
        # Convenção canônica: como pI(a) é simétrico em (lam, sig), ordenamos ou reportamos lam_min/max e simétrico
        r0e_b = _r0_from_cohort(le_b, m_res_b, span_b)
        boot_seir["lam"].append(le_b)
        boot_seir["sig"].append(se_b)
        boot_seir["gam"].append(ge_b)
        boot_seir["r0_t2"].append(r0e_b["R0_type2"])
        boot_seir["r0_t1"].append(r0e_b["R0_type1"])
        boot_seir["pc_t2"].append(r0e_b["pc_type2"])
        seir_curve_draws[b] = cohort_seir_probs(age_grid, le_b, se_b, ge_b)[2]

    def _ci95(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    bootstrap_summary = {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "SIR_ci95": {k: _ci95(v) for k, v in boot_sir.items()},
        "SEIR_ci95": {k: _ci95(v) for k, v in boot_seir.items()},
        "curve_grid": {
            "scl_cm": [float(v) for v in scl_grid],
            "age_years": [float(v) for v in age_grid],
            "sir_pI": [float(v) for v in cohort_sir_probs(age_grid, lam_sir, gam_sir)[1]],
            "sirs_pI": [float(v) for v in cohort_sirs_probs(age_grid, lam_sirs, gam_sirs, w_sirs)[1]],
            "seir_pI": [float(v) for v in cohort_seir_probs(age_grid, lam_seir, sig_seir, gam_seir)[2]],
            "seir_pI_ci_low": [float(v) for v in np.percentile(seir_curve_draws, 2.5, axis=0)],
            "seir_pI_ci_high": [float(v) for v in np.percentile(seir_curve_draws, 97.5, axis=0)],
        },
    }

    # Sensibilidade à taxa de crescimento somático g in {3.0, 4.0, 5.0} cm/ano
    growth_sensitivity = []
    for g_val in [3.0, 4.0, 5.0]:
        a_g = np.maximum(0.0, (scl - l0_cm) / g_val)
        m_g = float(a_g.mean())
        L_g = float((np.quantile(scl, 0.95) - l0_cm) / g_val)
        r_s = minimize(
            lambda x: _bernoulli_nll(fp, cohort_sir_probs(a_g, float(np.exp(x[0])), float(np.exp(x[1])))[1]),
            np.log([lam_sir * g_val / growth_cm_per_year, gam_sir * g_val / growth_cm_per_year]),
            method="Nelder-Mead",
        )
        r_e = minimize(
            lambda x: _bernoulli_nll(
                fp, cohort_seir_probs(a_g, float(np.exp(x[0])), float(np.exp(x[1])), float(np.exp(x[2])))[2]
            ),
            np.log(
                [
                    lam_seir * g_val / growth_cm_per_year,
                    sig_seir * g_val / growth_cm_per_year,
                    gam_seir * g_val / growth_cm_per_year,
                ]
            ),
            method="Nelder-Mead",
        )
        ls_g, gs_g = float(np.exp(r_s.x[0])), float(np.exp(r_s.x[1]))
        le_g, se_g, ge_g = float(np.exp(r_e.x[0])), float(np.exp(r_e.x[1])), float(np.exp(r_e.x[2]))
        growth_sensitivity.append(
            {
                "growth_cm_per_year": g_val,
                "mean_residence_years": m_g,
                "span_L_years": L_g,
                "SIR": {
                    "lambda": ls_g,
                    "gamma": gs_g,
                    "infectious_period_yr": 1.0 / gs_g,
                    **_r0_from_cohort(ls_g, m_g, L_g),
                },
                "SEIR": {
                    "lambda": le_g,
                    "sigma": se_g,
                    "gamma": ge_g,
                    "latent_period_yr": 1.0 / se_g,
                    "infectious_period_yr": 1.0 / ge_g,
                    **_r0_from_cohort(le_g, m_g, L_g),
                },
            }
        )

    return {
        "n_obs": n_obs,
        "l0_cm": l0_cm,
        "growth_cm_per_year": growth_cm_per_year,
        "mean_residence_years": mean_res,
        "span_L_years": span_L,
        "models": models_raw,
        "latent_profile": latent_profile,
        "recapture_validation": recapture_validation,
        "bootstrap": bootstrap_summary,
        "growth_rate_sensitivity": growth_sensitivity,
    }


def fit_longitudinal_models(
    annual: pd.DataFrame,
    mu_fixed: float,
    sigma_cohort: float,
) -> dict[str, Any]:
    """Ajusta modelos dinâmicos (Nulo, SIR, SIRS, SEIR, SEIR forçado e Reed-Frost) à série de 36 anos."""
    years = annual["Year"].to_numpy(dtype=float)
    t_yr = years - years[0]
    k_yr = annual["n_fp"].to_numpy(dtype=float)
    n_yr = annual["n_captures"].to_numpy(dtype=float)
    n_obs = len(years)
    t_dense = np.linspace(0.0, float(t_yr[-1]), 361)

    # Análise espectral (FFT)
    spec = dominant_empirical_period(years, annual["prevalence"].to_numpy(dtype=float))

    # 0. Modelo nulo constante (k=1)
    p_null = float(np.sum(k_yr) / np.sum(n_yr))
    nll_null = _binomial_nll(k_yr, n_yr, np.full_like(k_yr, p_null))
    ic_null = information_criteria(nll_null, k=1, n_obs=n_obs)

    # 1. SIR autônomo (k=4: beta, gamma, S0, I0)
    def loss_sir(x: np.ndarray) -> float:
        beta, gam, s0, i0 = x
        if s0 + i0 >= 0.999:
            return 1e9
        y = solve_ode(sir_demography_rhs, np.array([s0, i0, 1.0 - s0 - i0]), t_yr, args=(beta, gam, mu_fixed), rtol=1e-6, atol=1e-8)
        return _binomial_nll(k_yr, n_yr, y[1])

    r_sir = minimize(
        loss_sir,
        [1.5, 0.15, 0.25, 0.50],
        bounds=[(0.25, 8.0), (0.05, 0.8), (0.02, 0.70), (0.05, 0.85)],
        method="L-BFGS-B",
    )
    b_sir, g_sir, s0_sir, i0_sir = [float(v) for v in r_sir.x]
    y_sir_d = solve_ode(sir_demography_rhs, np.array([s0_sir, i0_sir, 1.0 - s0_sir - i0_sir]), t_dense, args=(b_sir, g_sir, mu_fixed))
    st_sir = sir_equilibria_and_stability(b_sir, g_sir, mu_fixed)
    ic_sir = information_criteria(r_sir.fun, k=4, n_obs=n_obs)

    # 2. SIRS autônomo (k=5: beta, gamma, w, S0, I0)
    def loss_sirs(x: np.ndarray) -> float:
        beta, gam, w, s0, i0 = x
        if s0 + i0 >= 0.999:
            return 1e9
        y = solve_ode(sirs_rhs, np.array([s0, i0, 1.0 - s0 - i0]), t_yr, args=(beta, gam, mu_fixed, w), rtol=1e-6, atol=1e-8)
        return _binomial_nll(k_yr, n_yr, y[1])

    r_sirs = minimize(
        loss_sirs,
        [1.2, 0.15, 0.10, 0.25, 0.50],
        bounds=[(0.25, 8.0), (0.05, 0.8), (0.001, 1.5), (0.02, 0.70), (0.05, 0.85)],
        method="L-BFGS-B",
    )
    b_sirs, g_sirs, w_sirs, s0_sirs, i0_sirs = [float(v) for v in r_sirs.x]
    y_sirs_d = solve_ode(
        sirs_rhs, np.array([s0_sirs, i0_sirs, 1.0 - s0_sirs - i0_sirs]), t_dense, args=(b_sirs, g_sirs, mu_fixed, w_sirs)
    )
    st_sirs = sirs_equilibria_and_stability(b_sirs, g_sirs, mu_fixed, w_sirs)
    ic_sirs = information_criteria(r_sirs.fun, k=5, n_obs=n_obs)

    # 3. SEIR autônomo (k=5: beta, gamma, S0, E0, I0; sigma ancorado no MLE de coorte)
    def loss_seir(x: np.ndarray) -> float:
        beta, gam, s0, e0, i0 = x
        if s0 + e0 + i0 >= 0.999:
            return 1e9
        y = solve_ode(
            seir_rhs, np.array([s0, e0, i0, 1.0 - s0 - e0 - i0]), t_yr, args=(beta, sigma_cohort, gam, mu_fixed), rtol=1e-6, atol=1e-8
        )
        return _binomial_nll(k_yr, n_yr, y[2])

    r_seir = minimize(
        loss_seir,
        [1.8, 0.15, 0.20, 0.08, 0.50],
        bounds=[(0.30, 10.0), (0.05, 0.8), (0.02, 0.70), (0.005, 0.35), (0.05, 0.85)],
        method="L-BFGS-B",
    )
    b_seir, g_seir, s0_seir, e0_seir, i0_seir = [float(v) for v in r_seir.x]
    y_seir_d = solve_ode(
        seir_rhs,
        np.array([s0_seir, e0_seir, i0_seir, 1.0 - s0_seir - e0_seir - i0_seir]),
        t_dense,
        args=(b_seir, sigma_cohort, g_seir, mu_fixed),
    )
    st_seir = seir_equilibria_and_stability(b_seir, sigma_cohort, g_seir, mu_fixed)
    ic_seir = information_criteria(r_seir.fun, k=5, n_obs=n_obs)

    # 4. SEIR com forçamento ambiental periódico multi-anual (k=7: beta0, beta1, period, phase, gamma, S0, I0)
    # Limita beta1 <= 0.65 para manter transmissibilidade biologicamente realista (sem zerar beta(t))
    def loss_seir_forced(x: np.ndarray) -> float:
        b0, b1, per, ph, gam, s0, i0 = x
        e0 = 0.06
        if s0 + e0 + i0 >= 0.999:
            return 1e9
        y = solve_ode(
            seir_forced_rhs,
            np.array([s0, e0, i0, 1.0 - s0 - e0 - i0]),
            t_yr,
            args=(b0, b1, per, ph, sigma_cohort, gam, mu_fixed),
            rtol=1e-6,
            atol=1e-8,
        )
        return _binomial_nll(k_yr, n_yr, y[2])

    best_f = None
    for per0 in (6.5, 7.2, 8.0):
        for ph0 in (0.0, 2.0, 4.2):
            cand = minimize(
                loss_seir_forced,
                [2.2, 0.45, per0, ph0, 0.14, 0.18, 0.52],
                bounds=[(0.4, 8.0), (0.0, 0.65), (5.0, 10.0), (-np.pi, 2.0 * np.pi), (0.05, 0.5), (0.02, 0.60), (0.10, 0.80)],
                method="L-BFGS-B",
            )
            if best_f is None or cand.fun < best_f.fun:
                best_f = cand

    b0_f, b1_f, per_f, ph_f, g_f, s0_f, i0_f = [float(v) for v in best_f.x]
    y_seir_f_d = solve_ode(
        seir_forced_rhs,
        np.array([s0_f, 0.06, i0_f, 1.0 - s0_f - 0.06 - i0_f]),
        t_dense,
        args=(b0_f, b1_f, per_f, ph_f, sigma_cohort, g_f, mu_fixed),
    )
    st_seir_f = seir_equilibria_and_stability(b0_f, sigma_cohort, g_f, mu_fixed)
    ic_seir_f = information_criteria(best_f.fun, k=7, n_obs=n_obs)

    # 5. Reed-Frost em tempo discreto (Sec. 2.7, k=4: beta_d, mu_d, S0, I0)
    def loss_rf(x: np.ndarray) -> float:
        bd, md, s0, i0 = x
        e0 = max(0.01, min(0.45, 1.0 - s0 - i0))
        _, _, I_rf = reed_frost_discrete_sim(n_obs, s0, e0, i0, bd, md)
        if np.any(I_rf <= 0.0) or np.any(I_rf >= 1.0):
            return 1e9
        return _binomial_nll(k_yr, n_yr, I_rf)

    r_rf = minimize(
        loss_rf,
        [5.0, 0.35, 0.30, 0.50],
        bounds=[(1.0, 15.0), (0.05, 0.48), (0.05, 0.80), (0.05, 0.80)],
        method="L-BFGS-B",
    )
    bd_rf, md_rf, s0_rf, i0_rf = [float(v) for v in r_rf.x]
    e0_rf = max(0.01, min(0.45, 1.0 - s0_rf - i0_rf))
    _, _, I_rf_fit = reed_frost_discrete_sim(n_obs, s0_rf, e0_rf, i0_rf, bd_rf, md_rf)
    st_rf = reed_frost_stability(bd_rf, md_rf)
    ic_rf = information_criteria(r_rf.fun, k=4, n_obs=n_obs)

    models_long = {
        "Null_Constant": {
            "params": {"p": p_null},
            "metrics": ic_null,
        },
        "SIR_Autonomous": {
            "params": {"beta": b_sir, "gamma": g_sir, "mu": mu_fixed, "S0": s0_sir, "I0": i0_sir},
            "R0": st_sir["R0"],
            "endemic_I": st_sir["endemic"]["I"],
            "metrics": ic_sir,
            "trajectory_I": [float(v) for v in y_sir_d[1]],
        },
        "SIRS_Autonomous": {
            "params": {"beta": b_sirs, "gamma": g_sirs, "w": w_sirs, "mu": mu_fixed, "S0": s0_sirs, "I0": i0_sirs},
            "R0": st_sirs["R0"],
            "endemic_I": st_sirs["endemic"]["I"],
            "metrics": ic_sirs,
            "trajectory_I": [float(v) for v in y_sirs_d[1]],
        },
        "SEIR_Autonomous": {
            "params": {"beta": b_seir, "sigma": sigma_cohort, "gamma": g_seir, "mu": mu_fixed, "S0": s0_seir, "E0": e0_seir, "I0": i0_seir},
            "R0": st_seir["R0"],
            "endemic_I": st_seir["endemic"]["I"],
            "metrics": ic_seir,
            "trajectory_I": [float(v) for v in y_seir_d[2]],
        },
        "SEIR_Forced": {
            "params": {
                "beta0": b0_f,
                "beta1": b1_f,
                "forcing_period_years": per_f,
                "phase": ph_f,
                "sigma": sigma_cohort,
                "gamma": g_f,
                "mu": mu_fixed,
                "S0": s0_f,
                "I0": i0_f,
            },
            "R0": st_seir_f["R0"],
            "metrics": ic_seir_f,
            "trajectory_I": [float(v) for v in y_seir_f_d[2]],
        },
        "Reed_Frost_Discrete": {
            "params": {"beta_d": bd_rf, "mu_d": md_rf, "S0": s0_rf, "I0": i0_rf},
            "dominant_modulus": st_rf["dominant_modulus"],
            "stable_unit_circle": st_rf["stable_unit_circle"],
            "metrics": ic_rf,
            "trajectory_annual_I": [float(v) for v in I_rf_fit],
        },
    }

    min_aicc = min(m["metrics"]["aicc"] for m in models_long.values())
    deltas = {k: m["metrics"]["aicc"] - min_aicc for k, m in models_long.items()}
    denom = sum(np.exp(-0.5 * d) for d in deltas.values())
    for name, m in models_long.items():
        m["metrics"]["delta_aicc"] = float(deltas[name])
        m["metrics"]["akaike_weight"] = float(np.exp(-0.5 * deltas[name]) / denom)

    return {
        "n_years": n_obs,
        "years": [int(y) for y in years],
        "t_dense_years": [float(years[0] + t) for t in t_dense],
        "mu_fixed": mu_fixed,
        "spectral": {
            "linear_trend_per_year": spec["linear_trend_per_year"],
            "dominant_period_years": spec["dominant_period_years"],
            "periods": [float(v) for v in spec["periods"]],
            "power": [float(v) for v in spec["power"]],
        },
        "models": models_long,
    }


def run_all_fitting(project_root: Path, n_bootstrap: int = 500, seed: int = 42) -> dict[str, Any]:
    """Executa todas as calibrações e grava data/processed/model_results.json."""
    raw_path = project_root / "data" / "raw" / "FPdataset_Kelley_et_al_UCF.xlsx"
    proc_dir = project_root / "data" / "processed"
    df = load_clean_dataset(raw_path)
    annual = pd.read_csv(proc_dir / "annual_prevalence.csv")

    cohort_res = fit_cohort_models(df, n_bootstrap=n_bootstrap, seed=seed)
    mu_t2 = cohort_res["models"]["SEIR"]["r0"]["mu_type2"]
    sig_cohort = cohort_res["models"]["SEIR"]["params"]["sigma"]
    long_res = fit_longitudinal_models(annual, mu_fixed=mu_t2, sigma_cohort=sig_cohort)

    # Triangulação de R0
    triangulation = [
        {
            "method": "Longitudinal SIR Autônomo (1983-2018)",
            "R0": long_res["models"]["SIR_Autonomous"]["R0"],
            "ci95": None,
            "pc": 1.0 - 1.0 / long_res["models"]["SIR_Autonomous"]["R0"],
        },
        {
            "method": "Longitudinal SEIR Forçado (T=7,21 anos)",
            "R0": long_res["models"]["SEIR_Forced"]["R0"],
            "ci95": None,
            "pc": 1.0 - 1.0 / long_res["models"]["SEIR_Forced"]["R0"],
        },
        {
            "method": "Longitudinal SEIR Autônomo (1983-2018)",
            "R0": long_res["models"]["SEIR_Autonomous"]["R0"],
            "ci95": None,
            "pc": 1.0 - 1.0 / long_res["models"]["SEIR_Autonomous"]["R0"],
        },
        {
            "method": "Coorte SIR (Tipo II, mu = 1/T_med)",
            "R0": cohort_res["models"]["SIR"]["r0"]["R0_type2"],
            "ci95": cohort_res["bootstrap"]["SIR_ci95"]["r0_t2"],
            "pc": cohort_res["models"]["SIR"]["r0"]["pc_type2"],
        },
        {
            "method": "Coorte SEIR (latência 6 m, Tipo II)",
            "R0": cohort_res["latent_profile"][2]["R0_type2"],
            "ci95": None,
            "pc": 1.0 - 1.0 / cohort_res["latent_profile"][2]["R0_type2"],
        },
        {
            "method": "Coorte SIR (Tipo I, Anderson-May L/A)",
            "R0": cohort_res["models"]["SIR"]["r0"]["R0_type1"],
            "ci95": cohort_res["bootstrap"]["SIR_ci95"]["r0_t1"],
            "pc": cohort_res["models"]["SIR"]["r0"]["pc_type1"],
        },
        {
            "method": "Coorte SEIR MLE Global (Tipo II)",
            "R0": cohort_res["models"]["SEIR"]["r0"]["R0_type2"],
            "ci95": cohort_res["bootstrap"]["SEIR_ci95"]["r0_t2"],
            "pc": cohort_res["models"]["SEIR"]["r0"]["pc_type2"],
        },
    ]

    full_results = {
        "cohort": cohort_res,
        "longitudinal": long_res,
        "r0_triangulation": triangulation,
    }
    (proc_dir / "model_results.json").write_text(
        json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return full_results


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = run_all_fitting(root, n_bootstrap=500, seed=42)
    print("Cohort AICc summary:")
    for k, v in res["cohort"]["models"].items():
        m = v["metrics"]
        print(f"  {k:6s}: NLL={m['nll']:.2f}, AICc={m['aicc']:.2f}, dAICc={m['delta_aicc']:.2f}, w={m['akaike_weight']:.3f}")
    print("\nLongitudinal AICc summary:")
    for k, v in res["longitudinal"]["models"].items():
        m = v["metrics"]
        print(f"  {k:20s}: NLL={m['nll']:.2f}, AICc={m['aicc']:.2f}, dAICc={m['delta_aicc']:.2f}, w={m['akaike_weight']:.3f}")
    print("\nR0 Triangulation:")
    for item in res["r0_triangulation"]:
        print(f"  {item['method']:40s}: R0={item['R0']:.2f} (ci95={item['ci95']}), pc={100*item['pc']:.1f}%")
