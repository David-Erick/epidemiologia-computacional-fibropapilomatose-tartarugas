"""Experimentos numéricos, análise de sensibilidade, tipping points (R0=1) e intervenções contrafactuais.

Implementa os experimentos computacionais centrais do projeto (Keeling & Rohani Caps. 1-2):
1. Rigor numérico (Box 2.3): Euler grosseiro/médio vs. RK4 vs. RK45 vs. transformação log de Dietz (1976).
2. Mortalidade induzida pela doença (Sec. 2.2.1 / Fig. 2.8): transmissão dependente de frequência vs. densidade.
3. Mapas de sensibilidade 2D e fronteira crítica R0 = 1 (tipping point) no plano (beta, gamma) e em SICR (q, eps).
4. Análise contrafactual de políticas de conservação (Sec. 1.3): reabilitação/isolamento clínico de tartarugas
   com tumores visíveis vs. mitigação ambiental da transmissão (com e sem portadores assintomáticos C).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis import (
    mortality_equilibrium_fraction,
    r0_seir,
    r0_sicr,
    r0_sir,
    seir_equilibria_and_stability,
    sicr_equilibria_and_stability,
    sir_equilibria_and_stability,
)
from src.models import (
    euler_integrate,
    rk4_integrate,
    seir_rhs,
    sicr_rhs,
    sir_demography_rhs,
    sir_dietz_log_rhs,
    solve_ode,
)


def run_numerical_benchmark_box_2_3(
    beta: float, gamma: float, mu: float, t_max: float = 40.0
) -> dict[str, Any]:
    """Compara Euler (dt grande e médio), RK4, RK45 e Dietz log-transformado (Box 2.3)."""
    # Condição inicial próxima a invasão/perturbação (I0 pequeno expõe falhas de Euler)
    y0 = np.array([0.85, 0.01, 0.14], dtype=float)

    t_ref = np.linspace(0.0, t_max, 401)  # dt = 0.10 ano
    y_rk45 = solve_ode(sir_demography_rhs, y0, t_ref, args=(beta, gamma, mu), method="RK45", rtol=1e-10, atol=1e-13)
    y_rk4 = rk4_integrate(sir_demography_rhs, y0, t_ref, args=(beta, gamma, mu))
    u_dietz = solve_ode(
        sir_dietz_log_rhs, np.log(y0[:2]), t_ref, args=(beta, gamma, mu), method="RK45", rtol=1e-10, atol=1e-13
    )
    S_dietz, I_dietz = np.exp(u_dietz[0]), np.exp(u_dietz[1])

    # Euler com passo dt = 0.50 ano e passo grosseiro dt = 0.80 ano (gera oscilações espúrias / violação)
    t_eu_med = np.linspace(0.0, t_max, 81)  # dt = 0.50
    y_eu_med = euler_integrate(sir_demography_rhs, y0, t_eu_med, args=(beta, gamma, mu))
    y_ref_med = solve_ode(sir_demography_rhs, y0, t_eu_med, args=(beta, gamma, mu), method="RK45", rtol=1e-10, atol=1e-13)

    t_eu_coarse = np.linspace(0.0, t_max, 51)  # dt = 0.80
    y_eu_coarse = euler_integrate(sir_demography_rhs, y0, t_eu_coarse, args=(beta, gamma, mu))
    y_ref_coarse = solve_ode(
        sir_demography_rhs, y0, t_eu_coarse, args=(beta, gamma, mu), method="RK45", rtol=1e-10, atol=1e-13
    )

    return {
        "params": {"beta": beta, "gamma": gamma, "mu": mu, "R0": r0_sir(beta, gamma, mu)},
        "t_ref": [float(v) for v in t_ref],
        "S_rk45": [float(v) for v in y_rk45[0]],
        "I_rk45": [float(v) for v in y_rk45[1]],
        "I_rk4": [float(v) for v in y_rk4[1]],
        "S_dietz": [float(v) for v in S_dietz],
        "I_dietz": [float(v) for v in I_dietz],
        "t_euler_med": [float(v) for v in t_eu_med],
        "I_euler_med": [float(v) for v in y_eu_med[1]],
        "t_euler_coarse": [float(v) for v in t_eu_coarse],
        "I_euler_coarse": [float(v) for v in y_eu_coarse[1]],
        "errors_max_abs_I": {
            "dietz_vs_rk45": float(np.max(np.abs(I_dietz - y_rk45[1]))),
            "rk4_dt01_vs_rk45": float(np.max(np.abs(y_rk4[1] - y_rk45[1]))),
            "euler_dt05_vs_rk45": float(np.max(np.abs(y_eu_med[1] - y_ref_med[1]))),
            "euler_dt08_vs_rk45": float(np.max(np.abs(y_eu_coarse[1] - y_ref_coarse[1]))),
        },
        "euler_coarse_min_S": float(np.min(y_eu_coarse[0])),
        "euler_coarse_min_I": float(np.min(y_eu_coarse[1])),
        "dietz_min_I": float(np.min(I_dietz)),
    }


def run_mortality_experiment_sec_2_2_1(r0_sir_cal: float, r0_seir_cal: float) -> dict[str, Any]:
    """Experimento Sec. 2.2.1 (Fig. 2.8): fração populacional N*/K sob frequência vs. densidade."""
    r0_grid = np.linspace(1.0, 12.0, 111)
    rho_levels = [0.25, 0.50, 0.75]
    curves_vs_r0 = {}
    for rho in rho_levels:
        curves_vs_r0[f"rho_{int(rho*100)}"] = {
            "rho": rho,
            "density": [mortality_equilibrium_fraction(float(r), rho, "density") for r in r0_grid],
            "frequency": [mortality_equilibrium_fraction(float(r), rho, "frequency") for r in r0_grid],
        }

    rho_grid = np.linspace(0.0, 0.85, 86)
    vs_rho = {
        "rho_grid": [float(v) for v in rho_grid],
        "sir_calibrated": {
            "R0": r0_sir_cal,
            "density": [mortality_equilibrium_fraction(r0_sir_cal, float(r), "density") for r in rho_grid],
            "frequency": [mortality_equilibrium_fraction(r0_sir_cal, float(r), "frequency") for r in rho_grid],
        },
        "seir_calibrated": {
            "R0": r0_seir_cal,
            "density": [mortality_equilibrium_fraction(r0_seir_cal, float(r), "density") for r in rho_grid],
            "frequency": [mortality_equilibrium_fraction(r0_seir_cal, float(r), "frequency") for r in rho_grid],
        },
    }

    # Destaques numéricos para rho = 0.50 (50% de letalidade em casos severos de FP)
    highlights = {
        "at_rho_50_R0_seir": {
            "R0": r0_seir_cal,
            "rho": 0.50,
            "N_over_K_density": mortality_equilibrium_fraction(r0_seir_cal, 0.50, "density"),
            "N_over_K_frequency": mortality_equilibrium_fraction(r0_seir_cal, 0.50, "frequency"),
            "extra_loss_pp": 100.0
            * (
                mortality_equilibrium_fraction(r0_seir_cal, 0.50, "density")
                - mortality_equilibrium_fraction(r0_seir_cal, 0.50, "frequency")
            ),
        },
        "at_rho_75_R0_seir": {
            "R0": r0_seir_cal,
            "rho": 0.75,
            "N_over_K_density": mortality_equilibrium_fraction(r0_seir_cal, 0.75, "density"),
            "N_over_K_frequency": mortality_equilibrium_fraction(r0_seir_cal, 0.75, "frequency"),
        },
    }

    return {
        "r0_grid": [float(v) for v in r0_grid],
        "curves_vs_r0": curves_vs_r0,
        "curves_vs_rho": vs_rho,
        "highlights": highlights,
    }


def run_tipping_points_and_sensitivity(
    beta_seir: float,
    sigma_seir: float,
    gamma_seir: float,
    mu: float,
) -> dict[str, Any]:
    """Gera superfícies 2D de sensibilidade (beta, gamma) e de portadores SICR (q, eps)."""
    beta_vals = np.linspace(0.05, 4.5, 70)
    gamma_vals = np.linspace(0.05, 1.0, 60)
    R0_mat = np.zeros((len(gamma_vals), len(beta_vals)), dtype=float)
    I_mat = np.zeros((len(gamma_vals), len(beta_vals)), dtype=float)

    for i, g in enumerate(gamma_vals):
        for j, b in enumerate(beta_vals):
            r0_v = r0_seir(float(b), sigma_seir, float(g), mu)
            R0_mat[i, j] = r0_v
            if r0_v > 1.0:
                I_mat[i, j] = (mu / float(b)) * (r0_v - 1.0)
            else:
                I_mat[i, j] = 0.0

    # Fronteira analítica exata R0 = 1 no SEIR: beta_crit(gamma) = (gamma + mu)*(sigma + mu)/sigma
    beta_crit_line = [(float(g) + mu) * (sigma_seir + mu) / sigma_seir for g in gamma_vals]

    # Análise SICR: impacto de portadores crônicos assintomáticos (q, eps) com Gamma = 0.10 /ano
    Gamma_c = 0.10
    q_vals = np.linspace(0.0, 0.60, 41)
    eps_vals = np.linspace(0.0, 0.60, 41)
    # Usa beta_sir equivalente (R0_agudo = R0_seir_cal em q=0)
    r0_base = r0_seir(beta_seir, sigma_seir, gamma_seir, mu)
    beta_sicr_base = r0_base * (gamma_seir + mu)
    R0_sicr_mat = np.zeros((len(eps_vals), len(q_vals)), dtype=float)
    carrier_share_mat = np.zeros((len(eps_vals), len(q_vals)), dtype=float)
    for i, eps in enumerate(eps_vals):
        for j, q in enumerate(q_vals):
            r_tot, r_ac, r_car = r0_sicr(beta_sicr_base, gamma_seir, mu, float(q), float(eps), Gamma_c)
            R0_sicr_mat[i, j] = r_tot
            carrier_share_mat[i, j] = r_car / r_tot if r_tot > 0 else 0.0

    return {
        "beta_gamma_grid": {
            "beta_vals": [float(v) for v in beta_vals],
            "gamma_vals": [float(v) for v in gamma_vals],
            "R0_matrix": R0_mat.tolist(),
            "I_star_matrix": I_mat.tolist(),
            "beta_crit_line": beta_crit_line,
            "calibrated_point": {
                "beta": beta_seir,
                "gamma": gamma_seir,
                "sigma": sigma_seir,
                "mu": mu,
                "R0": r0_base,
            },
        },
        "sicr_carrier_grid": {
            "Gamma": Gamma_c,
            "beta_base": beta_sicr_base,
            "q_vals": [float(v) for v in q_vals],
            "eps_vals": [float(v) for v in eps_vals],
            "R0_matrix": R0_sicr_mat.tolist(),
            "carrier_share_matrix": carrier_share_mat.tolist(),
        },
    }


def run_counterfactual_interventions(
    beta_seir: float,
    sigma_seir: float,
    gamma_seir: float,
    mu: float,
    horizon_years: float = 30.0,
) -> dict[str, Any]:
    """Compara contrafactuais de manejo (Sec. 1.3): reabilitação clínica vs. mitigação ambiental.

    Estratégias avaliadas (no SEIR calibrado e no cenário SICR com portadores assintomáticos):
    1. Linha de base (sem intervenção)
    2. Reabilitação/isolamento clínico moderado (+100% na taxa de remoção clínica gamma_eff = 2*gamma)
       e intensivo (+300%, gamma_eff = 4*gamma, i.e., triagem/reabilitação acelerada)
    3. Mitigação ambiental (redução da taxa de transmissão beta em 50%, 75% e 90%, ex.: saneamento,
       controle de eutrofização costeira e redução de agregação em águas degradadas)
    4. Estratégia combinada (mitigação ambiental 60% + reabilitação clínica +150%)
    """
    t = np.linspace(0.0, horizon_years, 301)
    st_base = seir_equilibria_and_stability(beta_seir, sigma_seir, gamma_seir, mu)
    y0_seir = np.array(
        [
            st_base["endemic"]["S"],
            st_base["endemic"]["E"],
            st_base["endemic"]["I"],
            st_base["endemic"]["R"],
        ],
        dtype=float,
    )

    scenarios_def = [
        ("baseline", "Linha de base (sem intervenção)", 0.0, 1.0),
        ("rehab_2x", "Reabilitação clínica (2× remoção)", 0.0, 2.0),
        ("rehab_4x", "Reabilitação intensiva (4× remoção)", 0.0, 4.0),
        ("env_50", "Mitigação ambiental (-50% beta)", 0.50, 1.0),
        ("env_75", "Mitigação ambiental (-75% beta)", 0.75, 1.0),
        ("env_90", "Mitigação ambiental (-90% beta)", 0.90, 1.0),
        ("combined", "Combinada (-65% beta + 2,5× remoção)", 0.65, 2.5),
    ]

    seir_scenarios = {}
    for key, label, env_red, gamma_mult in scenarios_def:
        b_eff = beta_seir * (1.0 - env_red)
        g_eff = gamma_seir * gamma_mult
        r0_eff = r0_seir(b_eff, sigma_seir, g_eff, mu)
        sol = solve_ode(seir_rhs, y0_seir, t, args=(b_eff, sigma_seir, g_eff, mu))
        seir_scenarios[key] = {
            "label": label,
            "env_reduction": env_red,
            "gamma_multiplier": gamma_mult,
            "R0_eff": r0_eff,
            "eliminates": bool(r0_eff < 1.0),
            "I_initial": float(sol[2, 0]),
            "I_year_10": float(sol[2, 100]),
            "I_year_20": float(sol[2, 200]),
            "I_year_30": float(sol[2, -1]),
            "relative_reduction_yr20_pct": float(100.0 * (1.0 - sol[2, 200] / max(sol[2, 0], 1e-12))),
            "trajectory_I": [float(v) for v in sol[2]],
        }

    # Varredura contínua de eficácia u in [0, 0.95] para curva R0_eff(u):
    # - Mitigação ambiental reduz beta -> (1 - u)*beta
    # - Isolamento clínico captura fração u dos novos sintomáticos / acelera remoção gamma -> gamma / (1 - u)
    # Comparamos em SEIR (sem portadores) e em SICR (portadores q=0.35, eps=0.30, Gamma=0.10 /ano)
    u_grid = np.linspace(0.0, 0.95, 96)
    r0_env_seir = [r0_seir(beta_seir * (1.0 - float(u)), sigma_seir, gamma_seir, mu) for u in u_grid]
    r0_clin_seir = [r0_seir(beta_seir, sigma_seir, gamma_seir / max(1.0 - float(u), 0.02), mu) for u in u_grid]

    # Cenário SICR com portadores assintomáticos (Sec. 2.6 + extensão suboclínica ChHV5):
    # q = fração de portadores assintomáticos (35%), eps = transmissibilidade relativa (30%), Gamma = 0.10 /ano.
    # Calibramos beta_sicr para o mesmo R0 total inicial do SEIR (comparação equitativa):
    #   (a) Via pós-clínica (Keeling & Rohani Eqs. 2.56-2.59): reabilitação clínica adiciona taxa extra
    #       alpha_c = gamma*u/(1-u) que desvia sintomáticos I diretamente para R (reduzindo também fluxo para C).
    #   (b) Via suboclínica (portadores PCR+ sem tumor visível, comum em ChHV5): fração q entra direto em C,
    #       logo R0 = (1-q)*beta/(gamma + alpha_c + mu) + q*eps*beta/(Gamma + mu). Nesse regime, a remoção
    #       clínica pura esbarra no piso irredutível R0_subclin = q*eps*beta/(Gamma + mu).
    q_c, eps_c, Gamma_c = 0.35, 0.30, 0.10
    r0_target = st_base["R0"]
    # Calibração para via pós-clínica (Eqs. 2.56-2.59)
    factor_sicr_post = (1.0 / (gamma_seir + mu)) * (1.0 + q_c * gamma_seir * eps_c / (Gamma_c + mu))
    beta_sicr_post = r0_target / factor_sicr_post
    st_sicr = sicr_equilibria_and_stability(beta_sicr_post, gamma_seir, mu, q_c, eps_c, Gamma_c)

    # Calibração para via suboclínica (fração q entra diretamente em C sem tumor visível)
    factor_sicr_sub = (1.0 - q_c) / (gamma_seir + mu) + (q_c * eps_c) / (Gamma_c + mu)
    beta_sicr_sub = r0_target / factor_sicr_sub
    r0_sub_carrier_floor = float((q_c * eps_c * beta_sicr_sub) / (Gamma_c + mu))

    r0_env_sicr = []
    r0_clin_sicr_post = []
    r0_clin_sicr_subclinical = []
    for u in u_grid:
        u_f = float(u)
        alpha_c = gamma_seir * (u_f / max(1.0 - u_f, 0.02))
        # Mitigação ambiental reduz beta igualmente em todas as vias
        r_e, _, _ = r0_sicr(beta_sicr_post * (1.0 - u_f), gamma_seir, mu, q_c, eps_c, Gamma_c)
        r0_env_sicr.append(r_e)
        # Reabilitação clínica na via pós-clínica (alpha_c retira de I para R sem alimentar C)
        denom_c = gamma_seir + alpha_c + mu
        r_post = (beta_sicr_post / denom_c) * (1.0 + q_c * gamma_seir * eps_c / (Gamma_c + mu))
        r0_clin_sicr_post.append(float(r_post))
        # Reabilitação clínica na via suboclínica (não detecta portadores assintomáticos C)
        r_sub = ((1.0 - q_c) * beta_sicr_sub) / denom_c + r0_sub_carrier_floor
        r0_clin_sicr_subclinical.append(float(r_sub))

    # Encontra limiares críticos u* onde R0_eff = 1
    def _find_threshold(u_arr: np.ndarray, r_arr: list[float]) -> float | None:
        arr = np.asarray(r_arr)
        below = np.where(arr < 1.0)[0]
        if len(below) == 0:
            return None
        idx = int(below[0])
        if idx == 0:
            return 0.0
        # Interpolação linear
        u0, u1 = u_arr[idx - 1], u_arr[idx]
        r0_, r1_ = arr[idx - 1], arr[idx]
        return float(u0 + (1.0 - r0_) * (u1 - u0) / (r1_ - r0_))

    return {
        "t_years": [float(v) for v in t],
        "baseline_R0": float(st_base["R0"]),
        "seir_scenarios": seir_scenarios,
        "effort_curves": {
            "u_grid": [float(v) for v in u_grid],
            "R0_env_seir": r0_env_seir,
            "R0_clin_seir": r0_clin_seir,
            "R0_env_sicr": r0_env_sicr,
            "R0_clin_sicr_post": r0_clin_sicr_post,
            "R0_clin_sicr_undetected": r0_clin_sicr_subclinical,
            "sicr_params": {
                "q": q_c,
                "eps": eps_c,
                "Gamma": Gamma_c,
                "beta_sicr_post": float(beta_sicr_post),
                "beta_sicr_subclinical": float(beta_sicr_sub),
                "R0_acute_base": float(st_sicr["R0_acute"]),
                "R0_carrier_base": float(st_sicr["R0_carrier"]),
                "R0_subclinical_carrier_floor": r0_sub_carrier_floor,
            },
            "critical_effort_u_star": {
                "env_seir": _find_threshold(u_grid, r0_env_seir),
                "clin_seir": _find_threshold(u_grid, r0_clin_seir),
                "env_sicr": _find_threshold(u_grid, r0_env_sicr),
                "clin_sicr_post": _find_threshold(u_grid, r0_clin_sicr_post),
                "clin_sicr_undetected": _find_threshold(u_grid, r0_clin_sicr_subclinical),
            },
        },
    }


def run_all_interventions(project_root: Path, model_results: dict[str, Any] | None = None) -> dict[str, Any]:
    """Executa todos os experimentos numéricos e de políticas, salvando interventions_results.json."""
    proc_dir = project_root / "data" / "processed"
    if model_results is None:
        model_results = json.loads((proc_dir / "model_results.json").read_text(encoding="utf-8"))

    sir_m = model_results["cohort"]["models"]["SIR"]
    seir_m = model_results["cohort"]["models"]["SEIR"]
    mu = float(seir_m["r0"]["mu_type2"])
    beta_sir = float(sir_m["params"]["beta_type2"])
    gamma_sir = float(sir_m["params"]["gamma"])
    beta_seir = float(seir_m["params"]["beta_type2"])
    sigma_seir = float(seir_m["params"]["sigma"])
    gamma_seir = float(seir_m["params"]["gamma"])
    r0_sir_cal = float(sir_m["r0"]["R0_type2"])
    r0_seir_cal = float(seir_m["r0"]["R0_type2"])

    out = {
        "numerical_benchmark": run_numerical_benchmark_box_2_3(beta_sir, gamma_sir, mu),
        "mortality_experiment": run_mortality_experiment_sec_2_2_1(r0_sir_cal, r0_seir_cal),
        "tipping_points": run_tipping_points_and_sensitivity(beta_seir, sigma_seir, gamma_seir, mu),
        "counterfactuals": run_counterfactual_interventions(beta_seir, sigma_seir, gamma_seir, mu),
    }
    (proc_dir / "interventions_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = run_all_interventions(root)
    print("Numerical benchmark max |I - I_ref|:", json.dumps(res["numerical_benchmark"]["errors_max_abs_I"], indent=2))
    print("Mortality highlights:", json.dumps(res["mortality_experiment"]["highlights"], indent=2))
    print("Critical control effort u* (R0=1):", json.dumps(res["counterfactuals"]["effort_curves"]["critical_effort_u_star"], indent=2))
