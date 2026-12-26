"""Testes automatizados de invariantes matemáticos, estabilidade e rigor numérico (Keeling & Rohani Cap. 2)."""

import numpy as np
import pytest

from src.analysis import (
    final_epidemic_size,
    mortality_equilibrium_fraction,
    r0_seir,
    r0_sicr,
    r0_sir,
    reed_frost_stability,
    seir_equilibria_and_stability,
    sicr_equilibria_and_stability,
    sir_equilibria_and_stability,
    sirs_equilibria_and_stability,
)
from src.models import (
    cohort_seir_probs,
    cohort_sicr_probs,
    cohort_sir_probs,
    cohort_sirs_probs,
    euler_integrate,
    reed_frost_discrete_sim,
    rk4_integrate,
    seir_rhs,
    sicr_rhs,
    sir_closed_rhs,
    sir_demography_rhs,
    sir_dietz_log_rhs,
    sir_mortality_dens_rhs,
    sir_mortality_freq_rhs,
    sirs_rhs,
    solve_ode,
)


def test_mass_conservation_and_positivity_all_models():
    t = np.linspace(0.0, 20.0, 201)

    # SIR sem demografia
    y_sir_c = solve_ode(sir_closed_rhs, np.array([0.99, 0.01, 0.0]), t, args=(1.6, 0.5))
    assert np.allclose(y_sir_c.sum(axis=0), 1.0, atol=1e-8)
    assert np.all(y_sir_c >= -1e-12)

    # SIR com demografia
    y_sir = solve_ode(sir_demography_rhs, np.array([0.9, 0.1, 0.0]), t, args=(2.5, 0.5, 0.1))
    assert np.allclose(y_sir.sum(axis=0), 1.0, atol=1e-8)
    assert np.all(y_sir >= -1e-12)

    # SIRS
    y_sirs = solve_ode(sirs_rhs, np.array([0.9, 0.1, 0.0]), t, args=(2.5, 0.5, 0.1, 0.2))
    assert np.allclose(y_sirs.sum(axis=0), 1.0, atol=1e-8)

    # SEIR
    y_seir = solve_ode(seir_rhs, np.array([0.9, 0.05, 0.05, 0.0]), t, args=(3.0, 1.5, 0.5, 0.1))
    assert np.allclose(y_seir.sum(axis=0), 1.0, atol=1e-8)

    # SICR
    y_sicr = solve_ode(
        sicr_rhs, np.array([0.9, 0.1, 0.0, 0.0]), t, args=(2.5, 0.5, 0.1, 0.3, 0.25, 0.1)
    )
    assert np.allclose(y_sicr.sum(axis=0), 1.0, atol=1e-8)


def test_epidemic_burnout_and_final_size_eq_2_7():
    beta, gamma = 1.66, 1.0 / 2.2  # Exemplo real do internato inglês 1978 (Sec. 2.1.1.3)
    r0 = r0_sir(beta, gamma)
    assert pytest.approx(r0, rel=1e-2) == 3.652

    s0 = 760.0 / 763.0
    i0 = 3.0 / 763.0
    t = np.linspace(0.0, 60.0, 601)
    y = solve_ode(sir_closed_rhs, np.array([s0, i0, 0.0]), t, args=(beta, gamma))
    s_inf, i_inf, r_inf = y[:, -1]

    # Epidemic burnout: sempre restam suscetíveis (S_inf > 0) e I_inf -> 0
    assert s_inf > 0.0
    assert i_inf < 1e-6
    # Conferência com solução transcendental Newton-Raphson / Brent (Eq. 2.7)
    r_inf_theory = final_epidemic_size(r0, s0=s0)
    assert pytest.approx(r_inf, abs=1e-3) == r_inf_theory


def test_threshold_transition_at_R0_equals_1():
    gamma, mu = 0.5, 0.1
    # Abaixo do limiar: DFE estável
    below = sir_equilibria_and_stability(beta=0.55, gamma=gamma, mu=mu)
    assert below["R0"] < 1.0
    assert below["dfe_stable"] is True
    assert below["endemic_feasible"] is False

    # Acima do limiar: DFE instável, endêmico viável e estável com oscilações amortecidas
    above = sir_equilibria_and_stability(beta=2.4, gamma=gamma, mu=mu)
    assert above["R0"] == pytest.approx(4.0)
    assert above["dfe_stable"] is False
    assert above["endemic_stable"] is True
    assert above["endemic"]["S"] == pytest.approx(0.25)
    assert above["natural_period_approx_T"] > 0.0

    # SEIR, SIRS e SICR acima do limiar
    assert sirs_equilibria_and_stability(2.4, gamma, mu, w=0.2)["endemic_stable"] is True
    assert seir_equilibria_and_stability(3.0, sigma=2.0, gamma=gamma, mu=mu)["endemic_stable"] is True
    sicr_res = sicr_equilibria_and_stability(2.0, gamma, mu, q=0.3, eps=0.2, Gamma=0.1)
    assert sicr_res["R0"] == pytest.approx(sicr_res["R0_acute"] + sicr_res["R0_carrier"])
    assert sicr_res["endemic_stable"] is True


def test_dietz_log_transform_matches_rk45_and_beats_coarse_euler():
    # Parâmetros próximos ao Box 2.3 (equilíbrio com I* pequeno)
    beta, gamma, mu = 2.4, 0.5, 0.1
    t = np.linspace(0.0, 25.0, 251)
    y0 = np.array([0.5, 0.05, 0.45])

    y_rk45 = solve_ode(sir_demography_rhs, y0, t, args=(beta, gamma, mu), method="RK45")
    y_rk4 = rk4_integrate(sir_demography_rhs, y0, t, args=(beta, gamma, mu))
    u_dietz = solve_ode(
        sir_dietz_log_rhs, np.log(y0[:2]), t, args=(beta, gamma, mu), method="RK45"
    )
    S_dietz, I_dietz = np.exp(u_dietz[0]), np.exp(u_dietz[1])

    assert np.allclose(S_dietz, y_rk45[0], atol=1e-6)
    assert np.allclose(I_dietz, y_rk45[1], atol=1e-6)
    assert np.allclose(y_rk4[1], y_rk45[1], atol=1e-4)

    # Euler grosseiro apresenta erro significativamente maior que RK4/Dietz
    t_coarse = np.linspace(0.0, 25.0, 26)  # dt = 1 ano
    y_euler_coarse = euler_integrate(sir_demography_rhs, y0, t_coarse, args=(beta, gamma, mu))
    y_ref_coarse = solve_ode(sir_demography_rhs, y0, t_coarse, args=(beta, gamma, mu))
    err_euler = np.max(np.abs(y_euler_coarse[1] - y_ref_coarse[1]))
    assert err_euler > 0.01


def test_frequency_vs_density_mortality_impact_fig_2_8():
    # Para alta mortalidade rho e R0 > 1, mass-action (frequency) reduz N* mais que density (Fig. 2.8)
    for r0_val in [2.0, 5.0, 10.0]:
        n_dens = mortality_equilibrium_fraction(r0_val, rho=0.8, mode="density")
        n_freq = mortality_equilibrium_fraction(r0_val, rho=0.8, mode="frequency")
        assert 0.0 < n_freq < n_dens < 1.0

    # Verifica numericamente a convergência das EDOs para as fórmulas analíticas (Eqs. 2.32 e 2.35)
    mu, gamma, nu, rho = 0.1, 0.5, 100.0, 0.5
    K = nu / mu  # 1000
    r0_target = 4.0
    beta_freq = r0_target * (gamma + mu) / (1.0 - rho)
    beta_dens = beta_freq / K

    t = np.linspace(0.0, 200.0, 2001)
    y0 = np.array([800.0, 50.0, 50.0])
    sol_f = solve_ode(sir_mortality_freq_rhs, y0, t, args=(beta_freq, gamma, mu, nu, rho))
    sol_d = solve_ode(sir_mortality_dens_rhs, y0, t, args=(beta_dens, gamma, mu, nu, rho))

    assert pytest.approx(sol_f[:, -1].sum() / K, rel=1e-2) == mortality_equilibrium_fraction(
        r0_target, rho, "frequency"
    )
    assert pytest.approx(sol_d[:, -1].sum() / K, rel=1e-2) == mortality_equilibrium_fraction(
        r0_target, rho, "density"
    )


def test_reed_frost_discrete_stability_unit_circle():
    stab = reed_frost_stability(beta_d=4.0, mu_d=0.05)
    assert stab["feasible"] is True
    assert stab["stable_unit_circle"] is True
    assert 0.9 < stab["dominant_modulus"] < 1.0  # Estabilidade fraca (Fig. 2.12)

    S, E, I = reed_frost_discrete_sim(50, S0=0.95, E0=0.02, I0=0.03, beta_d=4.0, mu_d=0.05)
    assert np.all(S >= 0.0) and np.all(E >= 0.0) and np.all(I >= 0.0)


def test_cohort_models_probability_simplex():
    ages = np.linspace(0.0, 12.0, 25)
    pS, pI, pR = cohort_sir_probs(ages, lam=0.8, gamma=0.4)
    assert np.allclose(pS + pI + pR, 1.0, atol=1e-10)
    assert np.all(pI >= 0.0) and np.max(pI) > 0.3

    pS2, pI2, pR2 = cohort_sirs_probs(ages, lam=0.8, gamma=0.4, w=0.05)
    assert np.allclose(pS2 + pI2 + pR2, 1.0, atol=1e-10)

    pS3, pE3, pI3, pR3 = cohort_seir_probs(ages, lam=0.8, sigma=2.0, gamma=0.4)
    assert np.allclose(pS3 + pE3 + pI3 + pR3, 1.0, atol=1e-10)

    pS4, pI4, pC4, pR4 = cohort_sicr_probs(ages, lam=0.8, gamma=0.4, q=0.2, Gamma=0.2)
    assert np.allclose(pS4 + pI4 + pC4 + pR4, 1.0, atol=1e-10)


def test_vectorized_cohort_matches_matrix_exponential():
    from scipy.linalg import expm

    ages = np.array([0.0, 0.5, 1.5, 3.0, 6.0, 10.0])
    # SIRS vs expm (caso discriminante positivo e negativo)
    for lam, gam, w in [(0.8, 0.2, 0.15), (1.2, 0.5, 0.9)]:
        pS, pI, pR = cohort_sirs_probs(ages, lam=lam, gamma=gam, w=w)
        Q = np.array([[-lam, 0.0, w], [lam, -gam, 0.0], [0.0, gam, -w]])
        y0 = np.array([1.0, 0.0, 0.0])
        for i, a in enumerate(ages):
            ref = expm(Q * a) @ y0
            assert np.allclose([pS[i], pI[i], pR[i]], ref, atol=1e-9)

    # SEIR vs expm
    lam, sig, gam = 1.25, 1.25, 0.18
    pS, pE, pI, pR = cohort_seir_probs(ages, lam=lam, sigma=sig, gamma=gam)
    Q_e = np.array(
        [[-lam, 0.0, 0.0, 0.0], [lam, -sig, 0.0, 0.0], [0.0, sig, -gam, 0.0], [0.0, 0.0, gam, 0.0]]
    )
    y0_e = np.array([1.0, 0.0, 0.0, 0.0])
    for i, a in enumerate(ages):
        ref = expm(Q_e * a) @ y0_e
        assert np.allclose([pS[i], pE[i], pI[i], pR[i]], ref, atol=1e-5)


def test_interventions_and_tipping_point_consistency():
    from src.interventions import (
        run_counterfactual_interventions,
        run_mortality_experiment_sec_2_2_1,
        run_numerical_benchmark_box_2_3,
    )

    bench = run_numerical_benchmark_box_2_3(beta=1.7, gamma=0.17, mu=0.205)
    assert bench["errors_max_abs_I"]["dietz_vs_rk45"] < 1e-6
    assert bench["errors_max_abs_I"]["euler_dt08_vs_rk45"] > bench["errors_max_abs_I"]["rk4_dt01_vs_rk45"]
    assert bench["dietz_min_I"] > 0.0

    mort = run_mortality_experiment_sec_2_2_1(4.54, 7.17)
    assert mort["highlights"]["at_rho_50_R0_seir"]["extra_loss_pp"] > 0.0

    cf = run_counterfactual_interventions(beta_seir=3.2, sigma_seir=1.27, gamma_seir=0.18, mu=0.205)
    assert cf["seir_scenarios"]["env_90"]["eliminates"] is True
    assert cf["seir_scenarios"]["baseline"]["eliminates"] is False
    # Com portadores assintomáticos não detectados, reabilitação clínica pura tem limiar maior ou inatingível
    u_env = cf["effort_curves"]["critical_effort_u_star"]["env_sicr"]
    u_clin = cf["effort_curves"]["critical_effort_u_star"]["clin_sicr_undetected"]
    assert u_env is not None and 0.5 < u_env < 0.95
    assert u_clin is None or u_clin > u_env

