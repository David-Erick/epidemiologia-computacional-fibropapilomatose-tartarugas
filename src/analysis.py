"""Análise analítica e de estabilidade dinâmica (Keeling & Rohani, Cap. 2 & Box 2.4).

Inclui:
- Cálculo exato de R0 para SIR, SIRS, SEIR, SICR e modelos com mortalidade induzida
- Equilíbrios DFE e endêmico
- Matriz Jacobiana e autovalores (estabilidade contínua Re(Lambda) < 0 e discreta |Lambda| < 1)
- Período natural de oscilações amortecidas T ~ 2*pi*sqrt(A*G) e período exato 2*pi/|Im(Lambda)|
- Tamanho final epidêmico R(inf) via Newton-Raphson (Eq. 2.7)
- Análise espectral (periodograma) da série temporal empírica de 36 anos
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# 1. Razão reprodutiva básica (R0) e tamanho final R(inf)
# ---------------------------------------------------------------------------

def r0_sir(beta: float, gamma: float, mu: float = 0.0) -> float:
    return float(beta / (gamma + mu))


def r0_seir(beta: float, sigma: float, gamma: float, mu: float) -> float:
    return float((beta * sigma) / ((gamma + mu) * (sigma + mu)))


def r0_sicr(
    beta: float, gamma: float, mu: float, q: float, eps: float, Gamma: float
) -> tuple[float, float, float]:
    """Retorna (R0_total, R0_agudo, R0_portador) conforme Sec. 2.6."""
    r0_acute = beta / (gamma + mu)
    r0_carrier = (q * gamma / (gamma + mu)) * (eps * beta / (Gamma + mu))
    return float(r0_acute + r0_carrier), float(r0_acute), float(r0_carrier)


def final_epidemic_size(r0: float, s0: float = 1.0) -> float:
    """Resolve a equação transcendental 1 - R_inf - S0*exp(-R0*R_inf) = 0 (Eq. 2.7)."""
    if r0 * s0 <= 1.0:
        return 0.0
    f = lambda r: 1.0 - r - s0 * np.exp(-r0 * r)
    return float(brentq(f, 1e-12, 1.0 - 1e-12))


# ---------------------------------------------------------------------------
# 2. Equilíbrios e Análise de Estabilidade via Jacobiana (Box 2.4)
# ---------------------------------------------------------------------------

def sir_equilibria_and_stability(beta: float, gamma: float, mu: float) -> dict[str, Any]:
    """Calcula equilíbrios, Jacobiana, autovalores e período natural do SIR com demografia."""
    r0 = r0_sir(beta, gamma, mu)
    # Jacobiana geral do SIR (Box 2.4, p. 31)
    def jac(S: float, I: float) -> np.ndarray:
        return np.array(
            [
                [-beta * I - mu, -beta * S, 0.0],
                [beta * I, beta * S - (mu + gamma), 0.0],
                [0.0, gamma, -mu],
            ],
            dtype=float,
        )

    eigs_dfe = np.linalg.eigvals(jac(1.0, 0.0))
    dfe_stable = bool(np.all(np.real(eigs_dfe) < 0.0))

    res: dict[str, Any] = {
        "R0": r0,
        "dfe": {"S": 1.0, "I": 0.0, "R": 0.0},
        "dfe_eigenvalues": eigs_dfe,
        "dfe_stable": dfe_stable,
        "endemic_feasible": r0 > 1.0,
    }

    if r0 > 1.0:
        S_star = 1.0 / r0
        I_star = (mu / beta) * (r0 - 1.0)
        R_star = 1.0 - S_star - I_star
        J_end = jac(S_star, I_star)
        eigs_end = np.linalg.eigvals(J_end)
        # Autovalor dominante (maior parte real) e componente oscilatório
        imag_parts = np.abs(np.imag(eigs_end))
        max_imag = float(np.max(imag_parts))
        A = 1.0 / (mu * (r0 - 1.0))
        G = 1.0 / (mu + gamma)
        T_approx = float(2.0 * np.pi * np.sqrt(A * G))
        T_exact = float(2.0 * np.pi / max_imag) if max_imag > 1e-10 else np.inf
        res.update(
            {
                "endemic": {"S": S_star, "I": I_star, "R": R_star},
                "endemic_jacobian": J_end,
                "endemic_eigenvalues": eigs_end,
                "endemic_stable": bool(np.all(np.real(eigs_end) < 0.0)),
                "mean_age_infection_A": float(A),
                "generation_G": float(G),
                "natural_period_approx_T": T_approx,
                "natural_period_exact_T": T_exact,
            }
        )
    return res


def sirs_equilibria_and_stability(
    beta: float, gamma: float, mu: float, w: float
) -> dict[str, Any]:
    """Equilíbrio endêmico, Jacobiana, autovalores e período natural do SIRS (Sec. 2.4)."""
    r0 = r0_sir(beta, gamma, mu)

    def jac(S: float, I: float) -> np.ndarray:
        return np.array(
            [
                [-beta * I - mu, -beta * S, w],
                [beta * I, beta * S - (mu + gamma), 0.0],
                [0.0, gamma, -(w + mu)],
            ],
            dtype=float,
        )

    eigs_dfe = np.linalg.eigvals(jac(1.0, 0.0))
    res: dict[str, Any] = {
        "R0": r0,
        "dfe_eigenvalues": eigs_dfe,
        "dfe_stable": bool(np.all(np.real(eigs_dfe) < 0.0)),
        "endemic_feasible": r0 > 1.0,
    }
    if r0 > 1.0:
        S_star = 1.0 / r0
        # De dR/dt = 0 -> R* = gamma*I*/(w+mu); de S*+I*+R* = 1 -> I* = (1 - S*)*(w+mu)/(w+mu+gamma)
        I_star = (1.0 - S_star) * (w + mu) / (w + mu + gamma)
        R_star = 1.0 - S_star - I_star
        J_end = jac(S_star, I_star)
        eigs_end = np.linalg.eigvals(J_end)
        max_imag = float(np.max(np.abs(np.imag(eigs_end))))
        T_exact = float(2.0 * np.pi / max_imag) if max_imag > 1e-10 else np.inf
        A_first = (w + mu + gamma) / ((w + mu) * (beta - gamma - mu))
        res.update(
            {
                "endemic": {"S": S_star, "I": I_star, "R": R_star},
                "endemic_jacobian": J_end,
                "endemic_eigenvalues": eigs_end,
                "endemic_stable": bool(np.all(np.real(eigs_end) < 0.0)),
                "mean_age_first_infection_A": float(A_first),
                "natural_period_exact_T": T_exact,
            }
        )
    return res


def seir_equilibria_and_stability(
    beta: float, sigma: float, gamma: float, mu: float
) -> dict[str, Any]:
    """Equilíbrio endêmico e análise de estabilidade do SEIR (Sec. 2.5)."""
    r0 = r0_seir(beta, sigma, gamma, mu)

    def jac(S: float, I: float) -> np.ndarray:
        return np.array(
            [
                [-beta * I - mu, 0.0, -beta * S, 0.0],
                [beta * I, -(mu + sigma), beta * S, 0.0],
                [0.0, sigma, -(mu + gamma), 0.0],
                [0.0, 0.0, gamma, -mu],
            ],
            dtype=float,
        )

    eigs_dfe = np.linalg.eigvals(jac(1.0, 0.0))
    res: dict[str, Any] = {
        "R0": r0,
        "dfe_eigenvalues": eigs_dfe,
        "dfe_stable": bool(np.all(np.real(eigs_dfe) < 0.0)),
        "endemic_feasible": r0 > 1.0,
    }
    if r0 > 1.0:
        S_star = 1.0 / r0
        I_star = (mu / beta) * (r0 - 1.0)
        E_star = ((mu + gamma) / sigma) * I_star
        R_star = 1.0 - S_star - E_star - I_star
        J_end = jac(S_star, I_star)
        eigs_end = np.linalg.eigvals(J_end)
        max_imag = float(np.max(np.abs(np.imag(eigs_end))))
        A = 1.0 / (mu * (r0 - 1.0))
        G = 1.0 / (mu + gamma) + 1.0 / (mu + sigma)
        res.update(
            {
                "endemic": {"S": S_star, "E": E_star, "I": I_star, "R": R_star},
                "endemic_jacobian": J_end,
                "endemic_eigenvalues": eigs_end,
                "endemic_stable": bool(np.all(np.real(eigs_end) < 0.0)),
                "mean_age_infection_A": float(A),
                "generation_G": float(G),
                "natural_period_approx_T": float(2.0 * np.pi * np.sqrt(A * G)),
                "natural_period_exact_T": float(2.0 * np.pi / max_imag) if max_imag > 1e-10 else np.inf,
            }
        )
    return res


def sicr_equilibria_and_stability(
    beta: float, gamma: float, mu: float, q: float, eps: float, Gamma: float
) -> dict[str, Any]:
    """Equilíbrio endêmico e estabilidade do SICR com portadores (Sec. 2.6)."""
    r0, r0_acute, r0_carrier = r0_sicr(beta, gamma, mu, q, eps, Gamma)

    def jac(S: float, I: float, C: float) -> np.ndarray:
        foi = beta * (I + eps * C)
        return np.array(
            [
                [-foi - mu, -beta * S, -eps * beta * S, 0.0],
                [foi, beta * S - (gamma + mu), eps * beta * S, 0.0],
                [0.0, gamma * q, -(Gamma + mu), 0.0],
                [0.0, gamma * (1.0 - q), Gamma, -mu],
            ],
            dtype=float,
        )

    eigs_dfe = np.linalg.eigvals(jac(1.0, 0.0, 0.0))
    res: dict[str, Any] = {
        "R0": r0,
        "R0_acute": r0_acute,
        "R0_carrier": r0_carrier,
        "dfe_eigenvalues": eigs_dfe,
        "dfe_stable": bool(np.all(np.real(eigs_dfe) < 0.0)),
        "endemic_feasible": r0 > 1.0,
    }
    if r0 > 1.0:
        S_star = 1.0 / r0
        I_star = mu * (1.0 - S_star) / (gamma + mu)
        C_star = gamma * q * I_star / (Gamma + mu)
        R_star = 1.0 - S_star - I_star - C_star
        J_end = jac(S_star, I_star, C_star)
        eigs_end = np.linalg.eigvals(J_end)
        max_imag = float(np.max(np.abs(np.imag(eigs_end))))
        res.update(
            {
                "endemic": {"S": S_star, "I": I_star, "C": C_star, "R": R_star},
                "endemic_eigenvalues": eigs_end,
                "endemic_stable": bool(np.all(np.real(eigs_end) < 0.0)),
                "natural_period_exact_T": float(2.0 * np.pi / max_imag) if max_imag > 1e-10 else np.inf,
            }
        )
    return res


def reed_frost_stability(beta_d: float, mu_d: float) -> dict[str, Any]:
    """Equilíbrio e autovalores no círculo unitário do modelo discreto (Sec. 2.7, p. 47)."""
    I_star = mu_d
    E_star = mu_d
    S_star = mu_d / (1.0 - np.exp(-beta_d * mu_d))
    esc = np.exp(-beta_d * I_star)
    J = np.array(
        [
            [esc, 0.0, -beta_d * S_star * esc],
            [1.0 - esc, 0.0, beta_d * S_star * esc],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    eigs = np.linalg.eigvals(J)
    mod_max = float(np.max(np.abs(eigs)))
    return {
        "S_star": float(S_star),
        "E_star": float(E_star),
        "I_star": float(I_star),
        "feasible": bool(S_star < 1.0),
        "jacobian": J,
        "eigenvalues": eigs,
        "dominant_modulus": mod_max,
        "stable_unit_circle": bool(S_star < 1.0 and mod_max < 1.0),
    }


def mortality_equilibrium_fraction(r0_val: float, rho: float, mode: str) -> float:
    """Fração populacional N*/(nu/mu) no equilíbrio sob mortalidade induzida (Sec. 2.2.1, Fig. 2.8).

    - mode == 'density':   N*/K = [1 + (1 - rho)*(R0 - 1)] / R0   (Eq. 2.32)
    - mode == 'frequency': N*/K = R0 * (1 - rho) / (R0 - rho)     (Eq. 2.35)
    """
    if r0_val <= 1.0:
        return 1.0
    if mode == "density":
        return float((1.0 + (1.0 - rho) * (r0_val - 1.0)) / r0_val)
    if mode == "frequency":
        return float((r0_val * (1.0 - rho)) / (r0_val - rho))
    raise ValueError(f"Modo inválido: {mode}")


# ---------------------------------------------------------------------------
# 3. Análise espectral da série empírica (1983-2018)
# ---------------------------------------------------------------------------

def dominant_empirical_period(years: np.ndarray, prevalence: np.ndarray) -> dict[str, Any]:
    """Calcula o periodograma (FFT) da série anual detrended para identificar ciclos multi-anuais."""
    y = np.asarray(prevalence, dtype=float)
    t = np.asarray(years, dtype=float)
    # Remove tendência linear para isolar oscilações interanuais
    slope, intercept = np.polyfit(t, y, 1)
    detrended = y - (slope * t + intercept)
    n = len(detrended)
    dt = float(np.median(np.diff(t)))
    freqs = np.fft.rfftfreq(n, d=dt)
    power = np.abs(np.fft.rfft(detrended)) ** 2
    # Ignora frequência zero e períodos muito longos (> 20 anos)
    valid = (freqs > 1.0 / 20.0) & (freqs <= 0.5)
    valid_freqs = freqs[valid]
    valid_power = power[valid]
    top_idx = int(np.argmax(valid_power))
    dom_period = float(1.0 / valid_freqs[top_idx])
    return {
        "linear_trend_per_year": float(slope),
        "dominant_period_years": dom_period,
        "freqs": valid_freqs,
        "periods": 1.0 / valid_freqs,
        "power": valid_power,
    }
