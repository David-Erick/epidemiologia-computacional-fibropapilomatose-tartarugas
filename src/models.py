"""Modelos compartimentais de Keeling & Rohani (2008), Capítulos 1 e 2.

Convenção de notação fiel ao livro-texto:
- Proporções populacionais: S, E, I, C, R (soma = 1)
- Números absolutos (população N variável sob mortalidade induzida): X, Y, Z (N = X + Y + Z)
- Parâmetros:
  - beta: taxa de transmissão
  - gamma: taxa de recuperação / regressão tumoral (1/gamma = período infeccioso médio)
  - mu: taxa per capita de recrutamento/emigração ou mortalidade natural (1/mu = residência média)
  - nu: fluxo absoluto de recrutamento juvenil (capacidade de suporte K = nu / mu)
  - sigma: taxa de progressão latente E -> I (1/sigma = período latente)
  - w: taxa de perda de imunidade / recidiva R -> S (SIRS)
  - q, eps, Gamma: fração que vira portador crônico C, transmissibilidade relativa e saída de C (SICR)
  - rho: probabilidade clínica de mortalidade induzida pela doença (m = [rho/(1-rho)]*(gamma+mu))
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# 1. Modelos em proporções (Keeling & Rohani, Secs. 2.1, 2.4, 2.5, 2.6, Box 2.3)
# ---------------------------------------------------------------------------

def sir_closed_rhs(t: float, y: np.ndarray, beta: float, gamma: float) -> np.ndarray:
    """SIR sem demografia (Eqs. 2.1-2.3)."""
    S, I, R = y
    dS = -beta * S * I
    dI = beta * S * I - gamma * I
    dR = gamma * I
    return np.array([dS, dI, dR], dtype=float)


def sir_demography_rhs(
    t: float, y: np.ndarray, beta: float, gamma: float, mu: float
) -> np.ndarray:
    """SIR com demografia/recrutamento constante (Eqs. 2.13-2.15)."""
    S, I, R = y
    dS = mu - beta * S * I - mu * S
    dI = beta * S * I - (gamma + mu) * I
    dR = gamma * I - mu * R
    return np.array([dS, dI, dR], dtype=float)


def sir_dietz_log_rhs(
    t: float, y: np.ndarray, beta: float, gamma: float, mu: float
) -> np.ndarray:
    """SIR com demografia em variáveis log-transformadas de Dietz (1976) (Box 2.3).

    x_hat = ln(S), y_hat = ln(I). Garante positividade estrita e elimina
    oscilações numéricas espúrias quando I* é pequeno.
    """
    x_hat, y_hat = y
    dx = mu * np.exp(-x_hat) - beta * np.exp(y_hat) - mu
    dy = beta * np.exp(x_hat) - mu - gamma
    return np.array([dx, dy], dtype=float)


def sirs_rhs(
    t: float, y: np.ndarray, beta: float, gamma: float, mu: float, w: float
) -> np.ndarray:
    """SIRS com imunidade temporária / perda de imunidade à taxa w (Eqs. 2.46-2.48)."""
    S, I, R = y
    dS = mu + w * R - beta * S * I - mu * S
    dI = beta * S * I - (gamma + mu) * I
    dR = gamma * I - (w + mu) * R
    return np.array([dS, dI, dR], dtype=float)


def seir_rhs(
    t: float, y: np.ndarray, beta: float, sigma: float, gamma: float, mu: float
) -> np.ndarray:
    """SEIR com período latente 1/sigma (Eqs. 2.49-2.52)."""
    S, E, I, R = y
    dS = mu - (beta * I + mu) * S
    dE = beta * S * I - (mu + sigma) * E
    dI = sigma * E - (mu + gamma) * I
    dR = gamma * I - mu * R
    return np.array([dS, dE, dI, dR], dtype=float)


def seir_dietz_log_rhs(
    t: float, y: np.ndarray, beta: float, sigma: float, gamma: float, mu: float
) -> np.ndarray:
    """SEIR em variáveis log-transformadas (extensão direta do Box 2.3)."""
    uS, uE, uI = y
    S = np.exp(uS)
    E = np.exp(uE)
    I = np.exp(uI)
    duS = mu / S - beta * I - mu
    duE = beta * S * I / E - (mu + sigma)
    duI = sigma * E / I - (mu + gamma)
    return np.array([duS, duE, duI], dtype=float)


def sicr_rhs(
    t: float,
    y: np.ndarray,
    beta: float,
    gamma: float,
    mu: float,
    q: float,
    eps: float,
    Gamma: float,
) -> np.ndarray:
    """SICR com estado portador crônico/assintomático C (Eqs. 2.56-2.59)."""
    S, I, C, R = y
    foi = beta * (I + eps * C)
    dS = mu - foi * S - mu * S
    dI = foi * S - (gamma + mu) * I
    dC = gamma * q * I - (Gamma + mu) * C
    dR = gamma * (1.0 - q) * I + Gamma * C - mu * R
    return np.array([dS, dI, dC, dR], dtype=float)


def sirs_seasonal_rhs(
    t: float,
    y: np.ndarray,
    beta0: float,
    beta1: float,
    phase: float,
    gamma: float,
    mu: float,
    w: float,
) -> np.ndarray:
    """SIRS com forçamento sazonal senoidal em beta(t) = beta0*(1 + beta1*cos(2*pi*t - phase))."""
    S, I, R = y
    beta_t = beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * t - phase))
    dS = mu + w * R - beta_t * S * I - mu * S
    dI = beta_t * S * I - (gamma + mu) * I
    dR = gamma * I - (w + mu) * R
    return np.array([dS, dI, dR], dtype=float)


def seir_forced_rhs(
    t: float,
    y: np.ndarray,
    beta0: float,
    beta1: float,
    period: float,
    phase: float,
    sigma: float,
    gamma: float,
    mu: float,
) -> np.ndarray:
    """SEIR com forçamento ambiental/climático periódico beta(t) = beta0*(1 + beta1*cos(2*pi*t/T - phase))."""
    S, E, I, R = y
    beta_t = max(0.0, beta0 * (1.0 + beta1 * np.cos(2.0 * np.pi * t / period - phase)))
    dS = mu - (beta_t * I + mu) * S
    dE = beta_t * S * I - (mu + sigma) * E
    dI = sigma * E - (mu + gamma) * I
    dR = gamma * I - mu * R
    return np.array([dS, dE, dI, dR], dtype=float)


# ---------------------------------------------------------------------------
# 2. Mortalidade induzida pela doença (Sec. 2.2.1): Frequência vs. Densidade
# ---------------------------------------------------------------------------

def sir_mortality_freq_rhs(
    t: float, y: np.ndarray, beta: float, gamma: float, mu: float, nu: float, rho: float
) -> np.ndarray:
    """SIR com mortalidade induzida (prob. rho) e transmissão dependente de frequência (beta*X*Y/N)."""
    X, Y, Z = y
    N = max(X + Y + Z, 1e-12)
    rem = (gamma + mu) / (1.0 - rho)
    dX = nu - beta * X * Y / N - mu * X
    dY = beta * X * Y / N - rem * Y
    dZ = gamma * Y - mu * Z
    return np.array([dX, dY, dZ], dtype=float)


def sir_mortality_dens_rhs(
    t: float, y: np.ndarray, beta: float, gamma: float, mu: float, nu: float, rho: float
) -> np.ndarray:
    """SIR com mortalidade induzida (prob. rho) e transmissão dependente de densidade (beta*X*Y)."""
    X, Y, Z = y
    rem = (gamma + mu) / (1.0 - rho)
    dX = nu - beta * X * Y - mu * X
    dY = beta * X * Y - rem * Y
    dZ = gamma * Y - mu * Z
    return np.array([dX, dY, dZ], dtype=float)


# ---------------------------------------------------------------------------
# 3. Modelo em Tempo Discreto — Reed-Frost (Sec. 2.7, com sinal corrigido na Eq. 2.60)
# ---------------------------------------------------------------------------

def reed_frost_discrete_sim(
    n_steps: int,
    S0: float,
    E0: float,
    I0: float,
    beta_d: float,
    mu_d: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulação do modelo discreto determinístico (Eqs. 2.60-2.62 corrigidas).

    S_{t+1} = mu_d + S_t * exp(-beta_d * I_t)
    E_{t+1} = S_t * (1 - exp(-beta_d * I_t))
    I_{t+1} = E_t
    """
    S = np.zeros(n_steps, dtype=float)
    E = np.zeros(n_steps, dtype=float)
    I = np.zeros(n_steps, dtype=float)
    S[0], E[0], I[0] = S0, E0, I0
    for t in range(n_steps - 1):
        esc = np.exp(-beta_d * I[t])
        S[t + 1] = mu_d + S[t] * esc
        E[t + 1] = S[t] * (1.0 - esc)
        I[t + 1] = E[t]
    return S, E, I


# ---------------------------------------------------------------------------
# 4. Integradores numéricos (Box 2.3): Euler, RK4 explícito e SciPy RK45/Radau
# ---------------------------------------------------------------------------

def euler_integrate(
    rhs: Callable[..., np.ndarray],
    y0: np.ndarray,
    t_eval: np.ndarray,
    args: tuple = (),
) -> np.ndarray:
    """Integração explícita de Euler (ordem O(dt)) para demonstração do Box 2.3."""
    y = np.zeros((len(y0), len(t_eval)), dtype=float)
    y[:, 0] = y0
    for i in range(len(t_eval) - 1):
        dt = t_eval[i + 1] - t_eval[i]
        y[:, i + 1] = y[:, i] + dt * rhs(t_eval[i], y[:, i], *args)
    return y


def rk4_integrate(
    rhs: Callable[..., np.ndarray],
    y0: np.ndarray,
    t_eval: np.ndarray,
    args: tuple = (),
) -> np.ndarray:
    """Integrador Runge-Kutta clássico de 4ª ordem (RK4, padrão do livro Keeling & Rohani)."""
    y = np.zeros((len(y0), len(t_eval)), dtype=float)
    y[:, 0] = y0
    for i in range(len(t_eval) - 1):
        t = t_eval[i]
        dt = t_eval[i + 1] - t
        yi = y[:, i]
        k1 = rhs(t, yi, *args)
        k2 = rhs(t + 0.5 * dt, yi + 0.5 * dt * k1, *args)
        k3 = rhs(t + 0.5 * dt, yi + 0.5 * dt * k2, *args)
        k4 = rhs(t + dt, yi + dt * k3, *args)
        y[:, i + 1] = yi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def solve_ode(
    rhs: Callable[..., np.ndarray],
    y0: np.ndarray,
    t_eval: np.ndarray,
    args: tuple = (),
    method: str = "RK45",
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> np.ndarray:
    """Resolve sistema de EDOs com SciPy solve_ivp."""
    sol = solve_ivp(
        lambda t, y: rhs(t, y, *args),
        (float(t_eval[0]), float(t_eval[-1])),
        np.asarray(y0, dtype=float),
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Falha na integração numérica ({method}): {sol.message}")
    return sol.y


# ---------------------------------------------------------------------------
# 5. Modelos de Coorte por Idade/Tempo de Residência na Lagoa (Sec. 2.1.2.4 & 2.8.2)
#    Para uma força de infecção endêmica constante lam = beta * I*, descrevem as
#    probabilidades (p_S(a), p_I(a), p_R(a)) de uma tartaruga com tempo de residência a.
# ---------------------------------------------------------------------------

def cohort_sir_probs(
    ages: np.ndarray, lam: float, gamma: float, p_i0: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solução analítica exata da coorte SIR sob força de infecção endêmica constante lam."""
    a = np.maximum(0.0, np.asarray(ages, dtype=float))
    p_s0 = 1.0 - p_i0
    pS = p_s0 * np.exp(-lam * a)
    if abs(lam - gamma) < 1e-7:
        pI = (p_i0 + p_s0 * lam * a) * np.exp(-gamma * a)
    else:
        pI = p_i0 * np.exp(-gamma * a) + p_s0 * (lam / (lam - gamma)) * (
            np.exp(-gamma * a) - np.exp(-lam * a)
        )
    pR = np.clip(1.0 - pS - pI, 0.0, 1.0)
    return np.clip(pS, 0.0, 1.0), np.clip(pI, 0.0, 1.0), pR


def cohort_sirs_probs(
    ages: np.ndarray, lam: float, gamma: float, w: float, p_i0: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solução analítica vetorizada exata de coorte SIRS sob força de infecção constante lam."""
    a = np.maximum(0.0, np.asarray(ages, dtype=float))
    if w < 1e-9:
        return cohort_sir_probs(a, lam, gamma, p_i0=p_i0)
    # Autovalores não nulos da matriz geradora 3x3: r^2 + tr*r + det = 0
    tr = lam + gamma + w
    det = lam * gamma + lam * w + gamma * w
    disc = tr * tr - 4.0 * det
    S_inf = (gamma * w) / det
    I_inf = (lam * w) / det
    s0 = 1.0 - p_i0
    i0 = p_i0
    # Derivadas iniciais: dS/da(0) = -lam*s0; dI/da(0) = lam*s0 - gamma*i0
    ds0 = -lam * s0
    di0 = lam * s0 - gamma * i0

    if disc >= 0.0:
        sq = np.sqrt(disc)
        r1 = 0.5 * (-tr + sq)
        r2 = 0.5 * (-tr - sq)
        if abs(r1 - r2) < 1e-7:
            r2 = r1 - 1e-7
        e1 = np.exp(r1 * a)
        e2 = np.exp(r2 * a)
        c1_i = (di0 - r2 * (i0 - I_inf)) / (r1 - r2)
        c2_i = (i0 - I_inf) - c1_i
        pI = I_inf + c1_i * e1 + c2_i * e2

        c1_s = (ds0 - r2 * (s0 - S_inf)) / (r1 - r2)
        c2_s = (s0 - S_inf) - c1_s
        pS = S_inf + c1_s * e1 + c2_s * e2
    else:
        alpha = -0.5 * tr
        omega = 0.5 * np.sqrt(-disc)
        ea = np.exp(alpha * a)
        cos_w = np.cos(omega * a)
        sin_w = np.sin(omega * a)

        A_i = i0 - I_inf
        B_i = (di0 - alpha * A_i) / omega
        pI = I_inf + ea * (A_i * cos_w + B_i * sin_w)

        A_s = s0 - S_inf
        B_s = (ds0 - alpha * A_s) / omega
        pS = S_inf + ea * (A_s * cos_w + B_s * sin_w)

    pS = np.clip(pS, 0.0, 1.0)
    pI = np.clip(pI, 0.0, 1.0)
    pR = np.clip(1.0 - pS - pI, 0.0, 1.0)
    tot = np.maximum(pS + pI + pR, 1e-12)
    return pS / tot, pI / tot, pR / tot


def cohort_seir_probs(
    ages: np.ndarray, lam: float, sigma: float, gamma: float, p_i0: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solução analítica vetorizada exata de coorte SEIR sob força de infecção constante lam."""
    a = np.maximum(0.0, np.asarray(ages, dtype=float))
    s0 = 1.0 - p_i0
    # Regularização suave caso duas taxas coincidam numericamente
    sig = sigma if abs(sigma - lam) > 1e-6 else lam + 1e-6
    gam = gamma
    if abs(gam - lam) <= 1e-6:
        gam = lam + 2e-6
    if abs(gam - sig) <= 1e-6:
        gam = sig + 1e-6

    e_l = np.exp(-lam * a)
    e_s = np.exp(-sig * a)
    e_g = np.exp(-gam * a)

    pS = s0 * e_l
    pE = s0 * (lam / (sig - lam)) * (e_l - e_s)
    c_l = (lam * sig) / ((sig - lam) * (gam - lam))
    c_s = (lam * sig) / ((lam - sig) * (gam - sig))
    c_g = (lam * sig) / ((lam - gam) * (sig - gam))
    pI = p_i0 * e_g + s0 * (c_l * e_l + c_s * e_s + c_g * e_g)
    pR = 1.0 - pS - pE - pI

    pS = np.clip(pS, 0.0, 1.0)
    pE = np.clip(pE, 0.0, 1.0)
    pI = np.clip(pI, 0.0, 1.0)
    pR = np.clip(pR, 0.0, 1.0)
    tot = np.maximum(pS + pE + pI + pR, 1e-12)
    return pS / tot, pE / tot, pI / tot, pR / tot


def cohort_seirs_probs(
    ages: np.ndarray, lam: float, sigma: float, gamma: float, w: float, p_i0: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probabilidades (pS, pE, pI, pR) de coorte SEIRS sob força de infecção constante lam."""
    if w < 1e-9:
        return cohort_seir_probs(ages, lam, sigma, gamma, p_i0=p_i0)
    from scipy.linalg import expm

    a = np.maximum(0.0, np.asarray(ages, dtype=float))
    u_ages, inv = np.unique(np.round(a, 4), return_inverse=True)
    Q = np.array(
        [
            [-lam, 0.0, 0.0, w],
            [lam, -sigma, 0.0, 0.0],
            [0.0, sigma, -gamma, 0.0],
            [0.0, 0.0, gamma, -w],
        ],
        dtype=float,
    )
    y0 = np.array([1.0 - p_i0, 0.0, p_i0, 0.0], dtype=float)
    out = np.empty((4, len(u_ages)), dtype=float)
    for idx, age in enumerate(u_ages):
        out[:, idx] = expm(Q * age) @ y0
    out = np.clip(out, 0.0, 1.0)
    out /= np.maximum(out.sum(axis=0, keepdims=True), 1e-12)
    return out[0, inv], out[1, inv], out[2, inv], out[3, inv]


def cohort_sicr_probs(
    ages: np.ndarray,
    lam: float,
    gamma: float,
    q: float,
    Gamma: float,
    p_i0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Probabilidades (pS, pI, pC, pR) de coorte SICR sob força de infecção constante lam.

    Nota: portadores C não exibem tumores visíveis na captura (observados como FP = 0),
    enquanto I representa a doença clínica visível (FP = 1).
    """
    from scipy.linalg import expm

    a = np.maximum(0.0, np.asarray(ages, dtype=float))
    Q = np.array(
        [
            [-lam, 0.0, 0.0, 0.0],
            [lam, -gamma, 0.0, 0.0],
            [0.0, gamma * q, -Gamma, 0.0],
            [0.0, gamma * (1.0 - q), Gamma, 0.0],
        ],
        dtype=float,
    )
    y0 = np.array([1.0 - p_i0, p_i0, 0.0, 0.0], dtype=float)
    out = np.empty((4, len(a)), dtype=float)
    for idx, age in enumerate(a):
        out[:, idx] = expm(Q * age) @ y0
    out = np.clip(out, 0.0, 1.0)
    out /= np.maximum(out.sum(axis=0, keepdims=True), 1e-12)
    return out[0], out[1], out[2], out[3]
