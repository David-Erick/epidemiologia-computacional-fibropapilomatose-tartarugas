"""Geração das 5 figuras científicas em qualidade de publicação (PDF vetorial + PNG 300 DPI).

Paleta acessível a daltônicos (Okabe-Ito / Viridis), rótulos em português com formatação
numérica consistente e estilo limpo compatível com Nature Scientific Reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models import seir_rhs, solve_ode

# Paleta Okabe-Ito
NAVY = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#777777"

SEASON_PT = {
    "Spring": "Primavera",
    "Summer": "Verão",
    "Fall": "Outono",
    "Winter": "Inverno",
}


def _pt(val: float, dec: int = 1, math: bool = False) -> str:
    """Formata número com separador decimal vírgula (padrão PT-BR)."""
    sep = "{,}" if math else ","
    return f"{val:.{dec}f}".replace(".", sep)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1_empirical_overview(
    annual: pd.DataFrame,
    seasonal: pd.DataFrame,
    scl_prof: pd.DataFrame,
    summary: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 1: Panorama empírico dos 36 anos (1983-2018, N=4.149 capturas)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7))

    # (a) Série temporal anual 1983-2018
    ax = axes[0]
    yr = annual["Year"].to_numpy()
    prev = 100.0 * annual["prevalence"].to_numpy()
    lo = 100.0 * annual["ci_low"].to_numpy()
    hi = 100.0 * annual["ci_high"].to_numpy()

    ax.fill_between(yr, lo, hi, color=SKY, alpha=0.25, label="IC 95% (Wilson)")
    ax.plot(yr, prev, "-o", color=NAVY, lw=1.6, ms=3.2, label="Prevalência anual")
    mean_p = 100.0 * summary["mean_annual_prevalence"]
    ax.axhline(mean_p, color=DARK, ls="--", lw=1.0, alpha=0.8, label=f"Média ({_pt(mean_p)}%)")

    y_min = summary["min_annual_prevalence"]["year"]
    v_min = 100.0 * summary["min_annual_prevalence"]["value"]
    y_max = summary["max_annual_prevalence"]["year"]
    v_max = 100.0 * summary["max_annual_prevalence"]["value"]
    ax.annotate(
        f"{y_min}: {_pt(v_min)}%",
        xy=(y_min, v_min),
        xytext=(y_min + 2.8, v_min - 11.5),
        fontsize=7.3,
        color=VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9),
    )
    ax.annotate(
        f"{y_max}: {_pt(v_max)}%",
        xy=(y_max, v_max),
        xytext=(y_max - 11.5, v_max + 11.0),
        fontsize=7.3,
        color=VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9),
    )
    ax.set_title("(a) Série temporal anual (1983–2018)")
    ax.set_xlabel("Ano de amostragem")
    ax.set_ylabel("Prevalência de FP (%)")
    ax.set_ylim(10, 94)
    ax.set_xlim(1982, 2019)
    ax.legend(loc="upper right", fontsize=6.9)

    # (b) Heterogeneidade sazonal
    ax = axes[1]
    s_labels = [SEASON_PT[s] for s in seasonal["Season"].astype(str)]
    s_prev = 100.0 * seasonal["prevalence"].to_numpy()
    s_err_lo = s_prev - 100.0 * seasonal["ci_low"].to_numpy()
    s_err_hi = 100.0 * seasonal["ci_high"].to_numpy() - s_prev
    colors_s = [TEAL, AMBER, VERMILION, NAVY]
    x_pos = np.arange(len(s_labels))
    bars = ax.bar(x_pos, s_prev, width=0.58, color=colors_s, alpha=0.88, edgecolor=DARK, lw=0.6)
    ax.errorbar(x_pos, s_prev, yerr=[s_err_lo, s_err_hi], fmt="none", ecolor=DARK, elinewidth=1.1, capsize=3.5)
    for bar, val, n_c in zip(bars, s_prev, seasonal["n_captures"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 4.3,
            f"{_pt(val)}%\n(n={int(n_c)})",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    chi2_s = summary["seasonal_chi2"]["statistic"]
    ax.text(
        0.04,
        0.93,
        f"$\\chi^2 = {_pt(chi2_s, 2, math=True)}$, gl = 3\n$p = 3{{,}}9 \\times 10^{{-9}}$",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"),
    )
    ax.set_title("(b) Prevalência por estação do ano")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(s_labels)
    ax.set_ylabel("Prevalência de FP (%)")
    ax.set_ylim(0, 82)

    # (c) Curva de coorte por classe de tamanho (SCLbinned) + recapturas S/I/R
    ax = axes[2]
    scl_mid = scl_prof["mean_scl"].to_numpy()
    c_prev = 100.0 * scl_prof["prevalence"].to_numpy()
    c_err_lo = c_prev - 100.0 * scl_prof["ci_low"].to_numpy()
    c_err_hi = 100.0 * scl_prof["ci_high"].to_numpy() - c_prev

    ax.errorbar(
        scl_mid,
        c_prev,
        yerr=[c_err_lo, c_err_hi],
        fmt="-s",
        color=NAVY,
        lw=1.6,
        ms=4.4,
        capsize=3,
        label="Prevalência observada (IC 95%)",
    )
    s_mean = summary["scl_by_state"]["confirmed_S"]["mean"]
    i_mean = summary["scl_by_state"]["confirmed_I"]["mean"]
    r_mean = summary["scl_by_state"]["confirmed_R"]["mean"]
    ax.axvline(s_mean, color=TEAL, ls=":", lw=1.35, label=f"$S$ conf. ({_pt(s_mean)} cm)")
    ax.axvline(i_mean, color=VERMILION, ls=":", lw=1.35, label=f"$I$ ativo ({_pt(i_mean)} cm)")
    ax.axvline(r_mean, color=PURPLE, ls=":", lw=1.35, label=f"$R$ conf. ({_pt(r_mean)} cm)")

    ax.annotate(
        "Pico: 73,3%\n(35–39,9 cm)",
        xy=(37.34, 73.26),
        xytext=(26.0, 80.5),
        fontsize=7.1,
        fontweight="bold",
        color=DARK,
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9),
    )
    ax.set_title("(c) Perfil etário/tamanho (coorte na lagoa)")
    ax.set_xlabel("Comprimento retilíneo da carapaça — SCL (cm)")
    ax.set_ylabel("Prevalência de FP (%)")
    ax.set_xlim(25, 76)
    ax.set_ylim(0, 96)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=0.94)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, fig_dir, "fig1_empirical_overview")


def plot_fig2_model_selection_r0(
    annual: pd.DataFrame,
    scl_prof: pd.DataFrame,
    model_results: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 2: Seleção de modelos (coorte e longitudinal) + triangulação de R0."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.85))
    cohort = model_results["cohort"]
    longit = model_results["longitudinal"]

    # (a) Ajuste MLE de coorte (SIR, SIRS, SEIR + banda bootstrap 95%)
    ax = axes[0]
    grid = cohort["bootstrap"]["curve_grid"]
    scl_g = np.asarray(grid["scl_cm"])
    ax.fill_between(
        scl_g,
        100.0 * np.asarray(grid["seir_pI_ci_low"]),
        100.0 * np.asarray(grid["seir_pI_ci_high"]),
        color=VERMILION,
        alpha=0.20,
        label="SEIR (IC 95% bootstrap)",
    )
    ax.plot(scl_g, 100.0 * np.asarray(grid["seir_pI"]), color=VERMILION, lw=2.0, label="SEIR ($\\Delta\\mathrm{AICc}=0{,}0$)")
    ax.plot(scl_g, 100.0 * np.asarray(grid["sir_pI"]), "--", color=NAVY, lw=1.6, label="SIR ($\\Delta\\mathrm{AICc}=+65{,}2$)")
    ax.plot(scl_g, 100.0 * np.asarray(grid["sirs_pI"]), ":", color=TEAL, lw=1.7, label="SIRS ($\\hat{w}=0$; $+67{,}2$)")

    scl_mid = scl_prof["mean_scl"].to_numpy()
    c_prev = 100.0 * scl_prof["prevalence"].to_numpy()
    c_err_lo = c_prev - 100.0 * scl_prof["ci_low"].to_numpy()
    c_err_hi = 100.0 * scl_prof["ci_high"].to_numpy() - c_prev
    ax.errorbar(scl_mid, c_prev, yerr=[c_err_lo, c_err_hi], fmt="o", color=DARK, ms=4.2, capsize=2.5, lw=1.0, label="Dados reais (N=4.149)")

    ax.set_title("(a) Calibração de coorte por tamanho (MLE)")
    ax.set_xlabel("Comprimento da carapaça — SCL (cm)")
    ax.set_ylabel("Prevalência clínica $p_I(a)$ (%)")
    ax.set_xlim(25, 76)
    ax.set_ylim(0, 88)
    ax.legend(loc="upper right", fontsize=6.7)

    # (b) Ajuste dinâmico longitudinal (1983-2018)
    ax = axes[1]
    yr = annual["Year"].to_numpy()
    obs_p = 100.0 * annual["prevalence"].to_numpy()
    err_lo = obs_p - 100.0 * annual["ci_low"].to_numpy()
    err_hi = 100.0 * annual["ci_high"].to_numpy() - obs_p
    t_dense = np.asarray(longit["t_dense_years"])

    ax.errorbar(yr, obs_p, yerr=[err_lo, err_hi], fmt="o", color=GRAY, ms=3.0, alpha=0.65, lw=0.8, capsize=1.5, label="Observado (IC 95%)")
    ax.plot(
        t_dense,
        100.0 * np.asarray(longit["models"]["SEIR_Forced"]["trajectory_I"]),
        color=VERMILION,
        lw=2.0,
        label="SEIR forçado ($T_f=7{,}2$ a; $w=1{,}00$)",
    )
    ax.plot(
        t_dense,
        100.0 * np.asarray(longit["models"]["SIR_Autonomous"]["trajectory_I"]),
        "--",
        color=NAVY,
        lw=1.5,
        label="SIR autônomo ($\\Delta\\mathrm{AICc}=+26{,}5$)",
    )
    ax.plot(
        yr,
        100.0 * np.asarray(longit["models"]["Reed_Frost_Discrete"]["trajectory_annual_I"]),
        ":",
        color=AMBER,
        lw=1.7,
        label="Reed-Frost discreto ($+65{,}8$)",
    )
    ax.set_title("(b) Dinâmica longitudinal (1983–2018)")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Prevalência $I(t)$ (%)")
    ax.set_xlim(1982, 2019)
    ax.set_ylim(14, 86)
    ax.legend(loc="lower left", fontsize=6.5)

    # (c) Triangulação de R0 (forest plot horizontal)
    ax = axes[2]
    tri = model_results["r0_triangulation"]
    short_labels = [
        "Longit. SIR\nautônomo",
        "Longit. SEIR\nforçado (7,2 a)",
        "Longit. SEIR\nautônomo",
        "Coorte SIR\n(Tipo II)",
        "Coorte SEIR\n(lat. 6 m, T-II)",
        "Coorte SIR\n(Tipo I, L/A)",
        "Coorte SEIR\nMLE (Tipo II)",
    ]
    y_idx = np.arange(len(tri))
    colors_t = [SKY, TEAL, SKY, NAVY, AMBER, NAVY, VERMILION]

    ax.axvline(1.0, color=DARK, ls="--", lw=1.2, label="Limiar $R_0 = 1$")
    ax.axvspan(3.78, 7.17, color=AMBER, alpha=0.14, label="Consenso Tipo II")

    for i, (item, col) in enumerate(zip(tri, colors_t)):
        r0_v = item["R0"]
        ci = item["ci95"]
        if ci is not None:
            ax.errorbar(
                r0_v,
                i,
                xerr=[[r0_v - ci[0]], [ci[1] - r0_v]],
                fmt="o",
                color=col,
                ms=5.8,
                capsize=3.2,
                lw=1.5,
            )
            ax.text(ci[1] + 0.18, i, _pt(r0_v, 2), va="center", fontsize=7.2, fontweight="bold", color=DARK)
        else:
            ax.plot(r0_v, i, "D", color=col, ms=5.5)
            ax.text(r0_v + 0.20, i, _pt(r0_v, 2), va="center", fontsize=7.2, color=DARK)

    ax.set_yticks(y_idx)
    ax.set_yticklabels(short_labels, fontsize=7.2)
    ax.set_xlabel("Razão reprodutiva básica estimada ($R_0$)")
    ax.set_title("(c) Triangulação de $R_0$ entre métodos")
    ax.set_xlim(0.4, 8.8)
    ax.legend(loc="lower right", fontsize=6.8)

    fig.tight_layout(w_pad=1.5)
    _save_fig(fig, fig_dir, "fig2_model_selection_r0")


def plot_fig3_stability_numerical(
    model_results: dict[str, Any],
    interventions_results: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 3: Plano de fase/estabilidade Jacobiana, espectro FFT e rigor numérico (Box 2.3)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7))
    seir_m = model_results["cohort"]["models"]["SEIR"]
    spec = model_results["longitudinal"]["spectral"]
    bench = interventions_results["numerical_benchmark"]

    # (a) Retrato de fase (S, I)
    ax = axes[0]
    beta_e = seir_m["params"]["beta_type2"]
    sig_e = seir_m["params"]["sigma"]
    gam_e = seir_m["params"]["gamma"]
    mu_e = seir_m["r0"]["mu_type2"]
    end_S = seir_m["stability_type2"]["endemic"]["S"]
    end_I = seir_m["stability_type2"]["endemic"]["I"]

    t_ph = np.linspace(0.0, 45.0, 900)
    inits = [
        ([0.92, 0.02, 0.02, 0.04], NAVY, "Invasão ($S_0=0{,}92$)"),
        ([0.55, 0.05, 0.05, 0.35], TEAL, "Reemergência ($S_0=0{,}55$)"),
        ([0.05, 0.05, 0.72, 0.18], PURPLE, "Pico alto ($I_0=0{,}72$)"),
    ]
    for y0, col, lbl in inits:
        sol = solve_ode(seir_rhs, np.array(y0), t_ph, args=(beta_e, sig_e, gam_e, mu_e))
        ax.plot(sol[0], sol[2], color=col, lw=1.6, label=lbl)
        idx_arr = 35
        ax.annotate(
            "",
            xy=(sol[0, idx_arr + 4], sol[2, idx_arr + 4]),
            xytext=(sol[0, idx_arr], sol[2, idx_arr]),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.4),
        )
    ax.scatter([end_S], [end_I], s=65, marker="*", color=VERMILION, zorder=6, label=f"Endêmico ({_pt(end_S, 2)}; {_pt(end_I, 2)})")
    ax.scatter([1.0], [0.0], s=38, marker="x", color=DARK, zorder=6, label="DFE instável (1; 0)")
    ax.text(
        0.36,
        0.95,
        "$\\Lambda = -0{,}534 \\pm 0{,}183\\,i$\n$\\mathrm{Re}(\\Lambda) < 0$ (espiral estável)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC"),
    )
    ax.set_title("(a) Retrato de fase $(S, I)$ e estabilidade")
    ax.set_xlabel("Proporção de suscetíveis ($S$)")
    ax.set_ylabel("Proporção de infectados clínicos ($I$)")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(-0.02, 0.82)
    ax.legend(loc="upper right", fontsize=6.4, bbox_to_anchor=(1.0, 0.77))

    # (b) Periodograma espectral (FFT)
    ax = axes[1]
    periods = np.asarray(spec["periods"])
    power = np.asarray(spec["power"])
    order = np.argsort(periods)
    periods_s = periods[order]
    power_s = power[order]

    ax.vlines(periods_s, 0.0, power_s, color=NAVY, lw=2.0, alpha=0.85)
    ax.plot(periods_s, power_s, "o", color=NAVY, ms=4.2)
    dom_p = spec["dominant_period_years"]
    dom_pow = float(np.max(power))
    ax.plot([dom_p], [dom_pow], "o", color=VERMILION, ms=7.0, zorder=5)
    ax.annotate(
        f"Pico empírico:\n{_pt(dom_p, 2)} anos",
        xy=(dom_p, dom_pow),
        xytext=(dom_p + 2.3, dom_pow * 0.84),
        fontsize=7.4,
        fontweight="bold",
        color=VERMILION,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0),
    )
    t_approx = seir_m["stability_type2"]["natural_period_approx_T"]
    ax.axvline(t_approx, color=TEAL, ls="--", lw=1.3, label=f"$T_{{\\mathrm{{aprox}}}} = 2\\pi\\sqrt{{AG}} = {_pt(t_approx, 1, math=True)}$ a")
    ax.set_title("(b) Periodograma (FFT) da série de 36 anos")
    ax.set_xlabel("Período de oscilação (anos)")
    ax.set_ylabel("Potência espectral (série sem tendência)")
    ax.set_xlim(1.5, 19.0)
    ax.set_ylim(0, dom_pow * 1.18)
    ax.legend(loc="upper right", fontsize=7.0)

    # (c) Verificação numérica Box 2.3
    ax = axes[2]
    t_r = np.asarray(bench["t_ref"])
    ax.plot(t_r, 100.0 * np.asarray(bench["I_rk45"]), color=DARK, lw=2.2, label="RK45 (referência)")
    ax.plot(t_r[::6], 100.0 * np.asarray(bench["I_dietz"])[::6], "o", color=TEAL, ms=3.2, label="Dietz log (erro $1{,}4\\times 10^{-10}$)")
    e_med = 100.0 * bench["errors_max_abs_I"]["euler_dt05_vs_rk45"]
    e_crs = 100.0 * bench["errors_max_abs_I"]["euler_dt08_vs_rk45"]
    ax.plot(
        bench["t_euler_med"],
        100.0 * np.asarray(bench["I_euler_med"]),
        "--",
        color=AMBER,
        lw=1.4,
        label=f"Euler $\\Delta t=0{{,}}5$ a (erro {_pt(e_med)} pp)",
    )
    ax.plot(
        bench["t_euler_coarse"],
        100.0 * np.asarray(bench["I_euler_coarse"]),
        "-^",
        color=VERMILION,
        lw=1.3,
        ms=3.2,
        label=f"Euler $\\Delta t=0{{,}}8$ a (erro {_pt(e_crs)} pp)",
    )
    ax.set_title("(c) Rigor numérico — Box 2.3 (Euler vs. Dietz/RK45)")
    ax.set_xlabel("Tempo (anos)")
    ax.set_ylabel("Prevalência $I(t)$ (%)")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 78)
    ax.legend(loc="upper right", fontsize=6.5)

    fig.tight_layout(w_pad=1.5)
    _save_fig(fig, fig_dir, "fig3_stability_numerical")


def plot_fig4_mortality_freq_vs_dens(
    interventions_results: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 4: Impacto demográfico da mortalidade induzida (Sec. 2.2.1 / Fig. 2.8)."""
    mort = interventions_results["mortality_experiment"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))

    # (a) N*/K vs R0 para rho = 0.25, 0.50, 0.75 (frequência vs. densidade)
    ax = axes[0]
    r0_g = np.asarray(mort["r0_grid"])
    palette = [("rho_25", TEAL, "$\\rho = 0{,}25$"), ("rho_50", NAVY, "$\\rho = 0{,}50$"), ("rho_75", VERMILION, "$\\rho = 0{,}75$")]
    for key, col, lbl in palette:
        c = mort["curves_vs_r0"][key]
        ax.plot(r0_g, 100.0 * np.asarray(c["frequency"]), "-", color=col, lw=2.0, label=f"Frequência ({lbl})")
        ax.plot(r0_g, 100.0 * np.asarray(c["density"]), "--", color=col, lw=1.4, alpha=0.85, label=f"Densidade ({lbl})")

    r0_seir = mort["curves_vs_rho"]["seir_calibrated"]["R0"]
    ax.axvline(r0_seir, color=DARK, ls=":", lw=1.3)
    ax.text(r0_seir + 0.18, 92.5, f"$R_0^{{\\mathrm{{SEIR}}}} = {_pt(r0_seir, 2, math=True)}$\n(IRL calibrado)", fontsize=7.3, fontweight="bold")
    ax.set_title("(a) Depleção populacional $N^*/K$ vs. $R_0$ (Sec. 2.2.1)")
    ax.set_xlabel("Razão reprodutiva básica ($R_0$)")
    ax.set_ylabel("População de equilíbrio $N^*/K$ (%)")
    ax.set_xlim(1.0, 12.0)
    ax.set_ylim(2, 104)
    ax.legend(loc="lower right", ncol=2, fontsize=6.5)

    # (b) N*/K vs letalidade clínica rho nos regimes calibrados da IRL
    ax = axes[1]
    rho_g = 100.0 * np.asarray(mort["curves_vs_rho"]["rho_grid"])
    seir_d = 100.0 * np.asarray(mort["curves_vs_rho"]["seir_calibrated"]["density"])
    seir_f = 100.0 * np.asarray(mort["curves_vs_rho"]["seir_calibrated"]["frequency"])
    sir_d = 100.0 * np.asarray(mort["curves_vs_rho"]["sir_calibrated"]["density"])
    sir_f = 100.0 * np.asarray(mort["curves_vs_rho"]["sir_calibrated"]["frequency"])

    ax.fill_between(rho_g, seir_f, seir_d, color=VERMILION, alpha=0.18, label="Perda extra (freq. vs. dens., SEIR)")
    ax.plot(rho_g, seir_f, "-", color=VERMILION, lw=2.0, label=f"Frequência — SEIR ($R_0={_pt(r0_seir, 2, math=True)}$)")
    ax.plot(rho_g, seir_d, "--", color=VERMILION, lw=1.4, label=f"Densidade — SEIR ($R_0={_pt(r0_seir, 2, math=True)}$)")
    r0_sir = mort["curves_vs_rho"]["sir_calibrated"]["R0"]
    ax.plot(rho_g, sir_f, "-", color=NAVY, lw=1.8, label=f"Frequência — SIR ($R_0={_pt(r0_sir, 2, math=True)}$)")
    ax.plot(rho_g, sir_d, "--", color=NAVY, lw=1.3, label=f"Densidade — SIR ($R_0={_pt(r0_sir, 2, math=True)}$)")

    hl75 = mort["highlights"]["at_rho_75_R0_seir"]
    ax.scatter([75.0, 75.0], [100 * hl75["N_over_K_frequency"], 100 * hl75["N_over_K_density"]], color=DARK, s=28, zorder=5)
    ax.annotate(
        f"$\\rho=75\\%$:\n{_pt(100*hl75['N_over_K_frequency'])}% vs. {_pt(100*hl75['N_over_K_density'])}%",
        xy=(75.0, 100 * hl75["N_over_K_frequency"]),
        xytext=(40.0, 20.0),
        fontsize=7.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9),
    )
    ax.set_title("(b) Sensibilidade à letalidade clínica $\\rho$ na IRL")
    ax.set_xlabel("Probabilidade de mortalidade induzida pela FP — $\\rho$ (%)")
    ax.set_ylabel("População de equilíbrio $N^*/K$ (%)")
    ax.set_xlim(0, 85)
    ax.set_ylim(10, 104)
    ax.legend(loc="upper right", fontsize=6.6)

    fig.tight_layout(w_pad=1.8)
    _save_fig(fig, fig_dir, "fig4_mortality_freq_vs_dens")


def plot_fig5_tipping_points_control(
    interventions_results: dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 5: Mapa de tipping point (R0=1), contrafactuais 30 anos e efeito de portadores SICR."""
    tp = interventions_results["tipping_points"]["beta_gamma_grid"]
    cf = interventions_results["counterfactuals"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))

    # (a) Superfície 2D R0(beta, gamma) + fronteira crítica R0 = 1
    ax = axes[0]
    B, G = np.meshgrid(tp["beta_vals"], tp["gamma_vals"])
    R0_mat = np.asarray(tp["R0_matrix"])
    im = ax.pcolormesh(B, G, np.clip(R0_mat, 0.0, 14.0), cmap="viridis", shading="auto")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.048)
    cbar.set_label("$R_0$ (SEIR)", fontsize=8.0)

    cs = ax.contour(B, G, R0_mat, levels=[2.0, 4.0, 7.0, 10.0], colors="white", linewidths=0.8, alpha=0.75)
    ax.clabel(cs, fmt="%.0f", fontsize=6.8, inline=True)
    ax.plot(tp["beta_crit_line"], tp["gamma_vals"], color="#FF4040", lw=2.4, label="Tipping point $R_0 = 1$")

    cal = tp["calibrated_point"]
    ax.scatter(
        [cal["beta"]],
        [cal["gamma"]],
        marker="*",
        s=130,
        color="#FFD700",
        edgecolor=DARK,
        lw=0.8,
        zorder=6,
        label=f"IRL ($R_0={_pt(cal['R0'], 2, math=True)}$)",
    )
    ax.text(0.16, 0.78, "Livre de\ndoença\n($R_0<1$)", color="white", fontsize=7.2, fontweight="bold")
    ax.set_title("(a) Mapa de sensibilidade e limiar $R_0 = 1$")
    ax.set_xlabel("Taxa de transmissão $\\beta$ ($\\mathrm{ano}^{-1}$)")
    ax.set_ylabel("Taxa de recuperação $\\gamma$ ($\\mathrm{ano}^{-1}$)")
    ax.set_xlim(0.05, 4.4)
    ax.set_ylim(0.05, 0.98)
    ax.legend(loc="upper right", fontsize=6.8)

    # (b) Trajetórias contrafactuais 30 anos (Sec. 1.3) — legenda limpa no topo acima da linha de base
    ax = axes[1]
    t = np.asarray(cf["t_years"])
    sc = cf["seir_scenarios"]
    plot_order = [
        ("baseline", DARK, ":", 1.5, f"Base ($R_0={_pt(sc['baseline']['R0_eff'], 2, math=True)}$)"),
        ("rehab_2x", SKY, "--", 1.5, f"Reab. $2\\times$ (${_pt(sc['rehab_2x']['R0_eff'], 2, math=True)}$)"),
        ("rehab_4x", NAVY, "-.", 1.6, f"Reab. $4\\times$ (${_pt(sc['rehab_4x']['R0_eff'], 2, math=True)}$)"),
        ("env_50", AMBER, "--", 1.6, f"Amb. $-50\\%$ (${_pt(sc['env_50']['R0_eff'], 2, math=True)}$)"),
        ("env_75", PURPLE, "-", 1.6, f"Amb. $-75\\%$ (${_pt(sc['env_75']['R0_eff'], 2, math=True)}$)"),
        ("combined", TEAL, "-", 2.0, f"Combinada (${_pt(sc['combined']['R0_eff'], 2, math=True)}$)"),
        ("env_90", VERMILION, "-", 2.1, f"Amb. $-90\\%$ (${_pt(sc['env_90']['R0_eff'], 2, math=True)}$)"),
    ]
    for key, col, ls, lw, lbl in plot_order:
        ax.plot(t, 100.0 * np.asarray(sc[key]["trajectory_I"]), ls=ls, color=col, lw=lw, label=lbl)

    ax.set_title("(b) Contrafactuais de manejo (horizonte 30 anos)")
    ax.set_xlabel("Anos após início da intervenção")
    ax.set_ylabel("Prevalência clínica $I(t)$ (%)")
    ax.set_xlim(0, 30)
    ax.set_ylim(-1.5, 58)
    ax.legend(loc="upper center", fontsize=6.2, ncol=2, columnspacing=0.9, handlelength=1.8)

    # (c) Esforço de controle u vs R0 efetivo: SEIR vs SICR com portadores assintomáticos
    ax = axes[2]
    ec = cf["effort_curves"]
    u_pct = 100.0 * np.asarray(ec["u_grid"])
    ax.axhline(1.0, color=DARK, ls="--", lw=1.2, label="Limiar $R_0 = 1$")
    ax.plot(u_pct, ec["R0_env_seir"], "-", color=TEAL, lw=2.2, label="Mitigação ambiental (SEIR/SICR)")
    ax.plot(u_pct, ec["R0_clin_seir"], "--", color=NAVY, lw=1.8, label="Reabilitação clínica (SEIR)")
    ax.plot(u_pct, ec["R0_clin_sicr_undetected"], "-.", color=VERMILION, lw=2.1, label="Reab. clínica + portadores $C$ (SICR)")

    floor = ec["sicr_params"]["R0_subclinical_carrier_floor"]
    ax.axhline(floor, color=VERMILION, ls=":", lw=1.1, alpha=0.85)
    ax.text(
        6.0,
        floor + 0.25,
        f"Piso subclínico $R_0^{{\\mathrm{{port}}}} = {_pt(floor, 2, math=True)} > 1$",
        color=VERMILION,
        fontsize=7.0,
        fontweight="bold",
    )
    u_env = 100.0 * ec["critical_effort_u_star"]["env_seir"]
    ax.scatter([u_env], [1.0], color=TEAL, edgecolor=DARK, s=42, zorder=6)
    ax.annotate(
        f"$u^* = {_pt(u_env, 1, math=True)}\\%$",
        xy=(u_env, 1.0),
        xytext=(u_env - 31.0, 0.25),
        fontsize=7.3,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
    )
    ax.set_title("(c) Esforço crítico $u^*$ e barreira de portadores")
    ax.set_xlabel("Intensidade de intervenção $u$ (%)")
    ax.set_ylabel("Razão reprodutiva efetiva ($R_0^{\\mathrm{ef}}$)")
    ax.set_xlim(0, 96)
    ax.set_ylim(0, 7.7)
    ax.legend(loc="upper right", fontsize=6.4)

    fig.tight_layout(w_pad=1.5)
    _save_fig(fig, fig_dir, "fig5_tipping_points_control")


def generate_all_figures(project_root: Path) -> list[Path]:
    """Gera todas as 5 figuras em paper/figures/ (PDF e PNG)."""
    _configure_style()
    proc_dir = project_root / "data" / "processed"
    fig_dir = project_root / "paper" / "figures"

    annual = pd.read_csv(proc_dir / "annual_prevalence.csv")
    seasonal = pd.read_csv(proc_dir / "seasonal_prevalence.csv")
    scl_prof = pd.read_csv(proc_dir / "scl_profile.csv")
    summary = json.loads((proc_dir / "summary_stats.json").read_text(encoding="utf-8"))
    model_results = json.loads((proc_dir / "model_results.json").read_text(encoding="utf-8"))
    interventions_results = json.loads((proc_dir / "interventions_results.json").read_text(encoding="utf-8"))

    plot_fig1_empirical_overview(annual, seasonal, scl_prof, summary, fig_dir)
    plot_fig2_model_selection_r0(annual, scl_prof, model_results, fig_dir)
    plot_fig3_stability_numerical(model_results, interventions_results, fig_dir)
    plot_fig4_mortality_freq_vs_dens(interventions_results, fig_dir)
    plot_fig5_tipping_points_control(interventions_results, fig_dir)

    return sorted(fig_dir.glob("fig*.png"))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    paths = generate_all_figures(root)
    print("Generated figures:")
    for p in paths:
        print(f"  {p}")
