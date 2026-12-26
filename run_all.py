"""Script mestre 100% reprodutível do projeto de Epidemiologia Computacional (UFRPE).

Executa o pipeline completo em um único comando:
  1. Verificação/aquisição SHA-256 do dataset real (Kelley et al., 2022, 4.149 capturas, 1983-2018)
  2. Calibração MLE (coorte + longitudinal), seleção de modelos (AICc/BIC) e 500 bootstraps
  3. Experimentos numéricos (Box 2.3), mortalidade (Sec. 2.2.1), tipping points e contrafactuais
  4. Geração das 5 figuras vetoriais (PDF + PNG 300 DPI) em paper/figures/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.data_pipeline import build_processed_tables
from src.fitting import run_all_fitting
from src.interventions import run_all_interventions
from src.plotting import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline completo — Fibropapilomatose em Chelonia mydas (IRL 1983-2018)")
    parser.add_argument("--bootstrap", type=int, default=500, help="Número de reamostragens bootstrap (padrão: 500)")
    parser.add_argument("--seed", type=int, default=42, help="Semente determinística RNG (padrão: 42)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent

    print("[1/4] Auditando dataset real (Kelley et al., 2022) e gerando tabelas processadas...")
    data_out = build_processed_tables(root)
    s = data_out["summary"]
    print(
        f"      OK: {s['n_total_captures']} capturas ({s['year_min']}-{s['year_max']}), "
        f"prevalência global = {100*s['pooled_prevalence']:.2f}%, "
        f"chi2 sazonal p = {s['seasonal_chi2']['p_value']:.2e}"
    )

    print(f"[2/4] Calibrando modelos compartimentais (MLE + {args.bootstrap} bootstraps, seed={args.seed})...")
    fit_out = run_all_fitting(root, n_bootstrap=args.bootstrap, seed=args.seed)
    seir_c = fit_out["cohort"]["models"]["SEIR"]
    seir_f = fit_out["longitudinal"]["models"]["SEIR_Forced"]
    print(
        f"      OK: Melhor coorte = SEIR (w_AICc={seir_c['metrics']['akaike_weight']:.3f}, "
        f"R0_T2={seir_c['r0']['R0_type2']:.2f}); Melhor longitudinal = SEIR forçado "
        f"(T_f={seir_f['params']['forcing_period_years']:.2f} anos, w_AICc={seir_f['metrics']['akaike_weight']:.3f})"
    )

    print("[3/4] Executando experimentos numéricos (Box 2.3), mortalidade (Sec. 2.2.1) e contrafactuais...")
    int_out = run_all_interventions(root, model_results=fit_out)
    u_crit = int_out["counterfactuals"]["effort_curves"]["critical_effort_u_star"]
    floor_c = int_out["counterfactuals"]["effort_curves"]["sicr_params"]["R0_subclinical_carrier_floor"]
    print(
        f"      OK: Esforço crítico ambiental u* = {100*u_crit['env_seir']:.1f}%, "
        f"piso subclínico SICR R0_port = {floor_c:.2f}"
    )

    print("[4/4] Gerando 5 figuras científicas (PDF + PNG 300 DPI) em paper/figures/...")
    figs = generate_all_figures(root)
    elapsed = time.perf_counter() - t0
    print(f"      OK: {len(figs)} figuras geradas em {elapsed:.1f}s.")
    for p in figs:
        print(f"        - {p.relative_to(root)}")


if __name__ == "__main__":
    main()
