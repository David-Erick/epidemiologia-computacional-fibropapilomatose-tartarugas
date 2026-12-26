"""Pipeline reprodutível de aquisição, auditoria e agregação do dataset real de Kelley et al. (2022).

Fonte oficial (CC0 - Domínio Público):
- Dryad DOI: 10.5061/dryad.ttdz08kzn
- Espelho público oficial Zenodo (acesso direto sem login):
  https://zenodo.org/api/records/5797006/files/FPdataset_Kelley_et_al_UCF.xlsx/content
- Artigo de referência: Kelley et al. (2022), Ecosphere, doi:10.1002/ecs2.4000
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ZENODO_MIRROR_URL = (
    "https://zenodo.org/api/records/5797006/files/"
    "FPdataset_Kelley_et_al_UCF.xlsx/content"
)
EXPECTED_SHA256 = "593bcdaf9ea686fba345aa16f3b57efcd6a27ce5953694d495a964a759a1b25d"

SCL_BIN_ORDER = [
    "20-29.9",
    "30-34.9",
    "35-39.9",
    "40-44.9",
    "45-49.9",
    "50-54.9",
    "55-59.9",
    "60-64.9",
    "65-69.9",
    "70-79.9",
]
SEASON_ORDER = ["Spring", "Summer", "Fall", "Winter"]

# Parâmetros biológicos da lagoa Indian River Lagoon (IRL), Flórida (Kubis et al., 2009; Kelley et al., 2022)
# Comprimento médio de recrutamento nerítico (L0) e taxa média de crescimento somático juvenil (g, cm/ano)
DEFAULT_L0_CM = 25.0
DEFAULT_GROWTH_CM_PER_YEAR = 4.0


def wilson_ci(k: np.ndarray | float, n: np.ndarray | float, z: float = 1.959963984540054) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de confiança binomial de Wilson (95% por padrão)."""
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    p = np.where(n_arr > 0, k_arr / n_arr, np.nan)
    denom = 1.0 + (z**2) / np.maximum(n_arr, 1.0)
    center = (p + (z**2) / (2.0 * np.maximum(n_arr, 1.0))) / denom
    half = (
        z
        * np.sqrt(
            (p * (1.0 - p) + (z**2) / (4.0 * np.maximum(n_arr, 1.0)))
            / np.maximum(n_arr, 1.0)
        )
        / denom
    )
    low = np.clip(center - half, 0.0, 1.0)
    high = np.clip(center + half, 0.0, 1.0)
    return low, high


def sha256_file(path: Path) -> str:
    """Calcula hash SHA-256 de um arquivo local."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_dataset(raw_path: Path) -> Path:
    """Garante que o arquivo Excel oficial existe localmente e passa na verificação SHA-256."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists() or raw_path.stat().st_size < 100_000:
        req = urllib.request.Request(
            ZENODO_MIRROR_URL,
            headers={"User-Agent": "epidemiologia-computacional-ufrpe/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, raw_path.open("wb") as out:
            out.write(resp.read())

    digest = sha256_file(raw_path)
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"SHA-256 divergente para {raw_path.name}: obtido {digest}, esperado {EXPECTED_SHA256}"
        )
    return raw_path


def load_clean_dataset(
    raw_path: Path,
    l0_cm: float = DEFAULT_L0_CM,
    growth_cm_per_year: float = DEFAULT_GROWTH_CM_PER_YEAR,
) -> pd.DataFrame:
    """Carrega, valida e enriquece os 4.149 registros individuais de Chelonia mydas."""
    ensure_raw_dataset(raw_path)
    df = pd.read_excel(raw_path, sheet_name="FPdataset")

    expected_cols = {
        "EID", "FP", "FP_YESNO", "Year", "SCL", "SCLbinned", "Season", "y0", "y1", "y2"
    }
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no dataset: {missing}")

    df = df.copy()
    df["Year"] = df["Year"].astype(int)
    df["FP"] = df["FP"].astype(int)
    df["SCL"] = df["SCL"].astype(float)
    df["SCLbinned"] = pd.Categorical(df["SCLbinned"], categories=SCL_BIN_ORDER, ordered=True)
    df["Season"] = pd.Categorical(df["Season"], categories=SEASON_ORDER, ordered=True)

    # Classificação exata de observação conforme Kelley et al. (2022):
    # - confirmed_S: y0 == 1 (sem FP na captura, recapturada depois COM FP)
    # - confirmed_I: y1 == 1 (FP ativa na captura)
    # - confirmed_R: y2 == 1 (sem FP na captura, após ter tido FP antes)
    # - unknown_SR:  sem FP na captura, histórico prévio/futuro não observado
    conditions = [
        df["y0"] == 1.0,
        df["y1"] == 1,
        df["y2"] == 1.0,
    ]
    choices = ["confirmed_S", "confirmed_I", "confirmed_R"]
    df["obs_state"] = np.select(conditions, choices, default="unknown_SR")

    # Tempo estimado de residência na lagoa a partir do comprimento de carapaça (SCL)
    df["residence_years"] = np.maximum(0.0, (df["SCL"] - l0_cm) / growth_cm_per_year)
    return df


def build_processed_tables(
    project_root: Path,
    l0_cm: float = DEFAULT_L0_CM,
    growth_cm_per_year: float = DEFAULT_GROWTH_CM_PER_YEAR,
) -> dict[str, Any]:
    """Processa o dataset bruto e salva tabelas limpas em data/processed/."""
    raw_path = project_root / "data" / "raw" / "FPdataset_Kelley_et_al_UCF.xlsx"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_dataset(raw_path, l0_cm=l0_cm, growth_cm_per_year=growth_cm_per_year)

    # 1. Série temporal anual (1983-2018)
    annual = (
        df.groupby("Year", as_index=False)
        .agg(
            n_captures=("FP", "count"),
            n_fp=("FP", "sum"),
            mean_scl=("SCL", "mean"),
            n_confirmed_S=("obs_state", lambda s: int((s == "confirmed_S").sum())),
            n_confirmed_R=("obs_state", lambda s: int((s == "confirmed_R").sum())),
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    annual["prevalence"] = annual["n_fp"] / annual["n_captures"]
    ci_l, ci_h = wilson_ci(annual["n_fp"].values, annual["n_captures"].values)
    annual["ci_low"] = ci_l
    annual["ci_high"] = ci_h
    annual.to_csv(proc_dir / "annual_prevalence.csv", index=False)

    # 2. Perfil sazonal + teste qui-quadrado
    seasonal = (
        df.groupby("Season", observed=False, as_index=False)
        .agg(n_captures=("FP", "count"), n_fp=("FP", "sum"), mean_scl=("SCL", "mean"))
    )
    seasonal["prevalence"] = seasonal["n_fp"] / seasonal["n_captures"]
    ci_l, ci_h = wilson_ci(seasonal["n_fp"].values, seasonal["n_captures"].values)
    seasonal["ci_low"] = ci_l
    seasonal["ci_high"] = ci_h
    seasonal.to_csv(proc_dir / "seasonal_prevalence.csv", index=False)

    contingency = np.column_stack([seasonal["n_fp"].values, (seasonal["n_captures"] - seasonal["n_fp"]).values])
    chi2_stat, chi2_p, chi2_dof, _ = chi2_contingency(contingency)

    # 3. Perfil por classe de tamanho (SCLbinned) — curva de coorte na lagoa
    scl_prof = (
        df.groupby("SCLbinned", observed=False, as_index=False)
        .agg(
            n_captures=("FP", "count"),
            n_fp=("FP", "sum"),
            mean_scl=("SCL", "mean"),
            mean_residence_yr=("residence_years", "mean"),
            n_confirmed_S=("obs_state", lambda s: int((s == "confirmed_S").sum())),
            n_confirmed_I=("obs_state", lambda s: int((s == "confirmed_I").sum())),
            n_confirmed_R=("obs_state", lambda s: int((s == "confirmed_R").sum())),
            n_unknown_SR=("obs_state", lambda s: int((s == "unknown_SR").sum())),
        )
    )
    scl_prof["prevalence"] = scl_prof["n_fp"] / scl_prof["n_captures"]
    ci_l, ci_h = wilson_ci(scl_prof["n_fp"].values, scl_prof["n_captures"].values)
    scl_prof["ci_low"] = ci_l
    scl_prof["ci_high"] = ci_h
    scl_prof.to_csv(proc_dir / "scl_profile.csv", index=False)

    # 4. Série trimestral/sazonal (1983-2018) para análise de sazonalidade dinâmica
    season_to_frac = {"Winter": 0.0, "Spring": 0.25, "Summer": 0.50, "Fall": 0.75}
    df["time_year"] = df["Year"] + df["Season"].astype(str).map(season_to_frac)
    quarterly = (
        df.groupby(["Year", "Season", "time_year"], observed=True, as_index=False)
        .agg(n_captures=("FP", "count"), n_fp=("FP", "sum"))
        .sort_values("time_year")
        .reset_index(drop=True)
    )
    quarterly["prevalence"] = quarterly["n_fp"] / quarterly["n_captures"]
    quarterly.to_csv(proc_dir / "seasonal_timeseries.csv", index=False)

    # 5. Estatísticas resumidas auditadas
    state_counts = df["obs_state"].value_counts().to_dict()
    mean_scl_by_state = df.groupby("obs_state")["SCL"].agg(["count", "mean", "std", "median"]).to_dict(orient="index")
    mean_res_overall = float(df["residence_years"].mean())
    # Estimativa empírica da taxa média de saída/emigração da lagoa (mu = 1 / tempo médio de permanência juvenil)
    # Tempo médio de residência juvenil na IRL (L_emig ~ 65 cm, L0 = 25 cm, g = 4 cm/ano -> ~10 anos;
    # média de SCL observada = 44.5 cm -> meia-vida/permanência efetiva de ~6-10 anos)
    q95_scl = float(df["SCL"].quantile(0.95))
    est_juvenile_lifespan_yr = float((q95_scl - l0_cm) / growth_cm_per_year)

    summary = {
        "source_doi": "10.5061/dryad.ttdz08kzn",
        "zenodo_mirror_id": 5797006,
        "sha256": EXPECTED_SHA256,
        "n_total_captures": int(len(df)),
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "n_years": int(df["Year"].nunique()),
        "n_fp_positive": int(df["FP"].sum()),
        "n_fp_negative": int((df["FP"] == 0).sum()),
        "pooled_prevalence": float(df["FP"].mean()),
        "mean_annual_prevalence": float(annual["prevalence"].mean()),
        "sd_annual_prevalence": float(annual["prevalence"].std(ddof=1)),
        "min_annual_prevalence": {
            "year": int(annual.loc[annual["prevalence"].idxmin(), "Year"]),
            "value": float(annual["prevalence"].min()),
        },
        "max_annual_prevalence": {
            "year": int(annual.loc[annual["prevalence"].idxmax(), "Year"]),
            "value": float(annual["prevalence"].max()),
        },
        "peak_scl_bin": {
            "bin": str(scl_prof.loc[scl_prof["prevalence"].idxmax(), "SCLbinned"]),
            "value": float(scl_prof["prevalence"].max()),
            "n": int(scl_prof.loc[scl_prof["prevalence"].idxmax(), "n_captures"]),
        },
        "seasonal_chi2": {
            "statistic": float(chi2_stat),
            "p_value": float(chi2_p),
            "dof": int(chi2_dof),
        },
        "obs_state_counts": {k: int(v) for k, v in state_counts.items()},
        "scl_by_state": mean_scl_by_state,
        "l0_cm": l0_cm,
        "growth_cm_per_year": growth_cm_per_year,
        "scl_q95_cm": q95_scl,
        "mean_residence_years_observed": mean_res_overall,
        "est_lagoon_residence_span_years": est_juvenile_lifespan_yr,
    }
    (proc_dir / "summary_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "raw_df": df,
        "annual": annual,
        "seasonal": seasonal,
        "scl_profile": scl_prof,
        "quarterly": quarterly,
        "summary": summary,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    result = build_processed_tables(root)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))

