# Modelagem Compartimental Mecanística da Fibropapilomatose em Tartarugas-Verdes (*Chelonia mydas*)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-9%20passed-brightgreen.svg)](tests/test_models.py)
[![Dataset CC0](https://img.shields.io/badge/Dataset-Dryad%20%2F%20Zenodo%20CC0-teal.svg)](https://doi.org/10.5061/dryad.ttdz08kzn)

Projeto científico desenvolvido para a disciplina de **Epidemiologia Computacional** (Bacharelado em Sistemas de Informação — **DEINFO/UFRPE**, Prof. Jones Albuquerque), baseado nos fundamentos matemáticos de **Keeling & Rohani (2008)** (*Modeling Infectious Diseases in Humans and Animals*, Caps. 1 e 2) e calibrado em **36 anos de dados reais de campo (1983–2018; $N = 4.149$ capturas)** de juvenis de tartaruga-verde (*Chelonia mydas*) na *Indian River Lagoon* (Flórida, EUA).

---

## Por que este código é relevante e para quê ele serve?

Estudos empíricos anteriores sobre fibropapilomatose (FP / ChHV5), como o modelo ordinal bayesiano de Kelley *et al.* (2022, *Ecosphere*, ~8 h em OpenBUGS), descreveram trajetórias clínicas individuais de forma **fenomenológica**, sem representar o mecanismo de transmissão ($\lambda = \beta I$). Este repositório fornece uma biblioteca científica **mecanística, auditada por testes unitários e 100% reprodutível (< 90 s)** que:

1. **Implementa e verifica** os modelos compartimentais fundamentais de Keeling & Rohani (SIR, SIRS, SEIR, SEIRS, SICR com portadores assintomáticos, mortalidade induzida dependente de frequência vs. densidade, mapa discreto de Reed–Frost e transformação logarítmica de Dietz do Box 2.3), corrigindo 3 gralhas tipográficas verificadas na edição impressa do livro-texto.
2. **Confronta hipóteses biológicas via MLE e $\mathrm{AICc}$** sobre os 4.149 registros reais: demonstra evidência decisiva de período latente/pré-patente de $\approx 9{,}5$ meses (**SEIR** vence SIR por $\Delta\mathrm{AICc} = -65{,}2$, peso de Akaike $w = 0{,}739$), confirma imunidade duradoura ($\hat{w}_{\mathrm{SIRS}} = 0$) e valida independentemente as previsões contra indivíduos recapturados ($S$ e $R$).
3. **Prova a invariância adimensional de $R_0$** frente à taxa de crescimento somático ($g \in \{3, 4, 5\}$ cm/ano) e triangula $R_0$ entre 7 especificações metodológicas ($R_0 \in [3{,}78;\, 7{,}17]$ sob demografia Tipo II; IC 95% *bootstrap* SEIR: $6{,}85$–$7{,}53$).
4. **Explica os ciclos multianuais de 7,2 anos** via análise espectral (FFT) e autovalores Jacobianos ($\Lambda = -0{,}534 \pm 0{,}183\,i$), demonstrando que oscilações endógenas amortecem em $\approx 1{,}9$ ano e que um SEIR periodicamente forçado ($T_f = 7{,}21$ anos, $w = 1{,}000$) captura a dinâmica de 36 anos.
5. **Apoia decisões de conservação marinha** mapeando o *tipping point* $R_0 = 1$, quantificando o risco extra de colapso populacional sob transmissão dependente de frequência (Sec. 2.2.1) e provando que a reabilitação clínica isolada esbarra no piso irredutível $R_0^{\mathrm{port}} = 1{,}22 > 1$ na presença de portadores subclínicos de ChHV5.

---

## Principais Entregáveis

- **Artigo científico (formato *Nature Scientific Reports*, 6 páginas):** [`paper/main.pdf`](paper/main.pdf) | fonte LaTeX: [`paper/main.tex`](paper/main.tex) | referências: [`paper/references.bib`](paper/references.bib)
- **Registro transparente de prompts de IA e auditoria matemática:** [`ai_prompts/prompts_utilizados.md`](ai_prompts/prompts_utilizados.md)
- **Script mestre reprodutível (1 comando):** [`run_all.py`](run_all.py)
- **Suíte de testes automatizados (invariantes matemáticos e numéricos):** [`tests/test_models.py`](tests/test_models.py)

---

## Estrutura do Repositório

```text
├── run_all.py                       # Executa pipeline completo (dados -> MLE -> intervenções -> 5 figuras)
├── requirements.txt                 # Dependências científicas Python
├── pyproject.toml                   # Configuração do pytest
├── data/
│   ├── raw/                         # Dataset real CC0 (Kelley et al., 2022) validado por SHA-256
│   └── processed/                   # Tabelas agregadas (.csv) e resultados completos (.json)
├── src/
│   ├── data_pipeline.py             # Aquisição/verificação SHA-256 e agregação anual, sazonal e por SCL
│   ├── models.py                    # EDOs (SIR/SIRS/SEIR/SICR/Dietz/mortalidade), Reed-Frost e coortes exatas
│   ├── analysis.py                  # R0, equilíbrios, Jacobiana, autovalores, tamanho final e FFT
│   ├── fitting.py                   # MLE coorte + longitudinal, AICc/BIC, 500 bootstraps e triangulação de R0
│   ├── interventions.py             # Benchmark Box 2.3, mortalidade Sec. 2.2.1, tipping points e contrafactuais
│   └── plotting.py                  # Geração das 5 figuras científicas (PDF vetorial + PNG 300 DPI)
├── tests/
│   └── test_models.py               # 9 testes automatizados (conservação, positividade, R0=1, Dietz, Fig. 2.8)
├── paper/
│   ├── main.tex                     # Manuscrito em formato Nature Scientific Reports (português)
│   ├── references.bib               # Referências BibTeX verificadas
│   ├── main.pdf                     # Artigo compilado (pronto para leitura)
│   └── figures/                     # Figuras 1 a 5 (PDF + PNG 300 DPI)
└── ai_prompts/
    └── prompts_utilizados.md        # Registro integral dos prompts de IA e verificação humana
```

---

## Como Reproduzir em 1 Comando

### 1. Instalar dependências

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Executar os testes unitários

```bash
pytest -v
```

### 3. Executar o pipeline científico completo

```bash
python run_all.py
```

O comando `python run_all.py` verifica automaticamente a integridade criptográfica (`SHA-256`) do dataset real (baixando-o do espelho oficial público do Zenodo caso ausente), gera todas as tabelas em `data/processed/`, executa o ajuste MLE com 500 reamostragens *bootstrap* (`seed=42`), simula os contrafactuais de conservação e produz as 5 figuras em `paper/figures/`. Para uma execução rápida exploratória com menos bootstraps, utilize `python run_all.py --bootstrap 100`.

### 4. Recompilar o artigo LaTeX (opcional)

```bash
tectonic paper/main.tex
# ou com pdflatex + bibtex:
# cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Fonte dos Dados e Citações

- **Dataset (CC0 — Domínio Público):** Kelley, J. R., Kelley, K. L., Savage, A. E., & Mansfield, K. L. (2022). *Data from: Novel disease state model finds most juvenile green turtles develop and recover from fibropapillomatosis*. Dryad Digital Repository, DOI: [`10.5061/dryad.ttdz08kzn`](https://doi.org/10.5061/dryad.ttdz08kzn) | Espelho público oficial Zenodo: [`zenodo.org/records/5797006`](https://zenodo.org/records/5797006).
- **Artigo de origem dos dados:** Kelley *et al.* (2022). *Ecosphere*, 13(3), e4000. DOI: [`10.1002/ecs2.4000`](https://doi.org/10.1002/ecs2.4000).
- **Referencial teórico principal:** Keeling, M. J., & Rohani, P. (2008). *Modeling Infectious Diseases in Humans and Animals*. Princeton University Press (Capítulos 1 e 2).
