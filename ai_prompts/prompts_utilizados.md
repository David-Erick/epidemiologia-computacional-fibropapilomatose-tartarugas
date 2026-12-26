# Registro Transparente de Prompts de IA e Verificação Científica

Este documento atende integralmente à exigência da disciplina de **Epidemiologia Computacional** (Bacharelado em Sistemas de Informação — DEINFO/UFRPE, Prof. Jones Albuquerque) de registrar de forma aberta e auditável os *prompts* de Inteligência Artificial utilizados ao longo do projeto, bem como a verificação matemática, computacional e empírica conduzida pelo autor.

- **Ferramenta utilizada:** Google Antigravity (assistente agêntico com modelos Gemini)
- **Repositório:** `https://github.com/David-Erick/epidemiologia-computacional-fibropapilomatose-tartarugas`
- **Escopo de uso da IA:** estudo orientado do livro-texto (Keeling & Rohani, 2008, Caps. 1–2), busca de espelho público oficial do dataset CC0 (Zenodo/Dryad), prototipagem modular em Python científico, escrita de testes unitários (`pytest`), diagramação em LaTeX no formato *Nature Scientific Reports* e revisão de clareza científica.
- **Limites e auditoria humana/computacional:** nenhum resultado numérico foi gerado textualmente pela IA; todos os números apresentados nas tabelas, figuras e texto do artigo provêm diretamente da execução determinística de `python run_all.py` (`seed = 42`) sobre os 4.149 registros reais auditados por hash criptográfico SHA-256 (`593bcdaf9ea686fba345aa16f3b57efcd6a27ce5953694d495a964a759a1b25d`).

---

## Fase 1 — Estudo Aprofundado da Disciplina e Definição do Tema

### Prompt 1 (Estudo do material da disciplina)
> "Sou aluno de sistemas de informação e estou cursando a cadeira de epidemiologia computacional. Preciso realizar um projeto. Em anexo há uma planilha com alguns projetos passados, considere as notas descritas como A+/A as melhores. O seguinte site mostra os conteúdos abordados no curso na parte 'fundamentals': `https://jonesalbuquerque.blogspot.com/2016/03/ComputationalEpidemiology.html`. Em anexo também tem o arquivo `modeling-infectious-diseases-in-humans-and-animals-9781400841035_compress.pdf`, o qual os capítulos 1 e 2 são os conteúdos principais da disciplina. Descrição do projeto: Texto em formato científico (modelo Nature 'Scientific Report' ou Science) explicando por que seu código é relevante e para quê ele serve (min 2 páginas, max 6 páginas, colocar códigos fonte em seu github e texto prompt IA que usou e colocar link de acesso no texto). Agora preciso que você apenas estude esses conteúdos, aprenda na minúcia (não tome como verdade todos os artigos dos outros alunos, o foco é no material disponibilizado pelo professor, essa planilha servirá apenas de termômetro para o que 'já deu certo'), então depois formularemos o meu artigo/projeto para disciplina."

**Verificação e decisão humana:** conferência direta das equações dos Capítulos 1 e 2 de Keeling & Rohani (2008) e identificação de três gralhas tipográficas na edição impressa, corrigidas antes da implementação:
1. **Eq. (2.19), p. 29:** identidade exata é $I^* = \frac{\mu}{\gamma + \mu}(1 - 1/R_0) = \frac{\mu}{\beta}(R_0 - 1)$ (em vez de $\mu/\gamma$).
2. **Eq. (2.21), p. 31:** fator da Jacobiana no equilíbrio endêmico possui sinal negativo $(-\beta I^* - \mu - \Lambda)$ (em vez de $+\beta I^*$).
3. **Eq. (2.60), p. 46:** equação discreta de Reed–Frost possui sinal de soma $S_{t+1} = \mu + S_t e^{-\beta I_t}$ (em vez de subtração).

### Prompt 2 (Escolha do domínio biológico e requisito de dataset real)
> "1. Não estou cursando autômatos. 2. Gostaria de fazer voltado para tartarugas marinhas, me dê ideias. 3. Foco em Python científico + LaTeX. 4. A priori em português."
>
> "Voltando para as possibilidades de projeto, preciso que o projeto utilize um dataset real. Com base nisso quais possíveis projetos eu poderia fazer?"

**Decisão do autor:** seleção da **Opção 1 — Fibropapilomatose (FP / ChHV5) em tartarugas-verdes (*Chelonia mydas*)**, calibrada na série histórica real de 36 anos (1983–2018; $N = 4.149$ capturas) da *Indian River Lagoon*, Flórida (Kelley et al., 2022, *Ecosphere*, Dryad DOI `10.5061/dryad.ttdz08kzn`, licença CC0).

---

## Fase 2 — Planejamento e Aquisição Auditada do Dataset Real

### Prompt 3 (Planejamento técnico e aprovação)
> "Monte um planejamento para seguir com a opção 1."
>
> "Pode seguir com o 'Plano Projeto Op1 Tartarugas' e essas são respostas para suas perguntas: 1. Já adicionei o plugin do GitHub no Antigravity, pode usar um nome de repositório que se enquadre com o projeto + o nome da disciplina. 2. Sim. 3. Pode."

### Prompt 4 (Resolução de acesso aberto ao dataset oficial)
> "Não consegui baixar [no Dryad], está pedindo 3 semanas de carência para baixar. Consegue encontrá-lo em algum outro local, como por exemplo algum repositório do GitHub? Vasculhe a web atrás dele, caso não ache após muito esforço, acredito que teremos que partir para outro."

**Verificação de integridade:** localização do **espelho público oficial no Zenodo** (registro `5797006`, licença CC0-1.0) contendo o arquivo idêntico `FPdataset_Kelley_et_al_UCF.xlsx` (261.696 bytes), validado byte a byte via hash **SHA-256** contra o manifesto oficial da API do Dryad (`593bcdaf9ea686fba345aa16f3b57efcd6a27ce5953694d495a964a759a1b25d`), com auditoria adicional do script R original de Kelley et al. (Zenodo `5822712`) para confirmar a semântica exata das colunas `y0`, `y1` e `y2`.

---

## Fase 3 — Engenharia Científica, Verificação Matemática e Ajustes Críticos

Durante a construção dos módulos `src/data_pipeline.py`, `src/models.py`, `src/analysis.py`, `src/fitting.py`, `src/interventions.py`, `src/plotting.py` e `tests/test_models.py`, aplicamos validações rigorosas que corrigiram sutilezas importantes:

1. **Verificação de invariantes matemáticos (`tests/test_models.py`):** 9 testes unitários automatizados asseguram conservação de massa ($\sum \text{compartimentos} = 1$), positividade estrita, convergência ao tamanho final epidêmico (Eq. 2.7), mudança de estabilidade em $R_0 = 1$, erro $< 10^{-9}$ da transformação logarítmica de Dietz (1976) frente ao RK45, impacto de mortalidade da Sec. 2.2.1 (Fig. 2.8), estabilidade no círculo unitário de Reed–Frost (Sec. 2.7) e equivalência exata das fórmulas fechadas vetorizadas de coorte contra a exponencial matricial `scipy.linalg.expm`.
2. **Descoberta e correção de simetria/identificabilidade no SEIR e SICR:**
   - Na calibração de coorte por `SCL`, verificou-se analiticamente que $p_I(a)$ no SEIR é simétrico em $(\lambda, \sigma)$, motivando o reporte explícito do perfil de verossimilhança em $1/\sigma \in [0{,}10;\, 1{,}25]$ ano e da invariância adimensional de $R_0$ frente à taxa de crescimento somático $g \in \{3, 4, 5\}$ cm/ano.
   - Na análise contrafactual com portadores assintomáticos (SICR), refinou-se a formulação algébrica para distinguir explicitamente a via pós-clínica (Keeling & Rohani Eqs. 2.56–2.59, onde a remoção clínica $\alpha_{\mathrm{clin}}$ desvia sintomáticos diretamente para $R$ sem alimentar $C$) da via subclínica documentada para ChHV5 (fração $q$ que entra diretamente em $C$ sem tumor visível, gerando o piso irredutível $R_0^{\mathrm{port}} = 1{,}22 > 1$).
3. **Inspeção visual iterativa das figuras e páginas do PDF:** todas as 5 figuras geradas em 300 DPI (`paper/figures/fig1..fig5.png`) e todas as páginas compiladas de `paper/main.pdf` foram inspecionadas visualmente para eliminar sobreposições de legendas/anotações, uniformizar a notação numérica em português (vírgula decimal) e garantir aderência estrita ao limite de 2 a 6 páginas no formato *Nature Scientific Reports*.

---

## Fase 4 — Adequação ao Formato de Submissão da Turma e Síntese de Contribuição

### Prompt 5 (Alinhamento ao formato da turma e destaque de contribuição nos Resultados)
> "Está bom, mas o artigo não está no formato correto. Analise essa planilha e veja como é o modelo a partir do trabalho de outros alunos. Também tente nos resultados mostrar como o trabalho contribui para o campo de pesquisa de forma breve."

**Ajustes realizados e verificados:**
- Conversão de `paper/main.tex` para o layout canônico de submissão da *Nature Scientific Reports* utilizado pela turma (coluna única `10pt`, A4, margens equilibradas, `authblk`, afiliação oficial `DEINFO / BSI / UFRPE`, seções limpas sem numeração e seções obrigatórias finais de disponibilidade e conflito de interesses), fechando em **6 páginas exatas** sem avisos de compilação (`0 Overfull/Underfull`).
- Inclusão da subseção breve **Contribuição para o campo de pesquisa** ao final de **Resultados**, sintetizando o avanço metodológico frente às regressões fenomenológicas prévias e o impacto direto para políticas de conservação marinha.

