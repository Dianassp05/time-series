# Plano de trabalho: Deliverable 2

**Entrega:** terça-feira, **24 de novembro**.
**O que pedem:** notebook reprodutível com preparação dos dados, análise exploratória e **ajuste de modelos** (o relatório fica para depois de o notebook estar fechado).

Já temos a preparação dos dados e a análise exploratória (secções 1 a 7 do `Time_series.ipynb`). O que falta é a parte dos modelos: testes de estacionariedade, identificação, ajuste, diagnóstico dos resíduos e previsão. Dividimos essa parte em três blocos, um para cada uma.

| Quem | Bloco | Secções do notebook |
|---|---|---|
| **Beatriz** | Estacionariedade e identificação | 8 e 9, mais o ambiente |
| **Soraia** | Baselines, avaliação, previsões e conclusões | 12 e 13 |
| **Diana** | Modelos, diagnóstico e integração | 10 e 11 |

## Dependências entre as tarefas

Não há datas por tarefa. O que importa é a ordem: o que pode começar já e o que precisa de outra tarefa feita antes. O único prazo é a entrega, a **24 de novembro**.

**Primeiro, uma chamada rápida (30 min)** para confirmar as decisões partilhadas abaixo. Cada uma cria depois o seu notebook de trabalho.

**Podem começar já, sem esperar por ninguém:** A1 (Beatriz), C1 e C2 (Soraia) e B1 (Diana). Só precisam dos dados e das decisões partilhadas.

**O que depende de quê**

| Tarefa | Precisa de | Porquê |
|---|---|---|
| **A2** (ACF, PACF e candidatos) | A1 | As diferenças a usar saem dos testes |
| **B1** (ajuste dos modelos) | Só das decisões partilhadas | Começa com o modelo airline e alguns genéricos. Os candidatos da A2 acrescentam-se depois |
| **B2** (diagnóstico) e **B3** (previsões) | B1 | Precisam dos modelos já ajustados |
| **C3** (juntar os modelos à comparação) | B3 e C2 | Usa as previsões da Diana e a função e a tabela da Soraia |
| **B4** (integração) | A1, A2, B1 a B3 e C1 a C4 | Junta tudo no notebook principal |
| **C4** (conclusões) | Os resultados das três: A1, A2, B1 a B3 e C3 | As conclusões resumem a exploração e o que os modelos mostraram, por isso só se escrevem com os números finais |
| **Congelar o notebook** | B4 e C4 | *Restart and Run All* sem erros |
| **Relatório** | Notebook congelado | Usa os números e as observações das secções |
| **Extras** | A parte principal de cada uma | Só se houver tempo |

## Decisões partilhadas (já fixadas, não mudar sem falar)

- **Escala:** os modelos ajustam-se na série em **log**, e as previsões voltam à escala original (meses) com `np.exp`.
- **Diferenciação provisória:** d = 1 e D = 1, com período sazonal 12. A Beatriz confirma ou corrige na A1.
- **Treino e teste:** o teste são os **últimos 24 meses** (set 2024 a ago 2026) e o treino é tudo o que vem antes.
- **Nomes e funções comuns.** Colar este bloco no início do notebook de trabalho de cada uma:

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

TEST_MONTHS = 24
y_train, y_test = y.iloc[:-TEST_MONTHS], y.iloc[-TEST_MONTHS:]
log_train = np.log(y_train)


def evaluate_forecast(y_true, y_pred):
    """MAE, RMSE and MAPE of a forecast; both series in months (original scale)."""
    err = y_true - y_pred
    return {"MAE": err.abs().mean(),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "MAPE (%)": (err.abs() / y_true).mean() * 100}


def fit_sarima(series, order, seasonal_order=(0, 0, 0, 0)):
    """SARIMA fitted by maximum likelihood; returns the statsmodels result."""
    return SARIMAX(series, order=order, seasonal_order=seasonal_order,
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
```

O código de cima assume que `y` já existe (a série mensal com índice de datas, criada na secção 2 do notebook principal). Para trabalhar sozinha, basta copiar as células da secção 2 (carregar o CSV e criar `y`).

## Regras para todas

- Cada uma trabalha no **seu próprio notebook** (`trabalho_beatriz.ipynb`, `trabalho_soraia.ipynb`) e só faz commit desse ficheiro. Assim evitamos conflitos no notebook principal.
- O texto é em **inglês**, em estilo de relatório. Uma etapa por célula, com um título em cima.
- Cada secção acaba com um "Observations": 1 ou 2 parágrafos que dizem o que se viu, **com números que o código imprime**. Não se escreve nenhum número que não venha do código.

---

## Beatriz: estacionariedade e identificação

### A1. Testes de estacionariedade (secção 8)

Aplicar os testes **ADF** e **KPSS** (slides `UnitRoots.pdf`) a quatro séries do **treino**:

1. `y_train`
2. `log_train`
3. a primeira diferença do log: `log_train.diff()`
4. a primeira e a sazonal: `log_train.diff().diff(12)`

```python
from statsmodels.tsa.stattools import adfuller, kpss


def stationarity_tests(series, regression="c"):
    s = series.dropna()
    return {"ADF p-value": adfuller(s, regression=regression)[1],
            "KPSS p-value": kpss(s, regression=regression, nlags="auto")[1]}
```

- Usar `regression="ct"` nas séries 1 e 2 (têm tendência) e `regression="c"` nas séries 3 e 4.
- O KPSS pode avisar que o p-value está fora da tabela. É normal, e o valor mostrado (0.01 ou 0.1) é o limite da tabela.
- Lembrem-se das hipóteses: **ADF** tem H0 = "há raiz unitária" (queremos rejeitar, p < 0.05). **KPSS** tem H0 = "é estacionária" (queremos **não** rejeitar, p > 0.05).

**O que entregar:**
- Uma tabela com as quatro séries, os dois p-values e uma coluna "conclusion".
- Um parágrafo de Observations que conclui **quantas diferenças são necessárias** (d e D) e se confirma o d = 1 e D = 1.

### A2. ACF, PACF e modelos candidatos (secção 9)

Fazer os gráficos de ACF e PACF (48 lags) da série depois da diferenciação que a A1 decidir (por defeito `log_train.diff().diff(12)`):

```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(d, lags=48, ax=axes[0])
plot_pacf(d, lags=48, ax=axes[1], method="ywm")
plt.show()
```

(`d` é a série diferenciada, sem os `NaN` do início: `d = log_train.diff().diff(12).dropna()`.)

Usar a regra do slide final de `MA(q).pdf`:
- **AR(p):** a ACF decai e a PACF corta depois de p.
- **MA(q):** a ACF corta depois de q e a PACF decai.
- Olhar também para os **lags 12, 24, 36** (parte sazonal: P e Q).

**O que entregar:**
- Os dois gráficos.
- Uma **tabela de 4 a 6 candidatos** com as colunas `Model | order | seasonal_order | reason`. Por exemplo, o modelo "airline" `(0,1,1)(0,1,1,12)` já é um candidato (o lag 12 negativo depois de diferenciar sugere um termo MA sazonal). Acrescentem os outros que os gráficos justificarem.
- Um parágrafo de Observations a justificar cada candidato.

---

## Soraia: baselines, avaliação e previsões

### C1. Baselines (secção 12)

Criar dois modelos de referência, avaliados no conjunto de teste (últimos 24 meses), na escala original:

```python
# naive: repeats the last observed value
naive = pd.Series(y_train.iloc[-1], index=y_test.index)

# seasonal naive: repeats the last 12 observed months
seasonal_naive = pd.Series(np.tile(y_train.iloc[-12:].values, TEST_MONTHS // 12 + 1)[:TEST_MONTHS],
                           index=y_test.index)
```

Acrescentar também o **Holt-Winters** (suavização exponencial), como baseline mais forte:

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw = ExponentialSmoothing(y_train, trend="add", damped_trend=True,
                          seasonal="mul", seasonal_periods=12).fit()
holt_winters = hw.forecast(TEST_MONTHS)
```

### C2. Tabela de comparação e gráfico (secção 12)

- Guardar todas as previsões num dicionário `forecasts = {"Naive": naive, "Seasonal naive": seasonal_naive, "Holt-Winters": holt_winters}`. Os modelos da Diana vão ser acrescentados a este dicionário.
- Construir uma tabela a partir de `evaluate_forecast` com uma linha por modelo (MAE, RMSE e MAPE), **ordenada por RMSE**.
- Fazer um gráfico com os últimos 5 anos do treino, o teste real e as previsões de cada modelo (cores distintas, legenda, título e eixos com nome).

Escrevam as células de forma a que acrescentar um modelo novo seja só acrescentar uma entrada ao dicionário e voltar a correr.

### C3. Ligar os modelos da Diana

- Quando a Diana der os modelos (ou os seus `forecasts`), acrescentá-los ao dicionário e refazer a tabela e o gráfico.
- Escrever o **Observations**: qual o melhor modelo e por quanto, se os modelos complexos vencem os baselines, e uma frase sobre os intervalos se os houver.

### C4. Conclusões (secção 13)

As conclusões fecham o notebook. A Diana cola-as na secção 13 durante a integração (B4), a substituir as conclusões atuais (que passam a ser só da exploração).

- Escrever em **inglês, em texto corrido** (parágrafos, sem listas de pontos), no mesmo estilo das observações das outras secções.
- Usar só números que o notebook imprime. Se um número ainda não existir, pedir à autora da secção.
- Estrutura sugerida, em 4 a 5 parágrafos:
  1. **As características da série:** sazonalidade de 12 meses, tendência-ciclo, variabilidade, períodos invulgares. Podem reaproveitar as conclusões que já existem no notebook e encurtá-las.
  2. **Estacionariedade e identificação:** o que os testes mostraram (A1), as diferenças necessárias e os candidatos escolhidos (A2).
  3. **Modelos:** o que o AIC e o BIC disseram, qual ou quais os modelos escolhidos e se os resíduos parecem ruído branco (B1 e B2).
  4. **Previsões:** como se comparam os modelos com os baselines no conjunto de teste, e o que isso quer dizer (C3).
  5. **Limitações e próximos passos:** o que ficou por testar ou por resolver (por exemplo as quebras estruturais e os períodos de crise) e o que fariam a seguir.
- Escrever primeiro num ficheiro à parte (no `trabalho_soraia.ipynb`, numa célula de texto) e só passar para o notebook principal quando os resultados das outras estiverem fechados.

---

## Diana: modelos, diagnóstico e integração

### B1. Ajuste dos modelos (secção 10)

- Ajustar no **treino em log** o modelo airline `(0,1,1)(0,1,1,12)` e os outros candidatos da tabela da Beatriz (A2) com `fit_sarima`. Começar já com o airline e alguns genéricos (AR, MA, ARMA nas séries diferenciadas), sem esperar pela A2.
- Comparar por **AIC e BIC** numa tabela e escolher 1 ou 2 modelos.

### B2. Diagnóstico dos resíduos (secção 11)

- Para os modelos escolhidos: ACF dos resíduos, teste de **Ljung–Box**, QQ-plot e ACF dos resíduos ao quadrado (para ver se há agrupamento de volatilidade).
- Observations: os resíduos parecem ruído branco? Se não, o que falta?

### B3. Previsões

- Prever os 24 meses de teste, voltar à escala original com `np.exp` e juntar ao dicionário `forecasts` da Soraia.

### B4. Integração e fecho

- Juntar as secções das três (copiar as células dos notebooks de trabalho para o `Time_series.ipynb`), renumerar as secções e atualizar o índice (*Contents*).

---

## Extras (só depois de o núcleo estar fechado)

Com o prazo mais largo, estas três coisas melhoram o trabalho, mas **só se fazem depois de a sua parte principal estar entregue e a funcionar**. Se não houver tempo, ficam de fora e o notebook continua completo.

| Quem | Extra | Ideia |
|---|---|---|
| **Beatriz** | Quebras estruturais e períodos de crise | Verificar formalmente as possíveis quebras em 2008 e 2022 (por exemplo com um teste CUSUM) e ver se os modelos ajustados só ao período recente (por exemplo desde 1990) prevêem melhor |
| **Soraia** | Avaliação com origem móvel | Em vez de um único corte, voltar a ajustar os modelos em vários cortes e fazer a média dos erros, para saber se o ranking dos modelos se mantém |
| **Diana** | Intervenções e volatilidade | Variáveis de intervenção para 2008 e 2020 nos modelos SARIMA, e um modelo GARCH nos resíduos se os resíduos ao quadrado mostrarem agrupamento (precisa de `pip install arch`) |

---

## Estrutura final do notebook

| # | Secção | Quem |
|---|---|---|
| 1 a 7 | Preparação, exploração, transformação, decomposição e observações invulgares | já feito |
| 8 | Stationarity tests | Beatriz |
| 9 | Model identification | Beatriz |
| 10 | Model fitting | Diana |
| 11 | Residual diagnostics | Diana |
| 12 | Forecast evaluation | Soraia |
| 13 | Conclusions | Soraia |
