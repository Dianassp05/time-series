# Plano de trabalho: Deliverable 2

**Entrega:** terça-feira, **24 de novembro**.
**O que pedem:** notebook reprodutível com preparação dos dados, análise exploratória e **ajuste de modelos** (o relatório fica para depois de o notebook estar fechado).

Já temos a preparação dos dados e a análise exploratória (secções 1 a 7 do `Time_series.ipynb`, mais a secção 8, que já tem a divisão em treino e teste). O que falta é a parte dos modelos: testes de estacionariedade, identificação, ajuste, diagnóstico dos resíduos e previsão. Dividimos essa parte em três blocos, um para cada uma.

Seguimos o método que a professora ensina nas aulas (o procedimento de Box–Jenkins: identificar, estimar, diagnosticar, escolher e prever). No fim do ficheiro há uma lista com o sítio exato, nos materiais da aula, de cada coisa que vamos usar.

| Quem | Bloco | Secções do notebook |
|---|---|---|
| **Beatriz** | Estacionariedade e identificação | 9 e 10, mais o ambiente |
| **Soraia** | Baselines, avaliação, previsões e conclusões | 13 e 14 |
| **Diana** | Modelos, diagnóstico e integração | 11 e 12 |

## Dependências entre as tarefas

Não há datas por tarefa. O que importa é a ordem: o que pode começar já e o que precisa de outra tarefa feita antes. O único prazo é a entrega, a **24 de novembro**.

**Primeiro, uma chamada rápida (30 min)** para confirmar as decisões partilhadas abaixo. Depois, todas trabalham diretamente no `Time_series.ipynb`, cada uma nas suas secções (ver "Como trabalhamos no mesmo notebook").

**Podem começar já, sem esperar por ninguém:** A1 (Beatriz), C1 e C2 (Soraia) e B1 (Diana). Só precisam dos dados e das decisões partilhadas.

**O que depende de quê**

| Tarefa | Precisa de | Porquê |
|---|---|---|
| **A2** (ACF, PACF e candidatos) | A1 | As diferenças a usar saem dos testes |
| **B1** (ajuste dos modelos) | Só das decisões partilhadas | Começa com o modelo airline e um ou dois candidatos com d = 0. A decisão da A1 e os candidatos da A2 acrescentam-se depois |
| **B2** (diagnóstico) e **B3** (previsões) | B1 | Precisam dos modelos já ajustados |
| **C3** (juntar os modelos à comparação) | B3 e C2 | Usa as previsões da Diana e a função e a tabela da Soraia |
| **C4** (esquemas expanding e rolling) | B1 e C2 | Precisa das ordens dos modelos escolhidos e da função e da tabela da Soraia |
| **B4** (integração) | A1, A2, B1 a B3 e C1 a C5 | Junta tudo no notebook principal |
| **C5** (conclusões) | Os resultados das três: A1, A2, B1 a B3, C3 e C4 | As conclusões resumem a exploração e o que os modelos mostraram, por isso só se escrevem com os números finais |
| **Congelar o notebook** | B4 e C5 | *Restart and Run All* sem erros |
| **Relatório** | Notebook congelado | Usa os números e as observações das secções |
| **Extras** | A parte principal de cada uma | Só se houver tempo |

## Decisões partilhadas (não mudar sem falar)

- **Escala:** os modelos ajustam-se na série em **log**, e as previsões voltam à escala original (meses) com `np.exp`.
- **Diferenciação (ainda não está fixada):** decide-se na A1 com os testes da professora, primeiro as diferenças sazonais (`nsdiffs`, D) e depois as normais (`ndiffs`, d) sobre a série já diferenciada sazonalmente, confirmando com ADF e KPSS. Pode dar d = 0 ou d = 1, por isso a Diana ajusta candidatos das duas famílias até a A1 fechar. O período sazonal é 12.
- **Treino e teste:** o teste são os **últimos 24 meses** (set 2024 a ago 2026) e o treino é tudo o que vem antes.
- **Como se escolhe um modelo (método da professora):** os parâmetros têm de ser significativos e os resíduos não correlacionados; depois compara-se por **AICc** e BIC, só entre modelos com a mesma diferenciação e preferindo o mais simples. O melhor ajuste não é necessariamente a melhor previsão, e isso decide-se no conjunto de teste.
- **Nomes e funções comuns.** A divisão em treino e teste está na secção 8, e os imports todos estão no setup (secção 1). As funções são escritas por quem as usa, na sua secção. O bloco abaixo é o código de referência:

```python
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox

TEST_MONTHS = 24
y_train, y_test = y.iloc[:-TEST_MONTHS], y.iloc[-TEST_MONTHS:]
log_train = np.log(y_train)


def evaluate_forecast(y_true, y_pred, y_train=None):
    """ME, MAE, RMSE, MPE, MAPE (and MASE if y_train is given); series in months."""
    err = y_true - np.asarray(y_pred)
    out = {"ME": err.mean(), "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
           "MPE (%)": (err / y_true).mean() * 100, "MAPE (%)": (err.abs() / y_true).mean() * 100}
    if y_train is not None:
        out["MASE"] = err.abs().mean() / y_train.diff().abs().mean()
    return out


def fit_sarima(series, order, seasonal_order=(0, 0, 0, 0)):
    """SARIMA fitted by maximum likelihood; returns the statsmodels results object."""
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False)


def one_step_forecasts(series, n_test, order, seasonal_order, window=None):
    """1-step-ahead forecasts of the last n_test months of `series` (log scale).
    window=None: expanding window; window=k: rolling window of k months."""
    preds = []
    for i in range(n_test):
        end = len(series) - n_test + i
        start = 0 if window is None else end - window
        preds.append(fit_sarima(series.iloc[start:end], order, seasonal_order).forecast(1).iloc[0])
    return pd.Series(preds, index=series.index[-n_test:])
```

**O que já está no notebook:** a divisão em treino e teste (secção 8), e, na secção 11, a função `fit_sarima`, a função `sarima` da professora (com a fonte indicada) e o dicionário `chosen_models`, e na secção 12 o dicionário `forecasts`. **As outras funções escreve-as quem as usa, na sua secção:** a **Beatriz** copia `nsdiffs` e `ndiffs` (secção 9) e `acf2` (secção 10) da célula "Helper functions" do `SARIMA_ModellingI.ipynb`, com a fonte num comentário, e a **Soraia** cola `evaluate_forecast` e `one_step_forecasts` do bloco de cima na secção 13. Para mudar uma célula partilhada (o setup e a secção 8), é preciso avisar.

## Como trabalhamos no mesmo notebook

Como as secções já existem, escrevemos todas no `Time_series.ipynb`. Isto poupa copiar células no fim, mas pede algum cuidado, porque o ficheiro é um só e o git junta mal duas pessoas a mudar o mesmo ficheiro ao mesmo tempo.

**Regras do git**

1. **`git pull` antes de começar** a trabalhar, sempre.
2. **Cada uma edita só as suas secções:** Beatriz as 9 e 10, Diana a 8, a 11 e a 12, Soraia a 13 e a 14.
3. **Commits pequenos e frequentes**, e `git push` logo a seguir. Avisem o grupo quando fizerem push, para as outras fazerem pull.
4. **Nunca carreguem o ficheiro inteiro pelo site do GitHub** ("Upload files" ou "Update Time_series.ipynb" com uma versão antiga): isso apaga o trabalho das outras. Usem sempre pull e push.
5. Se o git disser que há um **conflito** em `Time_series.ipynb`, não o resolvam à mão, falem no grupo.

**Como as secções passam resultados umas às outras.** Como é um só ficheiro e um só kernel, usem estes nomes:

| Quem produz | Variável | O que tem |
|---|---|---|
| Beatriz, fim da A1 | `D_order` e `d_order` | número de diferenças sazonais e normais |
| Beatriz, fim da A2 | `candidates` | tabela (DataFrame) com `Model`, `order`, `seasonal_order` e `reason` |
| Diana, B1 (secção 11) | `chosen_models` | dicionário `nome: (order, seasonal_order)` dos modelos escolhidos, criado nessa secção |
| Diana, B3 (secção 12) | `forecasts` | previsões dos 24 meses de teste, em meses (dicionário `nome: Series`), criado nessa secção |
| Soraia, C1 e C2 (secção 13) | `forecasts` | acrescenta os baselines e depois usa tudo o que lá estiver |

Cada uma pode trabalhar sem esperar: quem precisa de uma variável que ainda não existe usa valores provisórios (por exemplo, a Diana usa as ordens do modelo airline) e troca-os quando a outra acabar.

**Se isto der problemas**, voltamos ao plano anterior: cada uma num notebook próprio e copia-se as células no fim. Digam cedo, não à última hora.

## Regras para todas

- Trabalhamos todas no `Time_series.ipynb`, cada uma **só nas suas secções** (ver a tabela no início). Para mudar uma célula partilhada (o setup e a secção 8), é preciso avisar.
- O texto é em **inglês**, em estilo de relatório. Uma etapa por célula, com um título em cima.
- Quando usarem uma função ou um método dos materiais da professora, **indiquem a fonte num comentário** (por exemplo `# adapted from SARIMA_ModellingI.ipynb`).
- Cada secção acaba com um "Observations": 1 ou 2 parágrafos que dizem o que se viu, **com números que o código imprime**. Não se escreve nenhum número que não venha do código.

---

## Beatriz: estacionariedade e identificação

### A1. Estacionariedade e número de diferenças (secção 9)

Seguir o procedimento da professora (`UnitRoots.pdf` e `BuildingModels.pdf`, ver as referências no fim): decidir **quantas diferenças** são necessárias, primeiro as sazonais e depois as normais.

1. Copiar as funções `nsdiffs` e `ndiffs` da célula "Helper functions" do notebook `SARIMA_ModellingI.ipynb`. Só precisam de `statsmodels` e `scipy`, e devem ter um comentário a dizer de onde vêm.
2. **D:** `D = nsdiffs(log_train)`.
3. **d:** `ndiffs` aplicado à série já diferenciada sazonalmente (se D = 1): `d = ndiffs(log_train.diff(12).dropna())`.
4. Confirmar com **ADF e KPSS** numa tabela, nestas séries do **treino**: `y_train`, `log_train`, `log_train.diff(12)`, `log_train.diff()` e `log_train.diff().diff(12)`.

```python
from statsmodels.tsa.stattools import adfuller, kpss


def stationarity_tests(series, regression="c"):
    s = series.dropna()
    return {"ADF p-value": adfuller(s, regression=regression)[1],
            "KPSS p-value": kpss(s, regression=regression, nlags="auto")[1]}
```

- Usar `regression="ct"` nas séries `y_train` e `log_train` (têm tendência) e `regression="c"` nas diferenciadas.
- O KPSS pode avisar que o p-value está fora da tabela. É normal, e o valor mostrado (0.01 ou 0.1) é o limite da tabela.
- Lembrem-se das hipóteses: **ADF** tem H0 = "há raiz unitária" (queremos rejeitar, p < 0.05). **KPSS** tem H0 = "é estacionária" (queremos **não** rejeitar, p > 0.05).
- **Não assumam o resultado.** O d = 1 e D = 1 do início era só provisório. Se os testes derem d = 0, é uma conclusão válida, e as duas famílias de modelos ficam como candidatas. Se o ADF e o KPSS discordarem, digam-no.

**O que entregar:**
- A tabela com as séries, os dois p-values e uma coluna "conclusion", e os valores de D e d dados por `nsdiffs` e `ndiffs`.
- Um parágrafo de Observations que conclui **quantas diferenças são necessárias** (d e D), com os números que o código imprime.
- Guardar o resultado nas variáveis `D_order` e `d_order` (os números inteiros de diferenças sazonais e normais).

### A2. ACF, PACF e modelos candidatos (secção 10)

Copiar para a secção 10 a função `acf2` (da mesma célula "Helper functions" de `SARIMA_ModellingI.ipynb`, com a fonte num comentário) e usá-la para fazer a ACF e a PACF, com os lags em unidades de 12 meses e as bandas de ±2/√n, da série **depois da diferenciação decidida na A1**. Se a A1 não for conclusiva, façam os gráficos para as duas hipóteses (por exemplo só com a diferença sazonal, e com as duas diferenças).

```python
d = log_train.diff(12).dropna()          # replace by the differencing decided in A1
_ = acf2(d, max_lag=48)
```

Usar a regra do slide final de `MA(q).pdf`:
- **AR(p):** a ACF decai e a PACF corta depois de p.
- **MA(q):** a ACF corta depois de q e a PACF decai.
- Olhar também para os **lags 12, 24, 36** (parte sazonal: P e Q).

**O que entregar:**
- Os gráficos.
- Uma **tabela de 4 a 6 candidatos** com as colunas `Model | order | seasonal_order | reason`, com a diferenciação da A1 já incluída nas ordens (o `d` e o `D`). Por exemplo, o modelo "airline" `(0,1,1)(0,1,1,12)` é um candidato da família com d = 1. Se a A1 deixar as duas famílias abertas, incluam candidatos de ambas.
- Um parágrafo de Observations a justificar cada candidato pelos gráficos.
- Guardar a tabela de candidatos na variável `candidates` (um DataFrame).

---

## Soraia: baselines, avaliação e previsões

### C1. Baselines (secção 13)

Criar modelos de referência, avaliados no conjunto de teste (últimos 24 meses), na escala original:

```python
# naive: repeats the last observed value
naive = pd.Series(y_train.iloc[-1], index=y_test.index)

# seasonal naive: repeats the last 12 observed months
seasonal_naive = pd.Series(np.tile(y_train.iloc[-12:].values, TEST_MONTHS // 12 + 1)[:TEST_MONTHS],
                           index=y_test.index)
```

Acrescentar o **Holt-Winters** (suavização exponencial), nas duas versões, como a professora mostra em `ExponentialSmoothing.ipynb` (aditiva e multiplicativa):

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw_add = ExponentialSmoothing(y_train, trend="add", damped_trend=True,
                              seasonal="add", seasonal_periods=12).fit()
hw_mul = ExponentialSmoothing(y_train, trend="add", damped_trend=True,
                              seasonal="mul", seasonal_periods=12).fit()
holt_winters_add, holt_winters_mul = hw_add.forecast(TEST_MONTHS), hw_mul.forecast(TEST_MONTHS)
```

### C2. Tabela de comparação e gráfico (secção 13)

- Acrescentar as previsões ao dicionário `forecasts` (a Diana cria-o na secção 12): `forecasts.update({"Naive": naive, "Seasonal naive": seasonal_naive, "Holt-Winters (additive)": holt_winters_add, "Holt-Winters (multiplicative)": holt_winters_mul})`. Os modelos da Diana já lá estarão, ou são acrescentados quando ela os der.
- Na primeira célula da secção 13, para poderem trabalhar antes de a Diana ter a secção 12 pronta: `if "forecasts" not in globals(): forecasts = {}`. Assim não apagam o que a Diana já lá tiver.
- Construir uma tabela com `evaluate_forecast(y_test, previsão, y_train)`, uma linha por modelo, com **ME, MAE, RMSE, MPE, MAPE e MASE**, **ordenada por RMSE**.
- Fazer um gráfico com os últimos 5 anos do treino, o teste real e as previsões de cada modelo (cores distintas, legenda, título e eixos com nome).

Escrevam as células de forma a que acrescentar um modelo novo seja só acrescentar uma entrada ao dicionário e voltar a correr.

### C3. Ligar os modelos da Diana

- Quando a Diana der os modelos (as previsões já em meses), acrescentá-los ao dicionário e refazer a tabela e o gráfico.
- Escrever o **Observations**: qual o melhor modelo e por quanto, se os modelos complexos vencem os baselines, e se o modelo com melhor ajuste (AICc) é também o que prevê melhor. A professora mostra um caso em que não é (exemplo `Forecasting-2020`).

### C4. Esquemas de avaliação: expanding e rolling

A professora compara formas de avaliar as previsões (`forecasting_2024.pdf`, slides 20 a 26, e o notebook `SARIMA_ModellingandForecasting.ipynb`). Além do **corte fixo** (previsão a 24 passos com um único ajuste), fazer previsões **a 1 passo** nos 24 meses de teste, em dois esquemas:

- **expanding:** o modelo é reestimado todos os meses, com a amostra a crescer;
- **rolling:** o modelo é reestimado todos os meses, com uma janela de tamanho fixo (`len(y_train)`).

```python
log_y = np.log(y)
expanding_fc = np.exp(one_step_forecasts(log_y, TEST_MONTHS, order, seasonal_order))
rolling_fc = np.exp(one_step_forecasts(log_y, TEST_MONTHS, order, seasonal_order, window=len(y_train)))
```

- Fazer para os modelos em `chosen_models` (a Diana cria-o e guarda lá as ordens na secção 11), com um ciclo `for name, (order, seasonal_order) in chosen_models.items()`. Cada um demora cerca de 30 segundos.
- Acrescentar ao dicionário `forecasts` com nomes como "SARIMA (1-step, expanding)" e juntar à tabela.
- Observations: os esquemas dão o mesmo ranking que o corte fixo? A janela rolling ajuda quando o modelo é instável, por exemplo com quebras estruturais (slide 26)?

### C5. Conclusões (secção 14)

As conclusões fecham o notebook. A Soraia escreve-as na secção 14, a substituir as conclusões atuais (que passam a cobrir também os modelos, e não só a exploração).

- Escrever em **inglês, em texto corrido** (parágrafos, sem listas de pontos), no mesmo estilo das observações das outras secções.
- Usar só números que o notebook imprime. Se um número ainda não existir, pedir à autora da secção.
- Estrutura sugerida, em 4 a 5 parágrafos:
  1. **As características da série:** sazonalidade de 12 meses, tendência-ciclo, variabilidade, períodos invulgares. Podem reaproveitar as conclusões que já existem no notebook e encurtá-las.
  2. **Estacionariedade e identificação:** o que os testes mostraram (A1), as diferenças necessárias e os candidatos escolhidos (A2).
  3. **Modelos:** o que o AIC e o BIC disseram, qual ou quais os modelos escolhidos e se os resíduos parecem ruído branco (B1 e B2).
  4. **Previsões:** como se comparam os modelos com os baselines no conjunto de teste, e o que isso quer dizer (C3 e C4).
  5. **Limitações e próximos passos:** o que ficou por testar ou por resolver (por exemplo as quebras estruturais e os períodos de crise) e o que fariam a seguir.
- Escrever diretamente na secção 14, só depois de os resultados das outras estarem fechados. O texto atual das conclusões serve de base e vai sendo reescrito (o histórico do git guarda a versão anterior).

---

## Diana: modelos, diagnóstico e integração

### B1. Ajuste dos modelos (secção 11)

- Ajustar no **treino em log**. Começar já com o modelo airline `(0,1,1)(0,1,1,12)` e com um ou dois candidatos com d = 0 (por exemplo `(1,0,1)(0,1,1,12)`), sem esperar pela A1. Depois acrescentar os candidatos da A2, **das duas famílias** (d = 0 e d = 1) se a A1 não excluir nenhuma.
- Usar o `sarima()` da professora (está na secção 11, logo a seguir à `fit_sarima`) para ver, de cada modelo, a tabela dos parâmetros com p-values e o diagnóstico dos resíduos.
- Comparar por **AICc e BIC** numa tabela, **só entre modelos com a mesma diferenciação**, preferindo o mais simples (um modelo com mais parâmetros pode ajustar melhor e prever pior).
- Escolher 2 ou 3 modelos para prever, de preferência de famílias diferentes.
- Guardar as ordens dos modelos escolhidos em `chosen_models` (criado na secção 11), como `chosen_models["airline"] = ((0, 1, 1), (0, 1, 1, 12))`. Se a tabela `candidates` da A2 já existir, usá-la.

### B2. Diagnóstico dos resíduos (secção 12)

A lista da professora (`BuildingModels.pdf` slides 24 e 25, `Modelling_ARMA_2024.pdf` slides 35 a 37):

- **Parâmetros significativos:** o zero não pode estar dentro de estimativa ± 2 erros-padrão. Os não significativos devem ser retirados ou discutidos.
- **Resíduos padronizados** sem estrutura, e a **ACF dos resíduos** dentro das bandas.
- **Ljung–Box** com os p-values por lag, com os graus de liberdade ajustados ao número de parâmetros (o `sarima()` já faz isto).
- **Normalidade e valores atípicos:** Q–Q plot, histograma e boxplot dos resíduos.
- **Resíduos ao quadrado**, para ver se há agrupamento de volatilidade.

Observations: o modelo é adequado (resíduos não correlacionados **e** parâmetros significativos)? Se não, voltar à identificação, como no procedimento da professora.

### B3. Previsões

- Prever os 24 meses de teste, voltar à escala original com `np.exp` e juntar ao dicionário `forecasts` (criado na secção 12).
- Fazer a **tabela de previsões com intervalos de 95%** e ver a cobertura, como no exercício 3 de `Exercises on Forecasting.html`:

```python
fc = res.get_forecast(TEST_MONTHS)
ci = np.exp(fc.conf_int(alpha=0.05))
tab = pd.DataFrame({"True": y_test, "Forecast": np.exp(fc.predicted_mean).values,
                    "Lower": ci.iloc[:, 0].values, "Upper": ci.iloc[:, 1].values}, index=y_test.index)
tab["APE (%)"] = (tab["True"] - tab["Forecast"]).abs() / tab["True"] * 100
tab["CI contains true"] = (tab["Lower"] <= tab["True"]) & (tab["True"] <= tab["Upper"])
print(f"Coverage of the 95% interval: {tab['CI contains true'].mean():.0%}")
```

### B4. Integração e fecho

- Ler o notebook inteiro, corrigir as pendências da última revisão e atualizar o índice (*Contents*) se houver títulos novos.
- Ler as **conclusões** da Soraia (C5) na secção 14 e ver se batem com os resultados.
- Fazer *Restart and Run All* sem erros, guardar com os outputs e fazer o commit final.

---

## Extras (só depois de o núcleo estar fechado)

Com o prazo mais largo, estas três coisas melhoram o trabalho, mas **só se fazem depois de a sua parte principal estar entregue e a funcionar**. Se não houver tempo, ficam de fora e o notebook continua completo.

| Quem | Extra | Ideia |
|---|---|---|
| **Beatriz** | Quebras estruturais e períodos de crise | Verificar formalmente as possíveis quebras em 2008 e 2022 (por exemplo com um teste CUSUM) e ver se os modelos ajustados só ao período recente (por exemplo desde 1990) prevêem melhor |
| **Soraia** | Erro por horizonte | Ver como o erro cresce com o número de passos à frente (a professora mostra que cresce) e se o ranking dos modelos muda para horizontes curtos e longos |
| **Diana** | Intervenções e volatilidade | Variáveis de intervenção para 2008 e 2020 nos modelos SARIMA, e um modelo GARCH nos resíduos se os resíduos ao quadrado mostrarem agrupamento (precisa de `pip install arch`) |

---

## Referências da professora (onde está cada coisa)

As pastas são as que estão em `time_series/`. Usem estes sítios quando tiverem dúvidas sobre o método.

| Tarefa | Onde |
|---|---|
| **A1** (número de diferenças) | `Time series models/SARIMA Models/UnitRoots.pdf` (slides 2 a 15), `Statistical modelling modelling with SARIMA models/Slides/BuildingModels.pdf` (slides 17 a 20), e as funções `ndiffs` e `nsdiffs` em `.../Examples modelling with ARMA and SARIMA/SARIMA_ModellingI.ipynb` |
| **A2** (ACF, PACF e candidatos) | `BuildingModels.pdf` (slides 21 a 23), `Time series models/MA models/MA(q).pdf` (slide 12), e a função `acf2` no `SARIMA_ModellingI.ipynb` |
| **B1 e B2** (ajuste, escolha e diagnóstico) | `BuildingModels.pdf` (slides 24 a 33 e 37, o aviso sobre sobreajuste), `Modelling_ARMA_2024.pdf` (slides 30 a 39), e a função `sarima` no `SARIMA_ModellingI.ipynb` |
| **B3, C2, C3 e C4** (previsões, medidas e esquemas) | `Forecasting/Slides Forecasting/forecasting_2024.pdf` (slides 15 a 26 para as medidas e os esquemas, 52 e 53 para o SARIMA e os intervalos), `Forecasting/Forecasting examples/SARIMA_ModellingandForecasting.ipynb` (as quatro estratégias), `Forecasting-2020.Rmd` (exemplo com uma série do FRED) e `Forecasting/Exercises on Forecasting.html` (exercício 3) |
| **C1** (baselines e Holt-Winters) | `Forecasting/Slides Forecasting/slides19_exponentialSmoothing.pdf`, `forecasting_2024.pdf` (slides 54 e 55) e `Forecasting/Forecasting examples/ExponentialSmoothing.ipynb` |

---

## Estrutura final do notebook

| # | Secção | Quem |
|---|---|---|
| 1 a 7 | Preparação, exploração, transformação, decomposição e observações invulgares | já feito |
| 8 | Train and test split | já feito (Diana) |
| 9 | Stationarity tests | Beatriz |
| 10 | Model identification | Beatriz |
| 11 | Model fitting | Diana |
| 12 | Residual diagnostics | Diana |
| 13 | Forecast evaluation | Soraia |
| 14 | Conclusions | Soraia |
