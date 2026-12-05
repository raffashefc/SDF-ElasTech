## Projeto 3: O detector de fraudes do Banco Elas

Projeto da Trilha de Dados e IA – Banco Elas, desenvolvido pela **Equipe 7**.

Uma Inteligência Artificial em Python que analisa transações bancárias e identifica fraudes. 
O modelo aprende o padrão do golpe escondido na base da equipe e é salvo para ser usado no Projeto Final.

## Resultado em resumo
- **Base:** 1.300 transações simuladas (1.281 após a limpeza), com 52 fraudes (4,06%)
- **Padrão do golpe:** transferências para destinatários novos, com conta de destino recém-criada ou valor múltiplo de R$ 500
- **Modelo escolhido:** Random Forest, com **98,18% de precisão** e **88,55% de recall** na validação cruzada (5 divisões)

## Estrutura do repositório
```
SDF-ElasTech/
├── README.md
└── ml/
    ├── Team7-Projeto3-ElasTech.ipynb   # notebook com todas as etapas
    ├── transacoes_equipe_04.csv        # dados originais
    ├── modelo_fraude.joblib            # modelo treinado (Random Forest)
    └── colunas.joblib                  # colunas e ordem usadas no treino
```

## Como executar
1. Abra o notebook `ml/Team7-Projeto3-ElasTech.ipynb` no Google Colab.
2. Vá em *Ambiente de execução → Executar tudo*.
3. Na primeira célula, envie o arquivo `transacoes_equipe_04.csv` quando for pedido.

## Etapas do projeto

### Parte 1 — Limpar a casa
**Responsável:** Camila Morena

Nesta etapa, foi realizada a limpeza e preparação da base de transações bancárias, com o objetivo de garantir a qualidade dos dados para as próximas fases do projeto.

A base inicial continha **1.300 registros e 15 colunas**. Foram utilizadas funções do Pandas, como `info()`, `describe()`, `isna().sum()` e `duplicated()`, para identificar inconsistências.

**Tratamentos realizados:**
- **Idades inválidas:** 3 idades acima de 100 anos foram substituídas pela mediana (`41`).
- **Valores negativos:** 2 transações com valores negativos foram removidas.
- **Dados ausentes:** 9 registros sem `valor` foram removidos e 9 categorias ausentes foram preenchidas com `nao_informada`.
- **Duplicatas:** 8 registros duplicados foram removidos.
- **Padronização:** os valores da coluna `tipo_transacao` foram uniformizados.
- **Contas de destino:** os dados ausentes foram preservados quando não se aplicavam a depósitos e saques. A coluna `idade_conta_destino_dias` recebeu o valor `-1` nesses casos.

Os tratamentos foram organizados na função `limpar(df)`, permitindo executar a limpeza de forma padronizada.

**Resultado:** a base final ficou com **1.281 registros e 15 colunas**, preparada para as próximas etapas de análise exploratória e treinamento dos modelos de detecção de fraudes.

### Parte 2 — Análise exploratória
**Responsável:** Maria Eduarda Paulino

Após a limpeza da base, usei Python e pandas no Google Colab para entender como as fraudes apareciam nas transações simuladas do Banco Elas. Das **1.281 transações analisadas, 52 eram fraudes (4,06%)**. Como a maioria era legítima, um modelo que classificasse tudo como normal teria quase 96% de acurácia, mas não detectaria nenhuma fraude.

Usei tabelas e gráficos para comparar a **taxa de fraude dentro de cada grupo**, considerando o total de operações de cada um. Encontrei uma taxa de **6,27% nas transferências** e de **6,98% nas operações via Pix**. Também observei que o valor mediano das fraudes foi de **R$ 1.000,00**, contra **R$ 225,86** nas transações legítimas.

O histórico do destinatário foi um dos sinais que mais se destacaram: entre as transferências, a taxa de fraude foi de **23,90% para destinatários novos**, contra **0,33% para os conhecidos**. Isso não significa que enviar dinheiro para um destinatário novo seja fraude, mas mostrou que, nessa base, valia a pena investigar esse sinal junto com a idade da conta de destino e os valores múltiplos de R$ 500 na etapa seguinte.

### Parte 2.2 — Investigação de hipóteses e engenharia de atributos
**Responsável:** Maria Douracy Freire Carneiro

Em continuação à análise exploratória, foram investigadas quais características das transações poderiam estar associadas às fraudes, buscando identificar padrões que contribuíssem para o treinamento dos modelos.

Inicialmente, foi criada a variável binária `valor_redondo`, que recebe `1` quando o valor da transação é múltiplo de R$ 500 e `0` nos demais casos. A partir dessa nova característica, foram investigadas quatro hipóteses utilizando o `groupby()` do Pandas, tabelas comparativas e visualizações gráficas.

**Principais resultados da investigação:**

| Característica analisada | Transações | Fraudes | Taxa de fraude |
|---|---:|---:|---:|
| Valores não redondos | 1.255 | 40 | 3,19% |
| Valores redondos | 26 | 12 | 46,15% |
| Valores redondos para novos destinatários | 15 | 12 | 80,00% |
| Valores redondos via Pix | 20 | 9 | 45,00% |
| Valores redondos via TED | 6 | 3 | 50,00% |
| Transferências para contas de até 7 dias | 36 | 36 | 100,00% |

Embora os valores redondos apresentassem uma taxa de fraude aproximadamente 11 vezes superior à taxa geral da base (4,06%), essa característica isolada abrangia apenas 12 das 52 fraudes existentes.

A investigação revelou um segundo comportamento relevante: todas as 36 transferências para contas criadas há até sete dias eram fraudulentas, e nenhuma delas possuía valores redondos.

**Padrão do golpe identificado:**

- Transferências com valores múltiplos de R$ 500 para novos destinatários; **ou**
- Transferências para contas de destino criadas há até sete dias.

A combinação desses dois padrões apresentou os seguintes resultados:

| Indicador | Resultado |
|---|---:|
| Transações sinalizadas | 51 |
| Fraudes identificadas | 48 |
| Transações legítimas sinalizadas | 3 |
| Fraudes não identificadas | 4 |
| Taxa de fraude entre as transações sinalizadas | **94,12%** |
| Cobertura das fraudes existentes | **92,31%** |

Esses resultados demonstraram a importância de analisar características complementares, em vez de considerar apenas uma variável isoladamente. Entretanto, representam evidências da base investigada, não métricas de desempenho de um modelo validado em dados independentes.

Por fim, foi disponibilizada a base `df_modelagem`, contendo **1.281 registros e 16 colunas**, com a inclusão da variável `valor_redondo` e a preservação dos dados originais. Foram implementadas verificações automáticas de integridade, permitindo que os modelos fossem posteriormente comparados com e sem a nova variável.

## Parte 3 — Treinar e avaliar o primeiro modelo

**Responsável:** Jamily Alves

### Objetivo
Preparar os dados para o treinamento, desenvolver um primeiro modelo de classificação de transações suspeitas e avaliar sua capacidade de identificar possíveis fraudes no Banco Elas.

### Preparação dos dados
Foi utilizada a base `df_modelagem`, contendo 1.281 registros e 16 colunas, incluindo a variável `valor_redondo`, criada na etapa anterior.

A variável-alvo definida foi `suspeita`, sendo:
- `0`: transação normal;
- `1`: transação suspeita.

As variáveis identificadoras e a data original foram removidas das características utilizadas no treinamento. As variáveis categóricas foram convertidas em valores numéricos utilizando `pd.get_dummies()`.

Ao final da preparação, foram obtidas 27 características numéricas, sem valores ausentes em `X`.

### Treinamento dos modelos
Foram utilizados dois modelos:

- **DummyClassifier:** modelo de referência, utilizado para estabelecer uma comparação inicial.
- **DecisionTreeClassifier:** árvore de decisão utilizada para identificar padrões relacionados às transações fraudulentas.

A base foi dividida em 70% para treinamento e 30% para teste, utilizando estratificação (`stratify=y`) e `random_state=42`.

### Avaliação dos resultados
Os modelos foram avaliados por meio de acurácia, precisão, recall, F1-score e matriz de confusão.

Os resultados obtidos foram:

| Métrica | DummyClassifier | Árvore de Decisão |
|---|---:|---:|
| Acurácia | 95,84% | 99,22% |
| Precisão (fraude) | 0% | 88% |
| Recall (fraude) | 0% | 93,75% |

### Análise dos erros
A árvore de decisão identificou corretamente 15 das 16 fraudes presentes no conjunto de teste.

Foram registrados:
- 15 verdadeiros positivos: fraudes identificadas corretamente.
- 1 falso negativo: fraude não identificada.
- 2 falsos positivos: transações normais classificadas como suspeitas.
- 367 verdadeiros negativos: transações normais identificadas corretamente.

A análise demonstrou que o DummyClassifier, apesar de apresentar uma acurácia de 95,84%, não conseguiu identificar nenhuma fraude. Isso evidencia que a acurácia isoladamente não é suficiente para avaliar modelos em bases desbalanceadas.

### Conclusão
A Árvore de Decisão apresentou resultados superiores ao modelo de referência, conseguindo identificar a maioria das transações fraudulentas.

Também foi observado que a variável `valor_redondo` contribuiu para as decisões do modelo, sendo a segunda característica mais importante, com aproximadamente 27% de importância.

Como limitação, o conjunto de teste continha apenas 16 fraudes, tornando os resultados sensíveis a pequenas variações na divisão dos dados.

Por isso, na Parte 4, os modelos foram submetidos à validação cruzada para uma comparação mais consistente e escolha do modelo mais adequado.

### Parte 4 — Comparar modelos e validar a escolha
**Responsável:** Pâmela Raiane

Foi realizada uma validação cruzada estratificada (*StratifiedKFold*) com 5 divisões para comparar os modelos Árvore de Decisão (*Decision Tree*) e Floresta Aleatória (*Random Forest*), utilizando as métricas de precisão (*Precision*) e revocação (*Recall*).

A Random Forest apresentou o melhor desempenho, alcançando **98,18% de precisão e 88,55% de recall**, enquanto a Árvore de Decisão obteve **88,55% de precisão e 86,55% de recall**.

Também foi avaliada a contribuição da variável criada pela equipe, `valor_redondo`. Com essa variável, a Árvore de Decisão alcançou 88,55% de precisão e 86,55% de recall. Sem ela, os resultados foram de 83,38% de precisão e 84,55% de recall, demonstrando uma contribuição positiva para a identificação de fraudes.

Por fim, foram analisados os custos dos erros de classificação no contexto bancário. Deixar uma fraude passar representa um risco financeiro significativo, enquanto os falsos positivos podem ocasionar bloqueios indevidos de clientes que realizaram transações legítimas. Por esse motivo, o recall recebeu maior prioridade na decisão, sem desconsiderar a importância da precisão.

Com base nos resultados, a **Random Forest foi escolhida como modelo oficial**, por apresentar o melhor desempenho nas duas métricas avaliadas.

### Parte 5 — Salvar o modelo e criar a função de previsão
**Responsável:** Rafaela Freitas

O modelo escolhido na Parte 4 (Random Forest) foi treinado com 100% dos dados limpos e salvo com `joblib` em dois arquivos: `modelo_fraude.joblib`, com o modelo treinado, e `colunas.joblib`, com a lista e a ordem das 27 colunas usadas no treino. Uma conferência recarrega os arquivos e confirma que as previsões são idênticas às do modelo original.

Foi criada a função `prever(transacao: dict) -> dict`, que recebe uma transação nova e repete as mesmas transformações do treino: padroniza o tipo da transação, preenche a categoria ausente, cria a coluna `valor_redondo`, preenche com −1 a idade da conta de destino quando não se aplica, aplica o `get_dummies` e alinha as colunas com as do treino. Ela devolve se a transação é suspeita e a probabilidade de fraude.

Nos testes, uma transação com cara de golpe (PIX de R$ 3.000 para um destinatário novo, com conta criada há 2 dias) foi marcada como **suspeita, com 88% de probabilidade**. Uma compra comum no mercado, para um destinatário conhecido, ficou com **0%**. Esses arquivos e a função são a base para integrar o modelo ao sistema do Projeto Final.

### Desafios bônus

### Bônus — Nível 1: Análise de diferentes limiares de decisão

Foi utilizado o método `predict_proba()` para avaliar como diferentes limiares de decisão influenciam a classificação das transações como suspeitas de fraude.

Foram testados os limiares de **0.5, 0.3 e 0.1**, comparando a quantidade de falsos negativos (FN), falsos positivos (FP) e verdadeiros positivos (TP).

| Limiar | Falsos negativos (FN) | Falsos positivos (FP) | Verdadeiros positivos (TP) |
|---|---:|---:|---:|
| 0.5 | 1 | 3 | 15 |
| 0.3 | 1 | 5 | 15 |
| 0.1 | 1 | 21 | 15 |

A redução do limiar não aumentou a quantidade de fraudes identificadas nesse conjunto de teste. Em contrapartida, elevou o número de falsos positivos, aumentando o risco de sinalizar transações legítimas como suspeitas.

Diante dos resultados, o limiar **0.5 foi mantido**, pois apresentou o melhor equilíbrio entre a identificação de fraudes e a quantidade de alertas incorretos nesse conjunto de teste.

### Bônus — Nível 2: Comparação com outros algoritmos

Foram avaliados dois modelos adicionais para verificar se apresentariam desempenho superior ao modelo escolhido na etapa anterior:

- **Regressão Logística (*Logistic Regression*):** implementada com `StandardScaler()` e `LogisticRegression()`.
- **Random Forest com balanceamento:** utilizando `class_weight="balanced"` para atribuir maior peso à classe minoritária (fraudes).

Os modelos foram avaliados utilizando a mesma validação cruzada estratificada com 5 divisões (*StratifiedKFold*), considerando precisão (*Precision*) e revocação (*Recall*).

| Modelo | Precisão (Precision) | Revocação (Recall) |
|---|---:|---:|
| Random Forest original | **98,18%** | **88,55%** |
| Random Forest balanceada | 96,36% | 75,09% |
| Regressão Logística | 89,33% | 40,55% |

Os resultados demonstraram que nenhum dos modelos adicionais superou a Random Forest original nas duas métricas avaliadas.

Portanto, a **Random Forest original foi mantida como modelo oficial**, apresentando o melhor equilíbrio entre a identificação de fraudes e a confiabilidade dos alertas gerados.

## Tecnologias
Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · joblib
Google Colab · GitHub

## Equipe 7
| Integrante | Parte |
|---|---|
| Camila Morena | Parte 1 — Limpar a casa |
| Maria Eduarda Paulino | Parte 2 — Análise exploratória |
| Maria Douracy | Parte 2.2 — Hipóteses e coluna `valor_redondo` |
| Jamily | Parte 3 — Treinar e avaliar o primeiro modelo |
| Pâmela Raiane | Parte 4 — Comparar modelos e validar a escolha |
| Rafaela Freitas | Parte 5 — Salvar o modelo e função `prever` |
