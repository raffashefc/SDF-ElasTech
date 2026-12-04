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

Depois que a Camila concluiu a limpeza da base, usei Python e pandas no Google Colab para entender como as fraudes apareciam nas transações simuladas do Banco Elas. Antes de treinar qualquer modelo, eu queria responder duas perguntas: **quão frequentes eram as fraudes e o que diferenciava essas operações das transações legítimas?**

#### 1. Distribuição das transações

Comecei pela coluna `suspeita`, que indica se a transação foi classificada na base como legítima (`0`) ou fraudulenta (`1`). Das **1.281 transações** após a limpeza, **1.229 eram legítimas** e **52 eram fraudes**, o equivalente a **4,06% da base**.

Essa diferença mostrou que os dados estavam desbalanceados: havia muito mais transações legítimas do que fraudulentas. Se um modelo dissesse que todas as transações eram legítimas, acertaria **95,94% dos registros**, mas deixaria passar **todas as 52 fraudes**. Por isso, a acurácia sozinha não seria suficiente para avaliar se o modelo cumpria seu objetivo.

#### 2. Comparação por tipo, modalidade e valor

Organizei os resultados em tabelas e gráficos para comparar os grupos. Em vez de olhar só para o número de fraudes, calculei a **taxa de fraude dentro de cada grupo**: dividi o número de fraudes pelo total de transações daquele grupo. Isso evita concluir que uma modalidade tem mais risco só porque é mais usada.

- **Tipo de transação:** 6,27% das transferências eram fraudulentas.
- **Modalidade:** entre as operações via Pix, 6,98% eram fraudulentas. Esse percentual usa como base apenas as operações via Pix, não o total de transações.
- **Valor:** a mediana das transações fraudulentas foi de **R$ 1.000,00**, contra **R$ 225,86** nas legítimas. Usei a mediana para comparar valores típicos sem deixar que poucas transações muito altas distorcessem a leitura.

#### 3. Destinatários novos e conhecidos

Nas transferências, comparei as operações usando a coluna `destino_novo`, que indica se a cliente já tinha enviado dinheiro para aquele destinatário. A taxa de fraude foi de **23,90% para destinatários novos** e de **0,33% para destinatários conhecidos**. Das **51 fraudes em transferências**, **49** tiveram como destino um destinatário novo.

Esse foi um dos sinais que mais se destacaram na análise. Isso não significa que toda transferência para um destinatário novo seja fraude: mesmo nesse grupo, a maioria das operações era legítima. O que os dados mostram é que, **nessa base simulada**, a fraude foi mais frequente quando o destinatário era novo.

#### Como essa análise ajudou o projeto

Minha etapa ajudou a equipe a entender por que o modelo precisava ser avaliado pela capacidade de detectar fraudes, e não apenas pelo percentual geral de acertos. Também levantou uma pergunta para a próxima etapa: **o risco observado aumentava quando o destinatário era novo e a conta era recente ou o valor era múltiplo de R$ 500?** A Maria Douracy investigou essas combinações na Parte 2.2.

### Parte 2.2 — Hipóteses e criação da coluna `valor_redondo`
**Responsável:** Maria Douracy

_(descrição da Parte 2.2)_

### Parte 3 — Treinar e avaliar o primeiro modelo
**Responsável:** Jamily

_(descrição da Parte 3)_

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
