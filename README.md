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

_(descrição da Parte 1)_

### Parte 2 — Análise exploratória
**Responsável:** Maria Eduarda Paulino

_(descrição da Parte 2)_

### Parte 2.2 — Hipóteses e criação da coluna `valor_redondo`
**Responsável:** Maria Douracy

_(descrição da Parte 2.2)_

### Parte 3 — Treinar e avaliar o primeiro modelo
**Responsável:** Jamily

_(descrição da Parte 3)_

### Parte 4 — Comparar modelos e validar a escolha
**Responsável:** Pâmela Raiane

_(descrição da Parte 4)_

### Parte 5 — Salvar o modelo e criar a função de previsão
**Responsável:** Rafaela Freitas

O modelo escolhido na Parte 4 (Random Forest) foi treinado com 100% dos dados limpos e salvo com `joblib` em dois arquivos: `modelo_fraude.joblib`, com o modelo treinado, e `colunas.joblib`, com a lista e a ordem das 27 colunas usadas no treino. Uma conferência recarrega os arquivos e confirma que as previsões são idênticas às do modelo original.

Foi criada a função `prever(transacao: dict) -> dict`, que recebe uma transação nova e repete as mesmas transformações do treino: padroniza o tipo da transação, preenche a categoria ausente, cria a coluna `valor_redondo`, preenche com −1 a idade da conta de destino quando não se aplica, aplica o `get_dummies` e alinha as colunas com as do treino. Ela devolve se a transação é suspeita e a probabilidade de fraude.

Nos testes, uma transação com cara de golpe (PIX de R$ 3.000 para um destinatário novo, com conta criada há 2 dias) foi marcada como **suspeita, com 88% de probabilidade**. Uma compra comum no mercado, para um destinatário conhecido, ficou com **0%**. Esses arquivos e a função são a base para integrar o modelo ao sistema do Projeto Final.

### Desafios bônus
_(descrição dos testes de limiar e dos modelos adicionais)_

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