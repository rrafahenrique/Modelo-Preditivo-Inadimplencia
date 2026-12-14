![Badge-Concluido](https://img.shields.io/badge/Status-Correção-orange) ![Bagde-Version](https://img.shields.io/badge/Version-5.0-blue)

# Modelo Preditivo para Inadimplência
# Introdução
Este projeto simula um cenário de inteligência de crédito, no qual uma empresa de consultoria especializada em soluções de dados auxilia instituições financeiras na identificação antecipada de clientes com maior risco de inadimplência.

O cenário envolve o acompanhamento mensal do comportamento financeiro dos clientes, considerando informações cadastrais, características econômicas e o histórico de pagamentos de suas cobranças.

A partir desses dados, busca-se desenvolver uma solução de Machine Learning capaz de estimar a probabilidade de uma cobrança não ser paga dentro do prazo esperado.

# Objetivo Principal
Desenvolver um **modelo preditivo** capaz de estimar a probabilidade de inadimplência de cobranças mensais feitas aos clientes. 

Neste projeto, um pagamento é considerado inadimplente se for realizado com **5 dias ou mais de atraso** em relação à data de vencimento. As previsões devem conter apenas a probabilidade de inadimplência (valores entre 0 e 1).

O resultado final será um arquivo `.csv` chamado `resultado_final.csv`, contendo exatamente as seguintes colunas:
- `ID_CLIENTE`
- `SAFRA_REF`
- `PROBABILIDADE_INADIMPLENCIA`

# Detalhes dos Dataset 📝
Existem *quatro bases de dados* na pasta `data-raw` com informações sobre os clientes, o comportamento mensal e os registros de pagamentos. Essas bases foram extraídas de um sistema de cobrança e representam um cenário realista de operação. As tabelas se relacionam principalmente por duas chaves:
- **ID_CLIENTE**: identifica cada cliente de forma única
- **SAFRA_REF**: representa o período de referência da cobrança 

![diagrama](img/esquema_bd_projeto.png)

A estrutura  de cada base é a seguinte:
- `base_cadastral.csv`: reúne informações cadastrais dos clientes, como data de cadastro, porte da empresa, CEP e domínio do e-mail. Cada linha representa um cliente único (ID_CLIENTE).
- `base_info.csv`: traz dados mensais relacionados ao cliente, como renda do mês anterior e número de funcionários. Cada linha representa um cliente em um determinado mês (ID_CLIENTE, SAFRA_REF).
- `base_pagamentos_desenvolvimento.csv`: cobranças e pagamentos já realizados. Cada linha representa uma cobrança mensal para um cliente (ID_CLIENTE, SAFRA_REF), com as datas de vencimento e pagamento disponíveis para construção da variável target.
- `base_pagamentos_teste.csv`: contém as cobranças mais recentes, para as quais o modelo deve prever a probabilidade de inadimplência. Cada linha representa uma cobrança mensal, sem a informação de pagamento.

# Estrutura do Projeto
Para organizar o desenvolvimento do projeto, a análise foi dividida em **dois notebooks (`.ipynb`)**, cada um responsável por uma etapa específica do processo.

## 📘 PARTE I — Análise e Preparação dos Dados
A primeira etapa teve como objetivo compreender a estrutura do dataset, identificar o significado de cada *feature* e realizar os tratamentos necessários para garantir a qualidade dos dados antes da modelagem. O trabalho foi dividido em três fases:

### 1. Análise e tratamento das variáveis de data
Inicialmente, foram analisadas as variáveis referentes às datas de emissão, vencimento e pagamento. Durante essa análise, foram identificadas inconsistências nos registros, como:
- **27 registros** com data de vencimento anterior à data de emissão;
- **27 registros** com prazo de vencimento superior a 365 dias;
- **26 registros** com data de pagamento anterior à data de emissão;
- **18 registros** com pagamentos realizados mais de 365 dias após a emissão.

As inconsistências foram investigadas e tratadas de acordo com suas respectivas características, visando eliminar registros inválidos e preservar a confiabilidade da base de dados.

### 2. Análise e tratamento dos dados ausentes
Na segunda fase, foi realizado um levantamento dos valores ausentes nas variáveis do dataset. Para definir as estratégias de tratamento, foram consideradas as características de cada variável e sua possível relação com a inadimplência.

Também foram realizadas análises estatísticas, incluindo testes de independência pelo **Qui-quadrado** e o cálculo do **V de Cramér**, com o objetivo de investigar possíveis associações entre a ausência de informações e a variável-alvo.

A partir dos resultados obtidos, foram definidas estratégias específicas para o tratamento dos valores ausentes, incluindo exclusão de registros e imputação de valores, conforme a necessidade de cada variável.

### 3. Análise Exploratória dos Dados (EDA)
Na terceira fase, foi realizada uma análise exploratória com o objetivo de identificar padrões, tendências e possíveis relações entre as variáveis do dataset e o comportamento de pagamento das empresas.

Essa etapa buscou extrair *insights* relevantes que pudessem contribuir para a compreensão dos fatores associados à inadimplência e auxiliar nas decisões das próximas etapas do projeto.

### 4. Análise da Variável Alvo
Nesta etapa, o objetivo foi compreender o comportamento da inadimplência, identificando sua distribuição, seus padrões e suas tendências ao longo do período analisado.

As principais descobertas foram:
- **75% dos pagamentos** foram realizados **até a data de vencimento**;
- A distribuição da variável **Inadimplente é desbalanceada**;
- Os **adimplentes** apresentam atraso máximo de **4 dias**, enquanto os **inadimplentes** possuem atraso mínimo de **5 dias**;
- O **dia 05 do mês** concentra a maior quantidade de vencimentos;
- A **segunda-feira** apresenta a maior concentração de vencimentos;
- O **setor de Serviços** apresenta a **maior taxa de inadimplência**, com **8,22%**;
- As **Pequenas Empresas** apresentam a **maior taxa de inadimplência** por porte, com **9,19%**;
- Na análise temporal da inadimplência entre **2018 e 2021**, foram identificados três períodos de pico: **janeiro e março de 2020**, além de **setembro de 2021**.

> O código-fonte está disponível em: [link](https://github.com/rrafahenrique/Modelo-Preditivo-Inadimplencia/blob/main/notebooks/01-data-analysis-preprocessing.ipynb)


## 📘 PARTE II — Treinamento e Avaliação do Modelo

2️⃣ **PARTE II**: Desenvolvimento e avaliação dos modelos de Machine Learning com foco na previsão da inadimplência. Nesta etapa foram realizadas: 
- Treinamento de modelos de classificação;
- Validação e comparação dos modelos:
    - Regressão Logística;
    - Random Forest;
    - Árvore de Decisão;
    - K-Nearest Neighbors (KNN);
    - LightGBM.
- Avaliação das métricas de desempenho;
- Geração de probabilidades de inadimplência para novas cobranças.

> O código-fonte está disponível em: [link]() 

# Resultados 📉

