> 🌐 **Language / Idioma:** [English Version (AI_REPORT.md)](AI_REPORT.md) | **Português (Brasil)**

# Relatório Técnico de Transparência e Uso de Inteligência Artificial
**Disciplina:** Inteligência Artificial  
**Instituição:** Universidade Estadual Paulista (UNESP)  
**Projeto:** Segmentação Não Supervisionada de Clientes com K-Means Vetorizado do Zero (Olist Brazilian E-Commerce)  
**Autor:** Gabriel C. de Carvalho (`Gabriel-Ciriaco`)

---

## 1. Declaração de Integridade Acadêmica e Metodologia

Este documento relata de forma transparente, detalhada e ética como ferramentas de Inteligência Artificial Generativa (atuando como mentor socrático e copiloto técnico em modo *pair programming*) foram utilizadas no desenvolvimento deste trabalho prático.

A utilização da IA não teve como objetivo gerar uma solução pronta sem intervenção humana. Pelo contrário, o processo seguiu uma **metodologia guiada por diálogo e orientação ("modo professor")**: a pedido explícito do aluno (*"me ajude a saber por onde começar igual um professor, sem me dar a resposta direta, só de ideias e dicas"*), a IA atuou como orientadora durante a análise exploratória, modelagem relacional, engenharia de atributos e arquitetura do `KMeans`, enquanto o aluno implementou o pipeline principal, executou os experimentos, validou invariantes matemáticos e tomou todas as decisões analíticas e de negócio.

---

## 2. O que foi Desenvolvido Originalmente pelo Aluno

Ao longo do notebook exploratório `DRAFT_k-means.ipynb` (posteriormente consolidado em `k-means.ipynb`), o aluno concebeu, codificou e validou de forma autoral a base estrutural do projeto:

1. **Definição do Problema, Escopo e EDA:**
   * Escolha do dataset público **Brazilian E-Commerce by Olist** (Kaggle) e formulação da investigação não supervisionada para responder à pergunta: *"Some customers didn't write a review. But why are they happy or mad?"*
   * Auditoria das datas de entrega ausentes (`2.965` nulos em `order_delivered_customer_date`) por `order_status`, separando pedidos não entregues para análise à parte e delimitando o treinamento do K-Means a pedidos `delivered` com data válida.
   * Comparação proporcional entre avaliações silenciosas (sem título nem mensagem: `56.518` registros brutos; média `4,38`, mediana `5,0`) e avaliações com texto escrito.
2. **Auditoria Relacional e Consolidação da Base:**
   * Verificação de cardinalidades 1:1 vs. 1:N entre `olist_orders_dataset.csv`, `olist_order_reviews_dataset.csv`, `olist_order_items_dataset.csv` (pedidos com até 21 itens) e `olist_order_payments_dataset.csv` (pedidos com até 29 frações de pagamento).
   * Reconciliação contábil (`price + freight_value` vs. `payment_value`), agregação prévia por `order_id` e junção validada (`validate='1:1'`) gerando `clean_dataset` sem vazamento da nota.
3. **Engenharia de Atributos, Limpeza e Padronização:**
   * Criação das durações logísticas contínuas (`approved_time`, `dispatch_time`, `delivery_time`, `delay_vs_promised_time`) e da razão financeira `freight_ratio` (`total_freight / total_payment_value`).
   * Limpeza de anomalias de despacho (`dispatch_time < -1` dia descartados; pequenos desvios negativos de horas zerados), análise de assimetria com histogramas, aplicação de `np.log1p` e *clipping* 1%–99% no atraso, além de remoção de colunas redundantes/viesadas (`total_payment_value`, `total_freight`, `approved_time`) via mapa de correlação de Pearson, fechando a matriz Z-score `k_means_features` de shape `(95358, 6)`.
4. **Implementação do `KMeans` do Zero e Suíte de Validação (`numpy`, `scipy`, `matplotlib`):**
   * Codificação da classe `KMeans` (`__init__`, `_init_centroids` com `'random'` e `'k-means++'`, `_compute_sq_distances` via $\|x\|^2 + \|c\|^2 - 2xc^T$, `fit` e `predict`), contemplando tratamento de cluster vazio e parada por tolerância `tol`.
   * Construção e execução do teste de sanidade 2D (`X_toy` com 450 pontos em 3 gaussianas), duelo de 10 seeds entre `random` e `k-means++` (`K=5`), função `silhouette_score_scratch` amostrada e varredura `K=2..10`.

---

## 3. Diagnóstico Técnico de Falhas e Refinamentos Apoiados por IA

Durante o desenvolvimento e revisão do `k-means.ipynb`, o assistente de IA atuou em pontos de controle socráticos, revisão de código e apoio visual:

### 3.1. Integridade de Joins e Prevenção de *Data Leakage*
* **Diagnóstico:** Antes das junções entre CSVs, a IA alertou para o risco de duplicação silenciosa de linhas em tabelas 1:N (`order_reviews`, `order_items`, `order_payments`) e para o vazamento conceitual caso `review_score` ou a constante `order_status` entrassem na matriz do K-Means.
* **Resultado:** O aluno auditou as chaves, aplicou `validate='1:1'` nos merges, removeu colunas constantes/colineares e treinou o modelo estritamente com variáveis operacionais e financeiras (`95.358` pedidos), reservando `review_score` apenas para auditar os `54.907` clientes silenciosos após o treinamento.

### 3.2. Correção de Bug no Sanity Check (`k-means.ipynb`, Células 96–97)
* **Problema Identificado pelo Review:** Na validação inicial em `X_toy`, faltava passar o eixo `y` (`X_toy[:, 1]`) em `plt.scatter`, e a checagem de monotonicidade `np.all(np.diff(km.inertia_history_)) <= 1e-9` estava com os parênteses deslocados — comparando um booleano com `1e-9` em vez de validar cada diferença consecutiva da inércia.
* **Correção Realizada:** Ajuste da expressão para `np.all(np.diff(km.inertia_history_) <= 1e-9)`, correção do gráfico de dispersão e inclusão da curva de convergência da inércia lado a lado.

### 3.3. Seleção de $K$ e Interpretação Matemática via PCA/SVD
* **Orientação e Refinamento:** Apoio na leitura conjunta do Método do Cotovelo (`453.153 → 329.378` em `K=4`) e da Silhueta amostrada (patamar superior de `0,181–0,193` até `K=5`, seguido de queda brusca para `0,1680` em `K=6`), fundamentando a escolha de `K=4`.
* **Verificação Quantitativa:** Orientação na leitura matemática dos eixos do PCA 2D via SVD (`61,0%` da variância explicada: `PC1` `33,2%` eixo financeiro e `PC2` `27,9%` eixo logístico), validação pelos pesos exatos (`df_pca_loadings` / `Vt[:2]`) e Biplot, e estruturação da legenda executiva cruzando os centróides com as medianas reais de `cluster_profile`.

### 3.4. Higiene de Repositório e Documentação Bilíngue
* **Alerta de Git:** Indicação para adicionar `brazilian-ecommerce/` (>100 MB de CSVs brutos do Kaggle) ao `.gitignore` antes dos commits.
* **Documentação:** Elaboração e alinhamento de `README.md`, `README_PT.md`, `AI_REPORT.md` e `RELATORIO_IA.md` no padrão visual do portfólio acadêmico do aluno, usando apenas números verificados nas saídas executadas do notebook.

### 3.5. Fluxo em Dois Notebooks e Limpeza dos Markdowns (`DRAFT_k-means.ipynb` → `k-means.ipynb`)
* **Preservação do Rascunho Autoral:** `DRAFT_k-means.ipynb` foi mantido intacto no repositório como registro transparente de todas as hipóteses intermediárias, anotações de estudo e checagens exploratórias feitas pelo aluno.
* **Versão Final Limpa:** `k-means.ipynb` foi clonado preservando literalmente todas as células de código e saídas executadas de `DRAFT_k-means.ipynb` (limpando apenas o log extenso do `%pip install` na célula 0), com atuação da IA restrita a enxugar e padronizar os textos em Markdown no estilo técnico direto do aluno, sem alterar código nem comentários.

---

## 4. O que NÃO foi Feito pela IA

Para garantir a transparência da autoria acadêmica:

* **Zero atalhos com bibliotecas prontas de ML:** Não foi utilizado `scikit-learn`; toda a lógica de clusterização, inicialização, cálculo de distâncias, Silhueta e PCA via SVD opera em `numpy`/`scipy`/`pandas`/`matplotlib` sob domínio do aluno.
* **A IA não gerou o projeto de forma autônoma:** Durante o EDA, modelagem relacional, escolha de features e criação da classe `KMeans`, a IA restringiu-se a dicas, perguntas-guia e revisão crítica, sem entregar soluções prontas.
* **Nenhuma métrica foi inventada:** Todos os resultados, tamanhos de clusters, medianas e conclusões de negócio documentados vêm exclusivamente das células executadas no notebook.

---

## 5. Quadro Resumo de Atribuições

| Componente / Etapa | Papel do Aluno | Papel do Assistente de IA |
| :--- | :--- | :--- |
| **EDA e Escopo** | Auditoria de nulos, análise silenciosos vs. com texto e definição de escopo. | Perguntas-guia sobre `order_status`, nulos e prevenção de *leakage*. |
| **Modelagem Relacional** | Checagem de cardinalidades (`1:1` / `1:N`), agregações e merges `validate='1:1'`. | Checklist pré-merge e revisão das regras de agregação por pedido. |
| **Engenharia de Atributos** | Cálculo de durações e `freight_ratio`, limpeza de anomalias, `log1p`, *clipping* e correlação. | Alertas estatísticos (escala, colinearidade, impacto de binárias no K-Means). |
| **`KMeans` do Zero** | Implementação da classe, `K-Means++`, vetorização, `X_toy`, duelo e Silhueta. | Dicas de arquitetura, truque matricial de distância e fix de bug no *sanity check*. |
| **PCA e Storytelling** | Execução da SVD-PCA, `df_pca_loadings`, Biplot e tabela `cluster_profile`. | Apoio na interpretação dos *loadings* (`PC1`/`PC2`) e síntese executiva. |
| **Limpeza e Docs** | Preservação de `DRAFT_k-means.ipynb`, definição de estilo via `/grill-me` e fluxo Git. | Clonagem literal das células de código em `k-means.ipynb`, revisão dos Markdowns e docs bilíngues. |

---

## 6. Reflexão Crítica e Aprendizados

O uso da Inteligência Artificial em modo *pair programming* socrático trouxe ganhos técnicos e analíticos concretos:
1. **Rigor relacional evita erros silenciosos em ML:** Auditar cardinalidades 1:N antes de unir tabelas de e-commerce impediu que pedidos com múltiplos itens ou pagamentos distorcessem os centróides — um hábito essencial para sistemas de IA em produção.
2. **Implementar do zero consolida a intuição matemática:** Escrever distâncias quadráticas vetorizadas, recuperação de cluster vazio, `K-Means++` e Silhueta amostrada em `numpy` puro tornou tangíveis os trade-offs entre estabilidade numérica, uso de memória ($O(N^2)$ vs. amostragem) e velocidade de convergência.
3. **Clusterização revela causas acionáveis distintas:** Isolar o `review_score` do treino provou que a insatisfação dos clientes silenciosos não tem uma causa única — separar gargalo de despacho do vendedor (**Cluster 1**, `14,53%` bravos) de atrito de frete em ticket baixo (**Cluster 2**, `37%` de frete) entrega alavancas claras para times de Logística e Pricing.
