> 🌐 **Language / Idioma:** [English Version (README.md)](README.md) | **Português (Brasil)**

<div align="center">
	<h1>Segmentação de Clientes Silenciosos na Olist
		<br/>
		<sub>K-Means Vetorizado do Zero &amp; Fatores de Satisfação no E-Commerce</sub>
	</h1>
	<h4>Uma implementação pura do K-Means do zero em NumPy/SciPy (com K-Means++, Método do Cotovelo, Silhueta Amostrada e PCA via SVD) revelando por que 54.907 clientes silenciosos da Olist ficam felizes ou bravos mesmo sem escrever avaliações.</h4>
</div>

---

* **Implementação Pura do Zero (`numpy`, `pandas`, `matplotlib`, `scipy`)**: Classe `KMeans` autoral (`fit` / `predict`), distância Euclidiana quadrática vetorizada via álgebra linear ($\|x\|^2 + \|c\|^2 - 2xc^T$), recuperação de cluster vazio, inicialização `K-Means++`, `silhouette_score_scratch` amostrado e PCA 2D com `np.linalg.svd` — zero uso de `scikit-learn`.
* **Integridade Relacional dos Dados (Sem Vazamento da Nota)**: Audita cardinalidades 1:1 vs. 1:N entre `orders`, `order_reviews`, `order_items` e `order_payments`, agrega na granularidade de pedido (`validate='1:1'`) e treina o modelo apenas com sinais operacionais e financeiros — mantendo o `review_score` isolado para auditoria pós-clusterização.
* **Pergunta de Negócio Respondida**: Analisa **95.358** pedidos entregues válidos (isolando **54.907** avaliações silenciosas sem título nem mensagem — **57,6%** da amostra limpa) para descobrir os arquétipos operacionais e financeiros por trás das notas 4–5★ e 1–2★.
* **Benchmarks de Inicialização e Escolha de $K$**: Compara `random` vs. `k-means++` em 10 seeds (`K=5`) e realiza varredura `K=2..10` com Inércia (WCSS) e Silhueta em amostra de 5.000 pedidos, convergindo para **$K = 4$** perfis acionáveis de clientes.
* **Metodologia e Transparência no Uso de IA**: Processo completo de *pair programming* socrático, diagnóstico de falhas e revisão técnica documentado em [Português (RELATORIO_IA.md)](RELATORIO_IA.md) e [English (AI_REPORT.md)](AI_REPORT.md).

---

### Uso e Execução

#### 1. Configuração do Ambiente e Dataset
Instale as bibliotecas científicas utilizadas no projeto:

```bash
pip install numpy pandas matplotlib scipy
```

Baixe o [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) no Kaggle e extraia os arquivos CSV na pasta `brazilian-ecommerce/` na raiz do repositório (ignorada pelo `.gitignore` devido ao tamanho dos dados).

#### 2. Executando o Notebook
Abra e execute [k-means.ipynb](k-means.ipynb) de cima para baixo:

1. **EDA e Modelagem Relacional**: Investiga datas de entrega ausentes por `order_status`, compara a distribuição de notas entre clientes com e sem comentário e resolve junções 1:N (`order_reviews`, `order_items`, `order_payments`) até consolidar `clean_dataset`.
2. **Engenharia de Atributos e Padronização**: Constrói 6 features contínuas sem redundância (`dispatch_time`, `delivery_time`, `delay_vs_promised_time`, `freight_ratio`, `total_price`, `payment_installments`), aplica `np.log1p` e *clipping* 1%–99% no atraso, fechando na matriz padronizada via Z-score `(95358, 6)`.
3. **K-Means do Zero e Validação**: Executa *sanity check* 2D em `X_toy` (Silhueta `0.8181`), realiza duelo `random` vs. `k-means++`, varre `K=2..10`, treina o modelo final `K=4` e gera gráficos de satisfação, heatmap Z-score e Biplot PCA via SVD.

#### 3. Usando a Classe `KMeans` Diretamente
A classe `KMeans` implementada em [k-means.ipynb](k-means.ipynb) segue uma interface limpa `fit` / `predict`:

```python
# Treina K-Means++ na matriz padronizada X de shape (N, D)
model = KMeans(n_clusters=4, max_iter=300, tol=1e-4, init='k-means++', random_state=42).fit(X)

print(model.inertia_)    # Inércia WCSS final (ex.: 329378.25 na Olist K=4)
print(model.n_iter_)     # Iterações até convergir (28)
labels = model.predict(X)
```

---

### Visão Geral do Pipeline e Metodologia

| Etapa | Escopo / Entrada | Decisões e Métodos Principais | Saída |
| :--- | :--- | :--- | :--- |
| **1. Escopo e Auditoria Relacional** | 99.441 pedidos; 99.224 reviews | Separa 2.965 pedidos não entregues/sem data; agrega reviews, itens e pagamentos (1:N) | `clean_dataset` (pedidos entregues válidos) |
| **2. Engenharia de Atributos** | Sinais operacionais e de pagamento | Remove colunas constantes/colineares (`order_status`, `total_payment_value`, `total_freight`, `approved_time`) | Matriz Z-score `(95358, 6)` `k_means_features` |
| **3. Algoritmo e Sanity Check** | `X_toy` (`450, 2`) e matriz Olist | Distância quadrática vetorizada, recuperação de cluster vazio, inércia monotônica | Classe `KMeans` validada (Silhueta `0.8181` no `X_toy`) |
| **4. Seleção de Modelo (`K=2..10`)** | Matriz completa + amostra 5k | Cotovelo (`453k → 329k` em `K=4`) + queda brusca da Silhueta após `K=5` (`0.1813 → 0.1680`) | Número ideal **$K = 4$** clusters |
| **5. Auditoria dos Silenciosos** | **54.907** pedidos sem texto (`57,6%`) | Perfilamento via `review_score` (`>=4` felizes, `<=2` bravos) + PCA 2D via SVD (`61,0%` variância) | 4 personas acionáveis de negócio |

---

### Benchmarks e Perfis Descobertos (`K = 4`)

#### Duelo de Inicialização (`K = 5`, 10 seeds em `95.358` pedidos)

| Estratégia | Inércia Média (WCSS) | Desvio Padrão | Média de Iterações | Máx. Iterações | Tempo Médio (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`random`** | 303.099,97 | 0,028 | 71,5 | 116 | 1,082 |
| **`k-means++`** | 303.099,98 | **0,024** | **63,2** | **89** | **0,977** |

#### Arquétipos de Clientes Silenciosos Descobertos (`n = 54.907` pedidos entregues sem texto)

| Cluster | Nome do Perfil | Fatia | Posição no PCA (`PC1, PC2`) | Felizes (≥4★) | Bravos (≤2★) | Nota Média | Principal Motor Operacional/Financeiro (Medianas) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Entrega Relâmpago Sem Atrito** | 36,80% | `+0,08, +0,83` | **91,36%** | **2,37%** | **4,57** | Despacho em 1,10d, entrega em 7,17d (`-13,09d` vs. prazo), R$ 86,60 |
| **1** | **Gargalo Logístico** | 18,82% | `-0,41, -1,71` | **74,27%** | **14,53%** | **3,99** | **Despacho em 4,74d**, **entrega em 19,24d** (`-5,11d` vs. prazo), 6× mais bravos que C0 |
| **2** | **Ticket Baixo c/ Frete Pesado** | 22,46% | `+1,86, -0,16` | **86,97%** | **4,23%** | **4,44** | Menor preço (**R$ 27,99**) com frete pesado (**37%** do valor do produto) |
| **3** | **Alto Ticket Parcelado** | 21,92% | `-1,51, +0,40` | **89,10%** | **3,54%** | **4,49** | Maior ticket (**R$ 169,90**), **6,0** parcelas, 0,33% boleto, 12% frete |

> **Conclusão Executiva:** Clientes silenciosos ficam **felizes (~89%–91%)** quando o despacho do vendedor é ágil (~1–2 dias) e a entrega chega ~13 dias antes do prometido — inclusive em compras parceladas de alto valor. Eles ficam **bravos (14,53% no Cluster 1)** principalmente quando o **vendedor demora quase 5 dias só para postar e o trânsito chega a ~19,24 dias**, com um segundo foco de atrito (**4,23% bravos no Cluster 2**) quando o **frete atinge 37% do preço de itens baratos** — apontando diretamente para SLA de despacho dos lojistas e otimização de frete em ticket baixo como alavancas prioritárias.

---

### Estrutura do Projeto

```text
.
├── k-means.ipynb               # Notebook final limpo: EDA, classe KMeans do zero, validação e análise PCA
├── DRAFT_k-means.ipynb         # Notebook exploratório original com rascunhos e anotações de estudo
├── README.md                   # Documentação do projeto (Inglês)
├── README_PT.md                # Documentação do projeto (Português)
├── AI_REPORT.md                # Relatório de Transparência e Metodologia de IA (Inglês)
├── RELATORIO_IA.md             # Relatório de Transparência e Metodologia de IA (Português)
├── LICENSE                     # Licença do repositório
├── .gitignore                  # Exclui os CSVs brutos do Kaggle (brazilian-ecommerce/, archive.zip)
└── brazilian-ecommerce/        # CSVs locais do Kaggle Olist (não versionados no Git)
```

---

### Metodologia e Transparência no Uso de IA

Este projeto inclui um relatório acadêmico detalhando como ferramentas de Inteligência Artificial Generativa foram utilizadas durante o desenvolvimento em modo *pair programming* socrático para orientação metodológica, diagnóstico de bugs e interpretação visual.

Leia o relatório completo em [Português (RELATORIO_IA.md)](RELATORIO_IA.md) ou em [English (AI_REPORT.md)](AI_REPORT.md).

---

## Autor ✨

<table>
	<tr>
		<td align="center">
			<a href="https://github.com/Gabriel-Ciriaco">
				<img src="https://avatars.githubusercontent.com/u/66225865" width="100px;" alt=""/>
				<br>
				<sub>
					<b>Gabriel C. de Carvalho</b>
				</sub>
		</td>
	</tr>
</table>
