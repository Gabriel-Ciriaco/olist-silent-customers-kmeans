> 🌐 **Language / Idioma:** **English** | [Versão em Português (README_PT.md)](README_PT.md)

<div align="center">
	<h1>Olist Silent Customers Segmentation
		<br/>
		<sub>Vectorized K-Means From Scratch &amp; E-Commerce Satisfaction Drivers</sub>
	</h1>
	<h4>A pure NumPy/SciPy from-scratch implementation of K-Means (with K-Means++, Elbow, Sampled Silhouette, and SVD-PCA) uncovering why 54,907 silent Olist customers are happy or mad without written reviews.</h4>
</div>

---

* **Pure From-Scratch Implementation (`numpy`, `pandas`, `matplotlib`, `scipy`)**: Custom `KMeans` class (`fit` / `predict`), vectorized squared Euclidean distance via linear-algebra trick ($\|x\|^2 + \|c\|^2 - 2xc^T$), empty-cluster recovery, `K-Means++` initialization, sampled `silhouette_score_scratch`, and 2D PCA via `np.linalg.svd` — zero `scikit-learn` dependencies.
* **Relational Data Integrity (No Score Leakage)**: Audits 1:1 vs. 1:N cardinalities across `orders`, `order_reviews`, `order_items`, and `order_payments`, aggregates safely to order granularity (`validate='1:1'`), and trains strictly on operational and financial signals — holding out `review_score` exclusively for post-clustering auditing.
* **Business Question Answered**: Investigates **95,358** valid delivered orders (isolating **54,907** silent reviews with null title and message — **57.6%** of the clean sample) to reveal the operational and pricing archetypes behind silent 4–5★ satisfaction and 1–2★ dissatisfaction.
* **Initialization & Model Selection Benchmarks**: Evaluates `random` vs. `k-means++` across 10 seeds (`K=5`) and sweeps `K=2..10` using WCSS inertia and 5,000-sample Silhouette Score, converging on **$K = 4$** actionable customer profiles.
* **AI Methodology & Transparency**: Fully documented Socratic pair-programming, diagnostics, and review process available in [English (AI_REPORT.md)](AI_REPORT.md) and [Português (RELATORIO_IA.md)](RELATORIO_IA.md).

---

### Usage

#### 1. Environment & Dataset Setup
Install the required scientific Python stack (matching the notebook dependencies):

```bash
pip install numpy pandas matplotlib scipy
```

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle and extract the CSV files into `brazilian-ecommerce/` at the repository root (ignored by `.gitignore` due to file size).

#### 2. Running the Analysis Notebook
Open and execute [k-means.ipynb](k-means.ipynb) top-to-bottom:

1. **EDA & Relational Modeling**: Inspects missing delivery timestamps by `order_status`, compares score distributions of silent vs. written reviews, and resolves 1:N joins (`order_reviews`, `order_items`, `order_payments`) into `clean_dataset`.
2. **Feature Engineering & Standardization**: Builds 6 non-redundant order features (`dispatch_time`, `delivery_time`, `delay_vs_promised_time`, `freight_ratio`, `total_price`, `payment_installments`), applies `np.log1p` and 1%–99% delay clipping, and applies Z-score standardization (`(95358, 6)` matrix).
3. **K-Means From Scratch & Validation**: Runs synthetic 2D sanity checks (`X_toy`, Silhouette `0.8181`), benchmarks `random` vs. `k-means++`, sweeps `K=2..10`, trains the final `K=4` model, and visualizes clusters via satisfaction bars, Z-score heatmap, and SVD-PCA Biplot.

#### 3. Using the `KMeans` Class Directly
The `KMeans` class defined in [k-means.ipynb](k-means.ipynb) follows a clean `fit` / `predict` interface:

```python
# Train K-Means++ on standardized features X of shape (N, D)
model = KMeans(n_clusters=4, max_iter=300, tol=1e-4, init='k-means++', random_state=42).fit(X)

print(model.inertia_)    # Final WCSS inertia (e.g., 329378.25 on Olist K=4)
print(model.n_iter_)     # Iterations to convergence (28)
labels = model.predict(X)
```

---

### Pipeline & Methodology Overview

| Stage | Scope / Input | Key Decisions & Methods | Output |
| :--- | :--- | :--- | :--- |
| **1. Scope & Relational Audit** | 99,441 orders; 99,224 reviews | Separated 2,965 non-delivered/null-date orders; aggregated 1:N reviews, items & payments | `clean_dataset` (valid delivered orders) |
| **2. Feature Engineering** | Operational & payment signals | Dropped zero-variance/collinear cols (`order_status`, `total_payment_value`, `total_freight`, `approved_time`) | `(95358, 6)` Z-score matrix `k_means_features` |
| **3. Algorithm & Sanity Check** | `X_toy` (`450, 2`) & Olist matrix | Vectorized squared distances, empty-cluster reassignment, monotonic inertia check | `KMeans` verified (`0.8181` toy silhouette) |
| **4. Model Selection (`K=2..10`)** | Full matrix + 5k sample | Elbow curve (`453k → 329k` at `K=4`) + Silhouette drop-off after `K=5` (`0.1813 → 0.1680`) | Optimal **$K = 4$** clusters |
| **5. Silent Customer Audit** | **54,907** silent orders (`57.6%`) | Held-out `review_score` profiling (`>=4` happy, `<=2` mad) + 2D SVD-PCA (`61.0%` variance) | 4 named actionable personas |

---

### Benchmarks & Silent Customer Cluster Profiles (`K = 4`)

#### Initialization Benchmark (`K = 5`, 10 seeds on `95,358` orders)

| Strategy | Mean Inertia (WCSS) | Std | Mean Iterations | Max Iterations | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`random`** | 303,099.97 | 0.028 | 71.5 | 116 | 1.082 |
| **`k-means++`** | 303,099.98 | **0.024** | **63.2** | **89** | **0.977** |

#### Discovered Silent Customer Archetypes (`n = 54,907` delivered orders without text)

| Cluster | Profile Name | Share | PCA Position (`PC1, PC2`) | Happy (≥4★) | Mad (≤2★) | Avg Score | Operational & Financial Driver (Medians) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Entrega Relâmpago Sem Atrito** | 36.80% | `+0.08, +0.83` | **91.36%** | **2.37%** | **4.57** | 1.10d dispatch, 7.17d delivery (`-13.09d` vs. ETA), R$ 86.60 |
| **1** | **Gargalo Logístico** | 18.82% | `-0.41, -1.71` | **74.27%** | **14.53%** | **3.99** | **4.74d dispatch**, **19.24d delivery** (`-5.11d` vs. ETA), 6× mad rate vs. C0 |
| **2** | **Ticket Baixo c/ Frete Pesado** | 22.46% | `+1.86, -0.16` | **86.97%** | **4.23%** | **4.44** | Low ticket (**R$ 27.99**) with heavy freight (**37%** of item price) |
| **3** | **Alto Ticket Parcelado** | 21.92% | `-1.51, +0.40` | **89.10%** | **3.54%** | **4.49** | High ticket (**R$ 169.90**), **6.0** installments, 0.33% boleto, 12% freight |

> **Key Takeaway:** Silent customers are **happy (~89%–91%)** when seller dispatch is fast (~1–2 days) and delivery beats the promised ETA by ~13 days — even on high-ticket installment orders. They turn **mad (14.53% in Cluster 1)** primarily when **seller dispatch stalls (~4.74 days) and total transit stretches to ~19.24 days**, with a secondary friction spike (**4.23% mad in Cluster 2**) when **shipping reaches 37% of a low-ticket product's price** — pointing directly to seller dispatch SLAs and low-ticket freight consolidation as top product levers.

---

### Project Structure

```text
.
├── k-means.ipynb               # Cleaned final notebook: EDA, KMeans from scratch, validation, and PCA analysis
├── DRAFT_k-means.ipynb         # Original exploratory workbook & study notes (preserved for transparency)
├── README.md                   # Project documentation (English)
├── README_PT.md                # Documentação do projeto (Português)
├── AI_REPORT.md                # AI Transparency & Methodology Report (English)
├── RELATORIO_IA.md             # Relatório de Transparência e Metodologia de IA (Português)
├── LICENSE                     # Repository license
├── .gitignore                  # Excludes raw Kaggle datasets (brazilian-ecommerce/, archive.zip)
└── brazilian-ecommerce/        # Local Kaggle Olist CSVs (not tracked in Git)
```

---

### AI Transparency & Methodology

This project includes a comprehensive academic report detailing how Generative AI tools were used during development in Socratic pair-programming mode for methodology guidance, bug diagnostics, and visual interpretation.

Read the full report in [English (AI_REPORT.md)](AI_REPORT.md) or in [Português (RELATORIO_IA.md)](RELATORIO_IA.md).

---

## Author ✨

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
