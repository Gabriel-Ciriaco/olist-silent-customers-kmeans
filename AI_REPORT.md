> 🌐 **Language / Idioma:** **English** | [Versão em Português (RELATORIO_IA.md)](RELATORIO_IA.md)

# Technical Report: Transparency and Use of Artificial Intelligence
**Course:** Artificial Intelligence  
**Institution:** São Paulo State University (UNESP)  
**Project:** Unsupervised Customer Segmentation with Vectorized K-Means from Scratch (Olist Brazilian E-Commerce)  
**Author:** Gabriel C. de Carvalho (`Gabriel-Ciriaco`)

---

## 1. Academic Integrity Declaration and Methodology

This document provides a transparent, detailed, and ethical account of how Generative Artificial Intelligence tools were utilized as a Socratic mentor and programming copilot in a **pair-programming** workflow during this practical assignment.

The objective was never to delegate the assignment to an unassisted, black-box generator. Instead, the project followed a **mentor-guided, iterative workflow**: at the student's explicit request (*"guide me like a professor without giving direct answers, only ideas and tips"*), the AI acted as an advisor during exploratory data analysis, relational modeling, feature engineering, and `KMeans` algorithm design, while the student implemented the core pipeline, ran all experiments, validated mathematical invariants, and drove all analytical and business decisions.

---

## 2. Original Work Developed by the Student

Throughout the exploratory workbook `DRAFT_k-means.ipynb` (later consolidated into `k-means.ipynb`), the student independently conceived, coded, and validated the core analytical and algorithmic pipeline:

1. **Dataset Selection, Scoping, and Business Framing:**
   * Selected the Kaggle **Brazilian E-Commerce Public Dataset by Olist** and framed the unsupervised learning investigation around the question: *"Some customers didn't write a review. But why are they happy or mad?"*
   * Audited missing delivery timestamps (`2,965` null values in `order_delivered_customer_date`) against `order_status`, isolating non-delivered/problematic orders separately and scoping the K-Means training set to valid `delivered` orders.
   * Compared the `review_score` distribution between silent reviews (null title and message: `56,518` raw reviews; mean `4.38`, median `5.0`) and written reviews via proportional bar charts.
2. **Relational Cardinality Auditing and Data Consolidation:**
   * Verified 1:1 vs. 1:N relationships across `olist_orders_dataset.csv`, `olist_order_reviews_dataset.csv`, `olist_order_items_dataset.csv` (up to 21 items per order), and `olist_order_payments_dataset.csv` (up to 29 payment rows per order).
   * Reconciled item sums (`price + freight_value`) against `payment_value`, aggregated each 1:N table to `order_id` granularity, and merged with `validate='1:1'` into `clean_dataset` without score leakage.
3. **Feature Engineering, Outlier Handling, and Standardization:**
   * Computed continuous order-stage durations (`approved_time`, `dispatch_time`, `delivery_time`, `delay_vs_promised_time`) and `freight_ratio` (`total_freight / total_payment_value`).
   * Audited negative dispatch anomalies (`dispatch_time < -1` day dropped; small sub-day clock offsets clipped to `0`), inspected skewness histograms, applied `np.log1p` and 1%–99% delay clipping, and used a Pearson correlation heatmap to drop redundant/confounding variables (`total_payment_value`, `total_freight`, `approved_time`), yielding the Z-score standardized `(95358, 6)` matrix `k_means_features`.
4. **From-Scratch `KMeans` and Validation Suite (`numpy`, `scipy`, `matplotlib`):**
   * Implemented the `KMeans` class (`__init__`, `_init_centroids` supporting `'random'` and `'k-means++'`, `_compute_sq_distances` via $\|x\|^2 + \|c\|^2 - 2xc^T$, `fit`, and `predict`) including empty-cluster recovery and `tol`-based convergence.
   * Designed and executed the synthetic 2D sanity check (`X_toy` with 450 points across 3 Gaussians), the 10-seed `random` vs. `k-means++` initialization benchmark (`K=5`), the sampled `silhouette_score_scratch` function, and the `K=2..10` sweep.

---

## 3. Technical Diagnostics and AI-Assisted Refinements

During development and review of `k-means.ipynb`, the AI assistant provided Socratic checkpoints, code review, and visualization assistance that caught subtle technical bugs and sharpened the analysis:

### 3.1. Relational Join Integrity & Data Leakage Prevention
* **Diagnostic:** Before merging CSV tables, the AI flagged the risk of silent row multiplication on 1:N relationships (`order_reviews`, `order_items`, `order_payments`) and the risk of including `review_score` or `order_status` directly in clustering features.
* **Outcome:** The student performed full cardinality audits, enforced `validate='1:1'` on merges, excluded constant `order_status` and collinear financial columns, and trained K-Means strictly on operational/financial experience features (`95,358` orders), holding out `review_score` for post-hoc cluster auditing (`54,907` silent reviews).

### 3.2. Sanity Check Validation Bug (`k-means.ipynb` Cells 96–97)
* **Identified Bug:** In the initial synthetic 2D validation (`X_toy`), `plt.scatter(X_toy[:, 0])` lacked the `y` coordinate argument, and the monotonicity assertion `np.all(np.diff(km.inertia_history_)) <= 1e-9` had misplaced parentheses—evaluating `np.all(...)` (a boolean) against `<= 1e-9` instead of checking each step difference.
* **Resolution:** Fixed the parenthesis placement to `np.all(np.diff(km.inertia_history_) <= 1e-9)`, fixed the scatter call (`X_toy[:, 0], X_toy[:, 1]`), and paired the 2D cluster scatter plot with the inertia convergence curve.

### 3.3. Model Selection & PCA Interpretation (`K=4` and SVD Biplot)
* **Guidance & Refinement:** Assisted in interpreting the dual Elbow (`453,153 → 329,378` at `K=4`) and 5,000-sample Silhouette curve (plateau around `0.181–0.193` up to `K=5`, followed by a sharp drop to `0.1680` at `K=6`), confirming `K=4` as the optimal trade-off.
* **Visual & Quantitative Verification:** Guided the construction and interpretation of the 2D SVD-PCA projection (`61.0%` variance explained: `PC1` `33.2%` financial axis, `PC2` `27.9%` logistics axis), verified axis semantics mathematically through `df_pca_loadings` (`Vt[:2]`) and the Biplot, and structured the final executive summary table linking each centroid to real median metrics in `cluster_profile`.

### 3.4. Repository Hygiene & Documentation
* **Git Hygiene Alert:** Warned that the `brazilian-ecommerce/` directory (>100 MB of raw Kaggle CSVs) was untracked and needed to be excluded via `.gitignore` prior to committing.
* **Bilingual Documentation:** Adapted `README.md`, `README_PT.md`, `AI_REPORT.md`, and `RELATORIO_IA.md` to match the student's academic portfolio template using verified metrics from the executed notebook.

### 3.5. Two-Notebook Workflow & Markdown Cleanup (`DRAFT_k-means.ipynb` → `k-means.ipynb`)
* **Preservation of Raw Exploration:** `DRAFT_k-means.ipynb` was kept intact in the repository as an auditable record of all intermediate hypotheses, study notes, and exploratory checks conducted by the student.
* **Clean Final Clone:** `k-means.ipynb` was generated by cloning every code cell and executed output verbatim from `DRAFT_k-means.ipynb` (clearing only the verbose `%pip install` log in cell 0), with AI assistance strictly limited to streamlining and standardizing the Markdown prose into the student's direct technical style without modifying any code or inline comments.

---

## 4. What Was NOT Done by AI

To preserve academic authorship integrity:

* **No Black-Box Library Shortcuts:** `scikit-learn` was not used anywhere; every clustering, initialization, distance, Silhouette, and SVD-PCA computation runs on pure `numpy`/`scipy`/`pandas`/`matplotlib` logic understood and verified by the student.
* **No Autonomous Pipeline Generation:** During EDA, relational modeling, feature selection, and `KMeans` construction, the AI explicitly withheld direct code solutions so the student could reason through and author the implementation step by step.
* **No Fabricated Numbers:** All metrics, cluster sizes, median operational values, and business conclusions in the documentation come strictly from executed notebook cell outputs.

---

## 5. Responsibility Matrix

| Component / Stage | Student Role | AI Assistant Role |
| :--- | :--- | :--- |
| **EDA & Scope Definition** | Null timestamp audit, silent vs. written review analysis, and scope filtering. | Socratic guiding questions on `order_status`, `NaN` handling, and leakage prevention. |
| **Relational Modeling** | Cardinality checks (`1:1` / `1:N`), aggregation rules, and `validate='1:1'` merges. | Pre-merge cardinality checklist and review of aggregation choices. |
| **Feature Engineering** | Duration/ratio creation, anomaly cleanup, `log1p`/clipping, and correlation pruning. | Statistical checklist (scale sensitivity, collinearity, binary-feature caveats). |
| **`KMeans` From Scratch** | Class design, `K-Means++`, vectorized distances, `X_toy`, duel, and Silhouette. | Architecture tips, linear-algebra distance trick hint, and sanity-check bug fix. |
| **PCA & Business Storytelling** | SVD-PCA execution, `df_pca_loadings`, Biplot, and `cluster_profile` calculation. | Guidance on reading `PC1`/`PC2` loadings and structuring the executive summary. |
| **Notebook Polish & Docs** | Kept `DRAFT_k-means.ipynb` as study log, defined tone via `/grill-me`, and managed Git. | Cloned code cells verbatim into `k-means.ipynb`, cleaned Markdown prose, and wrote bilingual docs. |

---

## 6. Critical Reflection and Key Learnings

Using AI in Socratic *pair-programming* mode delivered strong technical and product learnings:
1. **Relational rigor prevents silent ML failure:** Auditing 1:N cardinalities before joining e-commerce tables prevented duplicate order rows from distorting cluster centroids—a critical data-engineering habit for real-world AI systems.
2. **Implementing from scratch deepens algorithmic intuition:** Writing vectorized squared distances, empty-cluster recovery, `K-Means++`, and sampled Silhouette in pure `numpy` made the trade-offs between numerical stability, RAM usage ($O(N^2)$ vs. sampling), and convergence speed concrete.
3. **Unsupervised clusters uncover actionable business drivers:** Holding out `review_score` proved that silent customer dissatisfaction is not monolithic—separating seller dispatch bottlenecks (**Cluster 1**, `14.53%` mad) from low-ticket freight friction (**Cluster 2**, `37%` freight ratio) gives Logistics and Pricing teams distinct, actionable levers.
