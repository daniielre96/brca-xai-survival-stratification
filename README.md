# Prognostic Overall Survival Stratification in Breast Cancer Using Explainable AI (XAI) and External Multi-Cohort Validation

Official repository for the **Master's Thesis (TFM)** of the *MSc in Data Science* at the **Universitat Oberta de Catalunya (UOC)**.

* **Author:** Daniel Re Lartigue
* **Supervisor (PDC):** Laura Jiménez Gracia
* **Lead Faculty (PRA):** Laia Subirats Maté

## Overview

This project implements a modular, reproducible, and leakage-free Machine Learning pipeline to predict and stratify overall survival risk in breast cancer patients by integrating high-dimensional transcriptomic profiles with clinical age at diagnosis.

The winning model (**XGBoost**) is trained and internally validated on the **METABRIC** cohort (*Illumina microarray*, $n = 1,980$) and blindly evaluated externally on the independent **TCGA-BRCA** cohort (*bulk RNA-seq*, $n = 1,082$). The framework incorporates:

1. **Post-hoc Explainability (XAI) & Functional Enrichment:** Exact SHAP values (`TreeExplainer`) at the global, transcriptomic, and local patient levels, followed by signed GSEA *preranked* and background-controlled ORA (`gseapy==1.3.2`) against *MSigDB Hallmarks* and *Gene Ontology — Biological Process*.
2. **Clinical Validation:** Kaplan-Meier survival curves and Log-Rank tests both globally and across treatment subgroups (hormone therapy, chemotherapy, and radiotherapy).
3. **Ablation Study:** Rigorous quantification of the predictive gain provided by the $2,075$-gene signature compared to clinical age alone.

## Key Results

| Evaluation / Metric | METABRIC Test ($n = 396$) | TCGA-BRCA External ($n = 1,082$) |
| :--- | :--- | :--- |
| **ROC-AUC (XGBoost — Full Model)** | **0.7407** (95% CI: [0.6947, 0.7891]) | **0.6199** (95% CI: [0.5693, 0.6716]) |
| **PR-AUC (XGBoost)** | **0.7794** (baseline: 0.5783) | **0.2014** (baseline: 0.1396) |
| **Multimodal Gain vs. Age Only (Ablation)** | **+0.0506** ROC-AUC | **+0.0506** ROC-AUC |
| **Unimodal External Check (Genes Only vs. Age Only)** | 0.6808 vs. 0.6901 ROC-AUC | **0.5863 vs. 0.5693** ROC-AUC |
| **Kaplan-Meier Stratification (Global Log-Rank)** | $p = 1.702 \times 10^{-7}$ | $p = 1.053 \times 10^{-8}$ |
| **Treatment Subgroup Stratification (Log-Rank)** | $p < 0.001$ (Hormone, Chemo, Radio) | $p = 9.290 \times 10^{-4}$ (Radiotherapy) |
| **Cross-Platform SHAP Stability (Spearman)** | $\rho = 0.9775$ ($p < 0.0001$) | *(METABRIC Test vs. TCGA-BRCA, 2,076 features)* |
| **Functional Enrichment (GSEA *preranked*, FDR < 0.25)** | **High risk:** *G2-M Checkpoint* ($\text{NES} = +1.77$, FDR $= 0.226$) <br> **Protective:** *UV Response Up* (FDR $= 0.039$; ORA FDR $= 0.100$), *TNF-alpha/NF-kB* (FDR $= 0.073$), *Cellular Response to ROS* (FDR $= 0.128$) | *(Evaluated on METABRIC Test; 2,061 active genes)* |

> **Critical interpretability note:** Although clinical age (`AGE`) is the top individual predictor ($\approx 9.70\%$ of total mean $\vert{}\text{SHAP}\vert{}$), the remaining $\approx 90.30\%$ is distributed across $2,061$ active genes. Because the model is trained on overall survival without distinguishing cause of death, younger patients with aggressive tumor biology can be shifted toward lower predicted risk by age alone—motivating a two-stage decoupled architecture as future work.

## Repository Structure

```text
.
├── notebooks/
│   ├── 01-data-prep.ipynb                # Harmonization, 80/20 split, imputation, variance filter & Z-score
│   ├── 02-modeling-cv.ipynb              # Stratified 5-fold CV & RandomizedSearchCV (Elastic Net, RF, XGBoost)
│   ├── 03-evaluation.ipynb               # Blind internal/external evaluation, bootstrap (1,000x) & ROC/PR
│   ├── 04-xai-shap.ipynb                 # Exact SHAP values, cross-platform stability, waterfall plots & GSEA/ORA
│   └── 05-clinical-stratification.ipynb  # Kaplan-Meier curves, Log-Rank, treatment AUC & ablation study
├── models/
│   ├── best_elasticnet.joblib            # Frozen Elastic Net model
│   ├── best_randomforest.joblib          # Frozen Random Forest model
│   └── best_xgboost.joblib               # Frozen winning XGBoost model
├── results/
│   ├── eda_summary.csv
│   ├── cv_results_summary.csv
│   ├── best_params.json
│   ├── evaluation_summary.csv
│   ├── shap_feature_importance.csv
│   ├── shap_signed_gene_ranking.csv      # Signed mean |SHAP| ranking (2,075 genes)
│   ├── gsea_msigdb_hallmarks.csv         # GSEA preranked output (MSigDB_Hallmark_2020)
│   ├── gsea_go_bp.csv                    # GSEA preranked output (GO_Biological_Process_2023)
│   ├── ora_top150_msigdb_hallmarks.csv   # Background-controlled ORA output (MSigDB Hallmarks)
│   ├── ora_top150_go_bp.csv              # Background-controlled ORA output (GO Biological Process)
│   ├── treatment_subgroup_auc.csv
│   └── ablation_study_summary.csv
├── figures/
│   └── shap_pathway_enrichment.png       # High-resolution (300 DPI) GSEA enrichment lollipop plot
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## Data Acquisition

The clinical and transcriptomic datasets used in this study are publicly available and anonymized; therefore, **raw data are not redistributed** in this repository. To reproduce the pipeline from scratch, download the following cohorts from [cBioPortal](https://www.cbioportal.org/):

1. **METABRIC** (*Breast Cancer, METABRIC, Nature 2012 & Nat Commun 2016*):
   * `data_clinical_patient.txt`
   * `data_mrna_illumina_microarray.txt`
2. **TCGA-BRCA** (*Breast Invasive Carcinoma, TCGA, PanCancer Atlas*):
   * `data_clinical_patient.txt`
   * `data_clinical_sample.txt`
   * `data_mrna_seq_v2_rsem.txt`

## Requirements & Installation

This project was developed in **Python 3.13**. To replicate the exact environment locally (including `gseapy==1.3.2` for functional enrichment):

```bash
git clone [https://github.com/daniielre96/brca-xai-survival-stratification.git](https://github.com/daniielre96/brca-xai-survival-stratification.git)
cd brca-xai-survival-stratification
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Execution Workflow & Reproducibility

The five notebooks are designed to run strictly sequentially (`01` $\rightarrow$ `05`), with each stage consuming the frozen artifacts (`.parquet` and `.joblib`) generated by the previous step:

1. `01-data-prep.ipynb` (CPU): Harmonization of $17,145$ common genes, stratified 80/20 split in METABRIC, median imputation (using training medians for METABRIC and cohort-specific medians for TCGA-BRCA), variance filtering ($> 0.50 \rightarrow 2,075$ genes + `AGE`), cohort-independent Z-score standardization for genes (to mitigate cross-platform domain shift), and METABRIC-fitted Z-score scaling for `AGE`.
2. `02-modeling-cv.ipynb` (CPU / NVIDIA Tesla T4 GPU): Randomized hyperparameter search (`RandomizedSearchCV`, 20 iterations $\times$ 5 folds) for Elastic Net, Random Forest, and XGBoost (`tree_method='hist'`).
3. `03-evaluation.ipynb` (CPU): Blind inference on METABRIC Test and TCGA-BRCA, evaluation metrics with 95% confidence intervals ($1,000$-replicate bootstrap), ROC/PR curves, and confusion matrices.
4. `04-xai-shap.ipynb` (CPU): Exact SHAP value computation (`TreeExplainer`), cross-platform Spearman rank correlation, global/local explainability visualizations, and functional enrichment via `gseapy==1.3.2` — signed GSEA *preranked* ($2,000$ permutations, seed `42`, gene set size `5–500`, FDR $< 0.05$ strict / $< 0.25$ exploratory) and background-controlled ORA (Top 150 SHAP genes vs. the $2,075$ variance-filtered genes, Benjamini-Hochberg adjusted) against `MSigDB_Hallmark_2020` and `GO_Biological_Process_2023`.
5. `05-clinical-stratification.ipynb` (CPU): Kaplan-Meier survival analysis (median-split risk stratification), Log-Rank tests, treatment-stratified discrimination, and ablation study.

> **Notes on the original environment & external libraries:**
> * All notebooks were originally executed on **Kaggle Notebooks** (using `/kaggle/input/...` and `/kaggle/working/...` paths) with a fixed global seed `RANDOM_STATE = 42`. To run them locally, update the input/output path variables at the top of each notebook.
> * The SHAP cells of `04-xai-shap.ipynb` run fully offline, whereas the functional enrichment cells (**GSEA/ORA**) require **Internet access enabled** (`Internet: On` in Kaggle) to query the `MSigDB_Hallmark_2020` and `GO_Biological_Process_2023` libraries via Enrichr (originally retrieved in **December 2026**). Pin `gseapy==1.3.2` in your environment to avoid upgrading `numpy`, `pandas`, or `scipy`.

## FAIR Principles Compliance

* **Findable:** Publicly indexed repository with a clear modular structure, versioned release (`v1.1.0`), and explicit references to the original METABRIC and TCGA-BRCA studies on cBioPortal.
* **Accessible:** Source code, hyperparameters, result tables, enrichment outputs, and trained model weights are openly accessible via standard HTTPS/Git protocols with no registration barriers.
* **Interoperable:** Exclusive use of open standard formats (`.ipynb`, `.csv`, `.json`, Apache Parquet, PNG) and pinned dependencies in `requirements.txt`, ensuring portable CPU inference.
* **Reusable:** Deterministic execution (`RANDOM_STATE = 42`), decoupled modular phases, explicit documentation of the Enrichr query date, and an open **MIT** license.

## License

The source code in this repository is distributed under the **MIT License** (see the `LICENSE` file for details). The accompanying Master's Thesis manuscript is licensed under **Creative Commons Attribution (CC BY)**.