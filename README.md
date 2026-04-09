# Advanced Dimensionality Reduction: PCA vs t-SNE vs UMAP

A comparative study of three dimensionality reduction techniques applied to the **Breast Cancer Wisconsin dataset**, implemented in a Jupyter Notebook on Google Colab.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Methods](#methods)
4. [Notebook Sections](#notebook-sections)
5. [Results](#results)
6. [Key Insights](#key-insights)
7. [Dependencies](#dependencies)

---

## Project Overview

This project explores and compares three dimensionality reduction techniques:

| Method | Type | Speed | Structure Preserved | Deterministic | New Data Support |
|--------|------|-------|---------------------|---------------|-----------------|
| **PCA** | Linear | Very Fast | Global (linear) | Yes | Yes |
| **t-SNE** | Non-linear | Slow | Local | No | No |
| **UMAP** | Non-linear | Moderate | Local + Global | Mostly | Yes |

---

## Dataset

**Breast Cancer Wisconsin Dataset** (from `sklearn.datasets`)

- **569 samples**, **30 features**
- **Binary classification**: Malignant (0) vs Benign (1)
- Features are standardized using `StandardScaler` before applying any method

---

## Methods

### PCA (Principal Component Analysis)
A linear technique that projects data onto the directions of maximum variance. Used here as a **baseline** for comparison.

### t-SNE (t-Distributed Stochastic Neighbor Embedding)
A non-linear technique optimized for visualization. Minimizes the difference between pairwise similarity distributions in high and low dimensions. Key parameter: **perplexity** (controls local vs global balance).

### UMAP (Uniform Manifold Approximation and Projection)
A newer non-linear technique grounded in topological data analysis. Preserves both local and global structure better than t-SNE. Key parameters: **n_neighbors** (neighborhood size) and **min_dist** (cluster tightness).

---

## Notebook Sections

### Section 1 — Setup and Data Preparation
- Mounts Google Drive and sets the working directory
- Imports all required libraries (`sklearn`, `umap-learn`, `matplotlib`, `seaborn`, etc.)
- Loads the Breast Cancer dataset and standardizes all features

**Result:** Dataset loaded with 569 samples and 30 features; features successfully standardized.

---

### PCA Baseline
- Applies PCA reducing 30 features to 2 components
- Evaluates cluster quality via K-Means (k=2), silhouette score, and clustering accuracy

**Result:** PCA captures **63.2% of variance** in 2D, achieving a **silhouette score of 0.508** and **clustering accuracy of 90.7%** in under 0.02 seconds.

---

### Section 2 — t-SNE Implementation

#### 2a. Basic t-SNE
- Applies t-SNE with default parameters: `perplexity=30`, `learning_rate=200`, `n_iter=1000`

**Result:** t-SNE completes in ~6 seconds, achieving a **silhouette score of 0.500** and **clustering accuracy of 96.0%**.

#### 2b. Perplexity Parameter Exploration
- Tests perplexity values: **5, 15, 30, 50**
- Evaluates silhouette score and clustering accuracy for each

**Result:**
| Perplexity | Silhouette | Accuracy |
|-----------|-----------|---------|
| 5 | lower | lower |
| 15 | moderate | **96.1%** (best) |
| 30 | moderate | ~96.0% |
| 50 | **0.554** (best) | moderate |

Low perplexity (5) fragments clusters; high perplexity (50) creates tighter, more compact clusters.

#### 2c. Visualizations
- 2×2 grid comparing PCA vs t-SNE by true labels and K-Means clusters
- 2×4 grid showing visual effect of each perplexity value

**Result:** t-SNE creates much tighter and more visually separated clusters than PCA's linear projection, with clearer boundaries between malignant/benign cases.

---

### Section 3 — UMAP Implementation

#### 3a. Basic UMAP
- Applies UMAP with default parameters: `n_neighbors=15`, `min_dist=0.1`

**Result:** UMAP completes in ~15 seconds, achieving the **highest silhouette score of 0.584** and **clustering accuracy of 94.6%**.

#### 3b. n_neighbors Parameter Exploration
- Tests n_neighbors values: **5, 15, 30, 50**

**Result:**
| n_neighbors | Silhouette | Accuracy |
|------------|-----------|---------|
| 5 | **0.599** (best) | lower |
| 15 | ~0.584 | ~94.6% |
| 30 | moderate | moderate |
| 50 | lower | **95.3%** (best) |

Lower n_neighbors = more local detail; higher n_neighbors = smoother global structure.

#### 3c. min_dist Parameter Exploration
- Tests min_dist values: **0.0, 0.1, 0.3, 0.5**

**Result:**
| min_dist | Silhouette | Accuracy |
|---------|-----------|---------|
| 0.0 | **0.621** (best) | moderate |
| 0.1 | ~0.584 | ~94.6% |
| 0.3 | lower | higher |
| 0.5 | lower | higher |

Lower min_dist packs points tighter and increases silhouette; higher values spread clusters and improve accuracy.

#### 3d. Visualizations
- 2×4 grid for n_neighbors effects
- 2×4 grid for min_dist effects

**Result:** Clear visual differences — n_neighbors controls cluster granularity; min_dist controls how tightly points are packed within clusters.

---

### Section 4 — Three-Way Comparison

#### 4a. Side-by-Side Visualization
- 2×3 grid comparing PCA, t-SNE, and UMAP by true labels and K-Means clusters

**Result:** PCA shows linear separation; t-SNE creates the most visually distinct tight clusters; UMAP balances both with good separation and preserved global structure.

#### 4b. Final Metrics Summary and Bar Charts
- Comparison table and bar charts for silhouette score, clustering accuracy, and computation time

**Result:**

| Method | Silhouette Score | Clustering Accuracy | Computation Time |
|--------|-----------------|---------------------|-----------------|
| PCA | 0.508 | 90.7% | ~0.014s |
| t-SNE | 0.500 | **96.0%** | ~6s |
| UMAP | **0.584** | 94.6% | ~15s |

---

## Key Insights

- **Best cluster separation quality:** UMAP (silhouette = 0.584)
- **Best classification accuracy:** t-SNE (96.0%)
- **Fastest method:** PCA (~0.014s)
- All three methods produce meaningful separation for the Breast Cancer dataset
- t-SNE is best when publication-quality cluster visualization is the goal
- UMAP is best when a balance of local and global structure is needed
- PCA is best for speed, interpretability, and preprocessing pipelines

---

## Dependencies

```
numpy
pandas
matplotlib
seaborn
scikit-learn
scipy
umap-learn
```

Install UMAP with:

```bash
pip install umap-learn
```

The notebook also uses Google Colab's `drive.mount` for file access.
