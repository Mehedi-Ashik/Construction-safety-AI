# Construction Equipment Safety Dispatch

**ADS 0613-214 Artificial Intelligence Lab (Fall 2026) | Project 21**
**Student:** Mehedi Hasan Ashik | **Roll:** 251035037
**Department:** Artificial Intelligence and Data Science, Green University of Bangladesh
**Instructor:** Md. Maruful Islam Maruf | **Section:** 250 D1

A five-stage AI pipeline for a construction site: route planning, equipment placement, failure prediction, hazard-zone clustering and WEKA validation.

## Pipeline

| Stage | Topic | Method | Task |
|-------|-------|--------|------|
| 1 | Graph search | BFS, DFS, DLS, IDDFS, A* | Route an excavator across a 10x10 site grid with mud (cost 3) and blocked cells |
| 2 | CSP | Backtracking search | Place 6 machines in 12 zones; cranes avoid soft ground and need a safety buffer |
| 3 | Supervised ML | KNN (K=5), Decision Tree (depth 3) | Predict equipment status: Risk or Safe |
| 4 | Unsupervised ML | K-Means + Elbow method | Cluster site hazard zones by noise and dust |
| 5 | WEKA | J48, Naive Bayes, SimpleKMeans | 10-fold cross-validation on the ARFF dataset |

## Repository Structure

```text
Construction-safety-AI/
|-- README.md
|-- requirements.txt
|-- src/
|   `-- construction_safety.py      # Stages 1-4 (single script)
|-- data/
|   `-- construction_safety.arff    # Stage 5 dataset (200 instances)
|-- results/                        # Plots and WEKA output screenshots
`-- docs/
    |-- Project21_Report.pdf        # LaTeX report
    `-- Project21_Slides.pptx       # 8-slide presentation
```

## How to Run

```bash
pip install -r requirements.txt
python src/construction_safety.py
```

The script runs Stages 1-4 in order, prints the results to the terminal and saves the plots (`stage1_search.png` to `stage4_kmeans.png`) and two CSV files in the current folder. Set `SHOW_PLOTS = True` at the top of the script to open plot windows instead.

Stage 5 is done in the WEKA Explorer: open `data/construction_safety.arff` and run J48, NaiveBayes (10-fold cross-validation) and SimpleKMeans (numClusters 4, seed 10).

## Results

### Stage 1: Search on the weighted grid (start (0,0), goal (9,8))

| Algorithm | Path cost | Steps | Nodes expanded |
|-----------|-----------|-------|----------------|
| BFS | 21 | 17 | 77 |
| DFS | 45 | 37 | 38 |
| DLS (limit 20) | 25 | 19 | 166 |
| IDDFS (depth 17) | 21 | 17 | 1295 |
| **A\*** | **19** | 17 | 56 |

A* finds the cheapest route because it accounts for mud cost, while BFS and IDDFS only minimise the number of steps.

![Stage 1](results/stage1_search.png)

### Stage 2: CSP machine placement

Crane1 -> Z0, Crane2 -> Z2, Excavator -> Z5, Bulldozer -> Z7, Loader -> Z8, Roller -> Z9
Tries: 37 | Backtracks: 0

![Stage 2](results/stage2_csp.png)

### Stage 3: Supervised learning (fixed seed 42, 150 train / 50 test)

| Model | Test accuracy |
|-------|---------------|
| KNN (K=5) | 74.00% |
| Decision Tree (depth 3) | 92.00% |

KNN is weaker because the features are not scaled: engine hours (0-5000) dominate vibration (0-10) in the distance.

![Stage 3](results/stage3_boundary.png)

### Stage 4: K-Means and Elbow (160 points, K=4)

The WCSS curve bends at K=4 (1168.31), after which the drop is small.

![Stage 4](results/stage4_kmeans.png)

### Stage 5: WEKA (10-fold cross-validation, 200 instances)

| Classifier | Correct | Accuracy | Kappa | ROC area |
|------------|---------|----------|-------|----------|
| J48 | 171 / 200 | 85.5% | 0.6931 | 0.849 |
| Naive Bayes | 172 / 200 | 86.0% | 0.7016 | 0.936 |

SimpleKMeans (K=4, seed 10): within-cluster sum of squared errors = 46.05.

Screenshots: [J48](results/weka_j48.png), [Naive Bayes](results/weka_nb.png), [SimpleKMeans](results/weka_kmeans.png)

## Requirements

- Python 3.10+
- numpy, pandas, matplotlib, scikit-learn
- WEKA 3.8+ (Stage 5)

Note: Stages 3-4 were executed in Google Colab because a Windows Application Control policy on the author's laptop blocked scikit-learn.

## Documents

- Report: [docs/Project21_Report.pdf](docs/Project21_Report.pdf)
- Slides: [docs/Project21_Slides.pptx](docs/Project21_Slides.pptx)
