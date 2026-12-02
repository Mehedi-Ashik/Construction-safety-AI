# Construction Equipment Safety Dispatch

**Course:** ADS 0613-214 Artificial Intelligence Lab (Fall 2026)
**Project:** 21, Construction Site Heavy Equipment Dispatch & Safety
**Student:** Mehedi Hasan Ashik | **Roll:** 251035037
**Department:** Artificial Intelligence and Data Science, Green University of Bangladesh
**Instructor:** Md. Maruful Islam Maruf

---

## Overview

An AI-based dispatch and safety system for a construction site. It routes heavy
machinery (excavators, cranes), assigns machines to safe operating zones,
predicts equipment failure, and clusters hazard zones, using a 5-stage pipeline
that covers Labs 01 to 06.

## Pipeline

| Stage | Lab | Technique | Task in this project |
|-------|-----|-----------|----------------------|
| 1 | Lab 1-2 | BFS, DFS, DLS, IDDFS, A* | Route excavators and cranes across the site grid |
| 2 | Lab 3 | Backtracking CSP | Assign machines to zones; cranes keep safety buffer zones |
| 3 | Lab 4 | KNN, Decision Tree | Predict equipment failure (`Risk` vs `Safe`) |
| 4 | Lab 5 | K-Means + Elbow (WCSS) | Cluster site hazard zones |
| 5 | Lab 6 | WEKA (J48, Naive Bayes, SimpleKMeans) | 10-fold cross-validation on `construction_safety.arff` |

## Project Structure

```
construction_safety_ai/
├── construction_safety.py     # Stages 1-2 (VS Code); Stages 3-4 run in Colab
├── construction_safety.arff   # Stage 5 dataset (WEKA)
├── stage1_search.png          # Stage 1 plot
├── stage2_csp.png             # Stage 2 plot
├── stage3_boundary.png        # Stage 3 decision boundaries
├── stage4_kmeans.png          # Stage 4 elbow + clusters
├── weka_j48.png               # WEKA J48 output
├── weka_nb.png                # WEKA Naive Bayes output
├── weka_kmeans.png            # WEKA SimpleKMeans output
├── README.md
└── report/                    # LaTeX report + slides
```

## Requirements

- Python 3.10+
- numpy, pandas, matplotlib, scikit-learn
- WEKA 3.8+ (for Stage 5)

```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## How to Run

```bash
python construction_safety.py
```

The script prints the comparison tables and saves the plots as `.png` files.
Stages 3 and 4 (scikit-learn) were run in Google Colab because Windows
Application Control blocked scikit-learn DLLs on the local machine.

## Stage 1: Search Results

Grid: 10x10 site, start (0, 0), goal (9, 8). Mud cells cost 3, open ground costs 1.

| Algorithm | Path Cost | Steps | Expanded Nodes |
|-----------|-----------|-------|----------------|
| BFS | 21 | 17 | 77 |
| DFS | 45 | 37 | 38 |
| DLS (limit=20) | 25 | 19 | 166 |
| IDDFS (depth=17) | 21 | 17 | 1295 |
| A* | 19 | 17 | 56 |

A* gives the lowest cost (19) because it accounts for mud cost, and it expands far fewer nodes than IDDFS.

## Stage 2: CSP Backtracking Results

6 machines placed in a 3x4 zone map. Constraints: one machine per zone, cranes
not on soft ground (Z5, Z6), no machine adjacent to a crane (safety buffer).

| Machine | Zone |
|---------|------|
| Crane1 | Z0 |
| Crane2 | Z2 |
| Excavator | Z5 |
| Bulldozer | Z7 |
| Loader | Z8 |
| Roller | Z9 |

Tries: 37 | Backtracks: 0

## Stage 3: Supervised ML Results

Fixed-seed dataset (seed=42), 200 rows, features: engine_hours, vibration.
Train/test split 75/25.

| Model | Test Accuracy |
|-------|---------------|
| KNN (K=5) | 74.00% |
| Decision Tree (depth=3) | 92.00% |

KNN is sensitive to feature scale (engine_hours range is far larger than vibration), so the Decision Tree performs better.

## Stage 4: K-Means + Elbow Results

Hazard zone data (noise dB, dust level), 160 points, fixed seed 42.
WCSS drops sharply until K=3-4 and then flattens, so the optimal K is 4.

## Stage 5: WEKA Results

Dataset: `construction_safety.arff`, 200 instances, 4 numeric attributes,
class `status {Risk, Safe}`. Test option: 10-fold cross-validation.

| Model | Correctly Classified | Kappa |
|-------|----------------------|-------|
| J48 | 171 / 200 (85.5%) | 0.6931 |
| Naive Bayes | 172 / 200 (86%) | 0.7016 |

SimpleKMeans (K=4): within-cluster sum of squared errors = 46.05.
Cluster sizes: 78, 40, 42, 40.

## Progress

- [x] Environment setup
- [x] Stage 1: Search
- [x] Stage 2: CSP Backtracking
- [x] Stage 3: KNN and Decision Tree
- [x] Stage 4: K-Means and Elbow
- [x] Stage 5: ARFF and WEKA
- [ ] LaTeX report
- [ ] 8-slide presentation

## Deliverables

1. `construction_safety.py`: executable Python code (Stages 1-4)
2. `construction_safety.arff`: WEKA dataset
3. LaTeX project report (PDF)
4. 8-slide presentation for the viva