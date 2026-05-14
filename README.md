# PSO Hyper-Heuristic Feature Extraction for Hyperspectral Image Classification

A research implementation of **Particle Swarm Optimisation (PSO)**-based multilevel thresholding for hyperspectral image (HSI) classification. The project explores progressively advanced methods — from a baseline PSO to a full PSO with Hyper-Heuristics and Enhanced Feature Extraction — evaluated on benchmark HSI datasets.

---

## Project Overview

Hyperspectral images contain hundreds of spectral bands, making feature extraction and classification challenging. This project uses PSO to optimise multilevel thresholding, which drives spatial segmentation. The resulting segments, combined with spectral PCA features and texture descriptors, are fed into classifiers (SVM, Random Forest) for land-cover classification.

### Methods Implemented

| Method | File | Description |
|---|---|---|
| **PSO Baseline** | `src/pso_baseline.py` | Standard PSO with fuzzy entropy as the objective function |
| **PSO + ILS** | `src/pso_iterated_local_search.py` | PSO augmented with hill-climbing local search (Iterated Local Search) |
| **PSO + HH** | `src/pso_hyperheuristic.py` | PSO with a Hyper-Heuristic framework (Kapur entropy; selects among steepest-ascent HC, stochastic HC, random restart, simple HC) |
| **PSO + HH + Enhanced FE** | `src/pso_hyperheuristic_enhanced_fe.py` | Most advanced variant: enhanced fuzzy entropy, adaptive particle initialisation, GLCM/LBP textures, spectral vegetation indices, multi-scale spatial features |

---

## Datasets

The following benchmark hyperspectral datasets are used (downloaded automatically at runtime):

| Dataset | Spatial Size | Bands | Classes | Source |
|---|---|---|---|---|
| **Indian Pines** | 145×145 | 200 (corrected: 200) | 16 | [EHU](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |
| **Salinas** | 512×217 | 224 (corrected: 204) | 16 | [EHU](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |
| **Pavia University** | 610×340 | 103 | 9 | [EHU](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |

Dataset `.mat` files are stored in the `data/` directory and are downloaded automatically if not present.

---

## Repository Structure

```
PSO_HH_FE/
├── src/
│   ├── __init__.py
│   ├── pso_baseline.py                  # Baseline PSO (fuzzy entropy)
│   ├── pso_iterated_local_search.py     # PSO + Iterated Local Search
│   ├── pso_hyperheuristic.py            # PSO + Hyper-Heuristic (Kapur entropy)
│   └── pso_hyperheuristic_enhanced_fe.py # Enhanced PSO + HH + Feature Extraction
├── data/
│   ├── IndianPines_data.mat
│   ├── IndianPines_gt.mat
│   ├── PaviaU_data.mat
│   ├── PaviaU_gt.mat
│   ├── Salinas_data.mat
│   └── Salinas_gt.mat
├── main.py                              # Entry point CLI
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/mzoxolombini/PSO_HH_FE.git
cd PSO_HH_FE
pip install -r requirements.txt
```

---

## Usage

Run any method via the `main.py` entry point:

```bash
# Run the enhanced method (default)
python main.py --method enhanced

# Run baseline PSO
python main.py --method baseline

# Run PSO + Iterated Local Search
python main.py --method ils

# Run PSO + Hyper-Heuristic
python main.py --method hh
```

Or run a specific module directly:

```bash
python -m src.pso_hyperheuristic_enhanced_fe
```

---

## Methods Detail

### 1. PSO Baseline (`pso_baseline.py`)
- Uses **fuzzy entropy** as the objective function for multilevel thresholding
- Standard PSO with inertia weight, cognitive and social components
- Features: PCA (30 components) + spatial features + texture features
- Classifier: SVM (RBF) or Random Forest (best selected)

### 2. PSO + Iterated Local Search (`pso_iterated_local_search.py`)
- Extends the baseline with **hill-climbing local search** applied to the global best after every PSO iteration
- Helps escape local optima and fine-tune threshold positions
- Same feature extraction pipeline as baseline

### 3. PSO + Hyper-Heuristic (`pso_hyperheuristic.py`)
- Replaces fuzzy entropy with **Kapur's entropy** (sum of segment entropies)
- Adds a **Hyper-Heuristic** framework that adaptively selects among:
  - Steepest Ascent Hill Climbing
  - Stochastic Hill Climbing
  - Random Restart
  - Simple Hill Climbing
- Uses a **choice function** (softmax over recent performance) for heuristic selection
- Supports multiple datasets: IndianPines, Salinas, PaviaU
- Uses SLIC superpixels to refine the segmentation image (IndianPines-specific)
- Enhanced features: 50 PCA components, 12 spatial features, 5 texture features

### 4. Enhanced PSO + HH + Feature Extraction (`pso_hyperheuristic_enhanced_fe.py`)
- Most complete implementation
- **Enhanced fuzzy entropy** with adaptive region modelling (Gaussian membership functions)
- Adaptive PSO parameters: inertia weight decay, velocity clamping, temperature scheduling
- Hyper-Heuristic with 5 heuristics including tabu-list and stagnation detection
- Rich feature extraction:
  - GLCM texture (contrast, dissimilarity, homogeneity, energy, correlation)
  - LBP texture (multiple bands)
  - Spectral indices: NDVI, GNDVI, NDWI
  - Multi-scale spatial context (3×3, 5×5, 7×7 windows)
  - First and second spectral derivatives
  - PCA (15 components, 8 used as features)

---

## Metrics

All methods report:

| Metric | Description |
|---|---|
| **OA** | Overall Accuracy |
| **Kappa** | Cohen's Kappa coefficient |
| **MeanAcc** | Mean per-class accuracy |
| **PSNR** | Peak Signal-to-Noise Ratio of segmented vs original |
| **SSIM** | Structural Similarity Index |

---

## Results Summary (Expected)

The enhanced PSO + HH + FE method is expected to outperform the baseline by exploiting richer feature representations and adaptive optimisation. Results vary by dataset and number of thresholds `k ∈ {1, 2, 3, 4}`.

---

## Dependencies

- Python 3.8+
- `numpy`, `scipy`
- `scikit-learn`
- `scikit-image`
- `matplotlib`
- `tqdm` *(optional, for progress bars)*

---

## Citation

If you use this code in your research, please cite the relevant PSO and Hyper-Heuristic literature on multilevel thresholding of hyperspectral imagery.

---

## License

This project is for academic research purposes.
