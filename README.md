# PCA Face Recognition (Eigenfaces) - Python Implementation

This repository contains a from-scratch Python implementation of Principal Component Analysis (PCA) for facial recognition using the **Eigenfaces** method. This project was developed as a practical application study for a linear algebra research homework on eigenvalues and eigenvectors.

## Project Structure
```
linear/
├── README.md               # Repository documentation and results
├── src/
│   ├── pca_classifier.py     # Custom PCA and Nearest Neighbor implementation
│   └── run_experiments.py    # Experiment execution, testing, and figure generation
└── report/
    ├── report.tex            # Full academic LaTeX report (with figures)
    ├── report_handwritten.tex# Handwritten-friendly LaTeX report (no figures)
    └── figures/              # Generated visual results
        ├── mean_face.png
        ├── eigenfaces.png
        ├── reconstruction.png
        └── accuracy_vs_components.png
```

---

## Experimental Results

Since the detailed numerical tables and graphs were removed from the written report to keep it focused on mathematical derivations, they are documented below. The classifier was trained and evaluated on the **Olivetti Faces dataset** (400 images, 40 subjects, 10 images each, size $64 \times 64 = 4096$ pixels).

### 1. Classification Accuracy Table
We used a stratified split taking 8 images per subject for training ($M = 320$) and 2 images per subject for testing ($80$ images). The table below lists the Nearest Neighbor classification accuracy on the test set for various numbers of principal components ($K$):

| Number of Components ($K$) | Dimension Reduction (%) | Recognition Accuracy (%) |
| :---: | :---: | :---: |
| 1 | 99.98% | 17.50% |
| 2 | 99.95% | 31.25% |
| 5 | 99.88% | 73.75% |
| **10** | **99.76%** | **91.25%** |
| 20 | 99.51% | 93.75% |
| **30 (Optimal)** | **99.27%** | **95.00%** |
| 50 | 98.78% | 95.00% |
| 100 | 97.56% | 95.00% |
| 150 | 96.34% | 95.00% |
| 200 | 95.12% | 95.00% |
| 300 | 92.68% | 95.00% |

### Key Observations
* **Optimal Trade-off:** With only **$K = 30$** components, the model reaches its peak classification accuracy of **95.00%**. This reduces the dimensionality of each image from $N=4096$ pixels to a vector of $30$ weights, yielding a **99.27% data reduction**.
* **Diminishing Returns:** For $K \ge 30$, the recognition accuracy plateaus at 95.00%. Adding more principal components only captures higher-frequency details that do not contribute to identifying the subjects.

---

## Visualizations

### 1. The Mean Face
The computed average face ($\Psi$) representing the common structural components of all faces in the dataset:

![Average Face](figures/mean_face.png)

### 2. First 10 Eigenfaces
The eigenvectors corresponding to the 10 largest eigenvalues. They capture global variations (like directional lighting and face shape):

![First 10 Eigenfaces](figures/eigenfaces.png)

### 3. Face Reconstruction
Reconstruction of a test face image $\Gamma_{\text{reconstructed}} = U_K \Omega_{\text{new}} + \Psi$ as a function of the number of components $K$:

![Reconstruction Comparison](figures/reconstruction.png)

### 4. Accuracy vs. $K$ Curve
A graphical representation of classification accuracy as a function of the number of principal components $K$:

![Accuracy Curve](figures/accuracy_vs_components.png)

---

## Getting Started

### Prerequisites
Make sure you have the following packages installed:
```bash
pip install numpy matplotlib scikit-learn
```

### Running the Code
1. Clone the repository and navigate to the source directory:
   ```bash
   cd linear/src
   ```
2. Execute the experiment script:
   ```bash
   python run_experiments.py
   ```
This will download the Olivetti faces dataset, run the training and testing cycles, print accuracy results to the terminal, and save the visualization plots inside `../report/figures/`.

---

## Acknowledgements
* The Olivetti Faces dataset provided by AT&T Laboratories Cambridge.
* Google Gemini AI for technical support and assistance with LaTeX formatting and Python code structure.
