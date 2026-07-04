# Deep Neural Network Compression & Computer Vision Suite

> A production-grade MLOps and Computer Vision framework implementing from-scratch image processing algorithms and an end-to-end PyTorch Deep Compression pipeline based on Han et al. (2016).

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 📌 Overview

Modern deep neural networks demand gigabytes of memory and billions of floating-point operations per second (FLOPS), creating severe deployment bottlenecks on mobile phones, IoT sensors, and edge hardware. 

This repository addresses this challenge through two foundational pillars:
1. **From-Scratch Computer Vision & ML Algorithms**: Rigorous implementations of classical transforms (2D FFT, Sobel, Canny Edge Detection, Harris Corner Detection, K-Means, and MLPs) built entirely from first principles using vectorized NumPy mathematics.
2. **End-to-End Deep Compression Pipeline**: A modular PyTorch framework implementing Han et al. (2016) (*"Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding"*). By stacking magnitude pruning, $k$-means weight quantization, and Huffman coding, the pipeline compresses model storage footprint by up to **13.90×** while shedding **>90% of active parameters** with negligible impact on predictive accuracy (<3% drop).

```
[Dense 32-bit FP Model] 
       │
       ▼  Stage 1: Magnitude Pruning (90% Sparsity) + Gradient-Masked Retraining
[Sparse 16-bit Model] 
       │
       ▼  Stage 2: K-Means Trained Quantization (k=16 Clusters / 4-bit Shared Weights)
[Quantized 4-bit Model] 
       │
       ▼  Stage 3: Lossless Huffman Entropy Coding (~3.7 bits/symbol)
[Compressed CSR Archive] ──► 13.90× Physical Storage Reduction on Disk!
```

---

## 📂 Repository Structure

The codebase is organized following industry-standard MLOps and Python packaging conventions:

```text
├── src/                         # Core executable Python package & compression pipeline
│   ├── __init__.py
│   ├── config.py                # Hyperparameters, paths, and training configurations
│   ├── main.py                  # End-to-end CLI training & compression script
│   ├── compression/             # Pruning, quantization, and Huffman coding modules
│   │   ├── __init__.py
│   │   ├── conv2d.py            # CompressedConv2d custom PyTorch layer with persistent masking
│   │   ├── linear.py            # CompressedLinear custom PyTorch layer with codebook lookup
│   │   ├── pruning.py           # Magnitude-based pruning & sparsity evaluation
│   │   ├── quantization.py      # K-means weight quantization & centroid clustering
│   │   └── huffman.py           # Lossless Huffman entropy encoding engine
│   ├── models/                  # Neural network architectures
│   │   ├── __init__.py
│   │   ├── cnn.py               # CIFAR-10 Convolutional Neural Network
│   │   └── mlp.py               # ResNet-18 feature-based Multi-Layer Perceptron
│   ├── data/                    # Dataset loading & ResNet feature caching
│   │   ├── __init__.py
│   │   └── loader.py            # CIFAR-10 / MNIST loaders & backbone feature extraction
│   └── utils/                   # Serialization and plotting utilities
│       ├── __init__.py
│       ├── serialization.py     # Custom sparse CSR .npz model saving/loading
│       └── visualization.py     # Sparsity heatmaps, weight histograms, and training curves
├── assignments/                 # Modular Jupyter notebooks for CV/ML coursework
│   ├── Assignment_1.ipynb       # Frequency Domain Analysis, 2D FFT & Phase Reconstruction
│   ├── Assignment_2.ipynb       # Color Spaces, Histograms & White Balancing
│   ├── Assignment_3.ipynb       # Spatial Convolutions, Sobel & Laplacian Edge Detection
│   ├── Assignment_4.ipynb       # Canny Edge & Harris Corner Detector from Scratch
│   ├── Assignment_5.ipynb       # Linear/Logistic Regression & K-Means from Scratch
│   ├── Assignment_7.ipynb       # Multilayer Perceptron (MLP) from Scratch in PyTorch
│   ├── Group_Assignment_1.ipynb # Custom PyTorch DataLoaders & Feature Extraction
│   └── exploratory/             # Exploratory notebooks and scratchpad evaluations
│       └── test.ipynb
├── docs/                        # Project reports, reference papers, and lecture notes
│   ├── DNN_CV_project_report.pdf # Capstone Project Report (Han et al. Deep Compression)
│   └── lectures/                # Course lecture slides & reference research papers
├── assets/                      # Sample images, visual outputs, and dataset artifacts
│   ├── images/                  # Test images used in assignments (einstein.jpg, etc.)
│   └── compressed_models/       # Serialized .npz compressed models & benchmark plots
├── archive/                     # Deprecated or exploratory versions kept for reference
│   ├── deep_compression_v1/     # Older iteration of deep compression pipeline
│   └── experimental_pipeline/   # Experimental simplified pipeline
├── requirements.txt             # Clean, unpinned Python dependency file
└── README.md                    # Project documentation
```

---

## 🛠️ Installation

Clone the repository and install the dependencies in a clean virtual environment:

```bash
# 1. Clone the repository
git clone https://github.com/username/Deep-Neural-Network-Compression-CV.git
cd Deep-Neural-Network-Compression-CV

# 2. Create and activate a virtual environment
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# 3. Install required dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Running the Deep Compression Pipeline (CLI)

You can execute the complete end-to-end compression pipeline (Baseline Training ➔ Pruning ➔ Fine-Tuning ➔ Quantization ➔ Huffman Coding) directly from the command line using `src/main.py`:

```bash
# Run compression on a CNN architecture trained on CIFAR-10 (90% target sparsity, 4-bit quantization)
python src/main.py --model cnn --dataset cifar10 --sparsity 0.9 --clusters 16 --epochs 40 --finetune_epochs 40

# Run compression on an MLP architecture using pre-cached ResNet-18 feature vectors
python src/main.py --model mlp --dataset cifar10 --sparsity 0.9 --clusters 16 --skip_extraction
```

**Key CLI Arguments:**
* `--model`: Choose architecture (`cnn` or `mlp`).
* `--dataset`: Choose dataset (`cifar10`, `cifar100`, `mnist`, `fashion_mnist`).
* `--sparsity`: Global magnitude pruning sparsity target (default: `0.9` for 90%).
* `--clusters`: Number of $k$-means quantization clusters (default: `16` for 4-bit representation).
* `--skip_extraction`: Use previously cached ResNet-18 features to speed up MLP training runs.

Upon completion, compressed models (in custom sparse CSR `.npz` format) and benchmark visualization plots are saved automatically to `assets/compressed_models/`.

### 2. Exploring Coursework Assignments & Notebooks

All coursework assignments and from-scratch CV/ML implementations are standalone Jupyter Notebooks located in `assignments/`. They have been configured with robust relative paths so they execute cleanly out-of-the-box:

```bash
# Launch Jupyter Notebook server
jupyter notebook assignments/
```

* Open **`Assignment_4.ipynb`** to view the multi-stage **Canny Edge Detector** and **Harris Corner Detector** implemented purely in NumPy without OpenCV.
* Open **`Assignment_1.ipynb`** to explore 2D Fast Fourier Transforms (FFT) and phase-only image reconstruction.
* Open **`Assignment_5.ipynb`** to review regularized Linear/Logistic Regression and vectorized $K$-Means matrix clustering from scratch.

---

## 📊 Experimental Benchmark (CIFAR-10 CNN)

| Pipeline Stage | Active Parameters | Storage Format | Size on Disk (KB) | Compression Ratio | Test Accuracy (%) | Delta vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Baseline Model** | 268,650 | 32-bit Float (Dense) | **1051.5 KB** | $1.00\times$ | **74.41%** | Baseline |
| **1. Pruned (After Retraining)** | 26,847 (90% sparse) | 16-bit / Sparse CSR | 88.0 KB | $11.95\times$ | **72.66%** | $-1.75\%$ |
| **2. Quantized ($k=16$)** | 16 Centroids + Indices | 4-bit Shared Indices | **75.6 KB** | **13.90×** | **71.68%** | **$-2.73\%$** |
| **3. Huffman Encoded** | Variable Bitstream | ~3.7 bits / symbol | *Bit-level optimized* | **Theoretical $8.41\times$** on indices | **71.68%** | Lossless stage |

---

## 📜 License

This project is open-source and licensed under the MIT License. See the `LICENSE` file for details.
