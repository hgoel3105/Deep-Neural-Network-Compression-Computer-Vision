# Deep Neural Network Compression and Computer Vision Suite
This repository implements foundational computer vision algorithms from scratch using NumPy and an end-to-end deep neural network compression pipeline using PyTorch. The compression system applies magnitude pruning, k-means weight quantization, and Huffman coding to reduce model storage requirements.

## Overview
* The Problem: Deep neural networks require high computational power and memory bandwidth, which restricts their deployment on edge hardware and resource-constrained devices.
* The Approach: The system implements the Han et al. (2016) three-stage compression architecture. It uses custom PyTorch modules with persistent binary masks for 90% magnitude pruning, k-means clustering for 4-bit weight quantization, and a lossless Huffman entropy encoder.
* The Result: The pipeline achieves a 13.90x reduction in model storage size and reduces active parameter count by over 90%, with less than a 3% decrease in classification accuracy on CIFAR-10.

## Repository Structure
```text
├── src/                  # Core compression package and execution scripts
│   ├── compression/      # Pruning, quantization, and Huffman coding modules
│   ├── models/           # CNN and ResNet-18 feature-based MLP architectures
│   ├── data/             # Dataset loading and ResNet feature extraction
│   └── utils/            # Sparse CSR serialization and evaluation plotting
├── assignments/          # Coursework notebooks implementing CV/ML algorithms
│   └── exploratory/      # Exploratory evaluation scripts
├── docs/                 # Project technical reports and academic reference papers
├── assets/               # Sample images and serialized compressed model archives
└── archive/              # Deprecated iterations and experimental pipelines
```

## Installation
```bash
git clone https://github.com/hgoel3105/Deep-Neural-Network-Compression-Computer-Vision.git
cd Deep-Neural-Network-Compression-Computer-Vision
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Execute the full compression pipeline on the CIFAR-10 convolutional neural network.
```bash
python src/main.py --model cnn --dataset cifar10 --sparsity 0.9 --clusters 16 --epochs 40 --finetune_epochs 40
```

Execute the compression pipeline on the multi-layer perceptron using pre-cached ResNet-18 features.
```bash
python src/main.py --model mlp --dataset cifar10 --sparsity 0.9 --clusters 16 --skip_extraction
```

Launch the Jupyter Notebook server to review the from-scratch computer vision assignments.
```bash
jupyter notebook assignments/
```
