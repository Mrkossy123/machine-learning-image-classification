# Image Classification with CNN, VGG16 Features, Classical ML, and Neural Networks

This repository contains a Jupyter Notebook implementation of a binary image classification project.  
The goal is to classify images into two categories:

- **unpleasant**
- **pleasant**

The project explores and compares multiple machine learning and deep learning approaches, including:

- Convolutional Neural Network (**CNN**)
- **VGG16** feature extraction
- **K-Nearest Neighbors (KNN)**
- **Support Vector Machines (SVM)**
- **Random Forest**
- **Bagging Classifier**
- **Shallow Neural Network**
- **Deep Neural Network**

---

## Project Overview

This project investigates how different classifiers perform on the same binary image classification problem.

The workflow is divided into two main parts:

1. **Direct image-based learning**
   - A CNN is trained directly on resized image pixels.

2. **Feature-based learning**
   - A pretrained **VGG16** network is used as a feature extractor.
   - The extracted features are then used as input for several machine learning and neural network models such as KNN, SVM, Random Forest, Bagging, and MLP-based architectures.

The notebook also evaluates each model using standard classification metrics and ROC curves.

---

## Methods Implemented

### 1. Convolutional Neural Network (CNN)
A custom CNN is trained directly on the input images resized to **50x50**.  
Hyperparameters are tuned using **5-fold cross-validation**.

Tuned parameters include:
- Number of dense layers
- Dropout rate
- Batch size

---

### 2. VGG16 Feature Extraction
A pretrained **VGG16** model with `include_top=False` is used as a frozen convolutional backbone.

Processing steps:
- Images are preprocessed using `preprocess_input`
- VGG16 extracts convolutional feature maps
- Global Average Pooling converts those feature maps into fixed-size feature vectors

These features are then used by the following models.

---

### 3. K-Nearest Neighbors (KNN)
KNN is trained on VGG16-extracted features.

Tuned parameters:
- Distance metric: `manhattan`, `cosine`, `euclidean`
- Number of neighbors

---

### 4. Support Vector Machine (SVM)
SVM is also trained on VGG16 features.

Tuned parameters:
- Kernel: `rbf`, `poly`, `linear`, `sigmoid`
- Regularization parameter `C`

---

### 5. Random Forest
Random Forest is trained on VGG16 features.

Tuned parameters:
- Number of estimators
- Maximum tree depth

---

### 6. Bagging Classifier
A Bagging ensemble is implemented using **Linear SVM** as the base estimator.

Tuned parameter:
- Number of bagging estimators

---

### 7. Shallow Neural Network
A single-hidden-layer fully connected neural network is trained on VGG16 features.

Tuned parameters:
- Activation function
- Number of neurons
- Optimizer

---

### 8. Deep Neural Network
A multi-layer fully connected neural network is also trained on VGG16 features.

Tuned parameters:
- Number of hidden layers
- Number of neurons
- Activation function
- Optimizer

---

## Dataset Structure

The notebook expects the dataset to be organized like this:

```bash
project-folder/
│
├── Project1.ipynb
├── Test-IDs.csv
├── train-images/
│   └── train/
│       ├── unpleasant/
│       └── pleasant/
│
└── TEST_images/
    └── TEST_images/
