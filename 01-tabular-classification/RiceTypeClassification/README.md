# Rice Type Classification using PyTorch

A binary classification project built with PyTorch to classify rice samples using morphological features extracted from rice grain images.

This is the first project in my **PyTorch Deep Learning Projects** repository, focusing on practical deep learning concepts and hands-on model development.

## Project Overview

The objective is to build a fully connected neural network that predicts the class of a rice sample based on its numerical features.

The project covers data preprocessing, custom PyTorch datasets, neural network construction, model training, validation, and final evaluation.

## Dataset

- **Source:** [Rice Type Classification – Kaggle](https://www.kaggle.com/datasets/mssmartypants/rice-type-classification)
- **Samples:** 18,185
- **Input Features:** 10 numerical features
- **Target:** `Class` (binary classification)
- **Duplicates Removed:** 0

### Class Distribution

| Class | Samples |
|---|---:|
| 0 | 8,200 |
| 1 | 9,985 |

### Features

- Area
- Major Axis Length
- Minor Axis Length
- Eccentricity
- Convex Area
- Equivalent Diameter
- Extent
- Perimeter
- Roundness
- Aspect Ratio

The dataset CSV is not included in this repository. Download it from Kaggle and place it inside the `data/` directory.

## Project Structure

```text
RiceTypeClassification/
├── data/
│   └── riceClassification.csv
├── project.ipynb
└── README.md
```

## Methodology

### 1. Data Preprocessing

- Checked and handled missing values.
- Removed the identifier column.
- Checked and removed duplicate observations.
- Separated input features and target labels.

### 2. Data Splitting and Normalization

The dataset was split into training, validation, and testing sets using stratified sampling.

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 12,729 | 70% |
| Validation | 2,728 | 15% |
| Testing | 2,728 | 15% |

Feature normalization was performed using maximum absolute values calculated from the training set only. The same values were applied to validation and test sets.

### 3. Custom Dataset and DataLoaders

- Implemented a custom PyTorch `Dataset` class.
- Converted features and labels into PyTorch tensors.
- Created separate DataLoaders for training, validation, and testing.
- Used a batch size of 8.

### 4. Neural Network Architecture

The model is a fully connected neural network:

| Layer | Configuration |
|---|---|
| Input Layer | 10 features |
| Hidden Layer | 10 neurons |
| Activation | ReLU |
| Output Layer | 1 neuron |
| Output Activation | Sigmoid |

The network contains **121 trainable parameters**.

### 5. Model Training

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Cross Entropy (`BCELoss`) |
| Epochs | 10 |
| Batch Size | 8 |

The training loop implements forward propagation, loss calculation, gradient zeroing, backpropagation, and optimizer updates.

Validation is performed after each epoch using evaluation mode and disabled gradient calculation.

## Results

The following results are from the recorded notebook execution:

| Metric | Test Result |
|---|---:|
| Accuracy | 98.97% |
| Precision – Class 0 | 0.99 |
| Recall – Class 0 | 0.99 |
| F1-score – Class 0 | 0.99 |
| Precision – Class 1 | 0.99 |
| Recall – Class 1 | 0.99 |
| F1-score – Class 1 | 0.99 |

### Confusion Matrix

```text
                 Predicted
                 0       1

Actual  0       1212     18
        1         10   1488
```

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## How to Run

Clone the repository:

```bash
git clone https://github.com/ahmedabdrabo1/pytorch-deep-learning-projects.git
```

Navigate to the project directory:

```bash
cd pytorch-deep-learning-projects/01-tabular-classification/RiceTypeClassification
```

Install the required libraries:

```bash
pip install torch numpy pandas scikit-learn matplotlib torchsummary jupyter
```

Download the dataset from Kaggle and place `riceClassification.csv` inside the `data/` directory.

Launch the notebook:

```bash
jupyter notebook project.ipynb
```

## Learning Objectives

Through this project, I practiced:

- Building neural networks using PyTorch.
- Implementing custom Dataset and DataLoader classes.
- Understanding forward propagation and backpropagation.
- Writing training and validation loops.
- Applying gradient-based optimization.
- Monitoring training and validation performance.
- Evaluating binary classification models.

---

**Part of:** [PyTorch Deep Learning Projects](https://github.com/ahmedabdrabo1/pytorch-deep-learning-projects)