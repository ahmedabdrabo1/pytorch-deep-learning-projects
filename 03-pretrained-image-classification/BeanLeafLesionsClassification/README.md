# Bean Leaf Lesions Classification using PyTorch

A multi-class image classification project using **GoogLeNet** pretrained on ImageNet and transfer learning with PyTorch.

The model classifies bean leaf images into three categories: Angular Leaf Spot, Bean Rust, and Healthy.

This is the third project in my **PyTorch Deep Learning Projects** repository, focusing on transfer learning and pretrained convolutional neural networks.

## Project Overview

The objective is to apply transfer learning using a pretrained GoogLeNet model and adapt it to a bean leaf disease classification task.

Instead of training an entire CNN from scratch, the pretrained feature extraction layers are frozen, and a new fully connected classification head is trained for the target classes.

The project covers:

- Dataset exploration and preparation.
- Image preprocessing using pretrained model weights.
- Custom PyTorch Dataset implementation.
- Stratified training and validation splitting.
- Pretrained GoogLeNet architecture.
- Feature extraction and frozen parameters.
- Training and validation loops.
- Best model selection using validation loss.
- Multi-class model evaluation.

## Dataset

**Bean Leaf Lesions Classification**

- **Source:** [Bean Leaf Lesions Classification – Kaggle](https://www.kaggle.com/datasets/marquis03/bean-leaf-lesions-classification)
- **Total Images:** 1,167
- **Classes:** 3
- **Image Format:** RGB

### Class Distribution

| Class | Images |
|---|---:|
| Angular Leaf Spot | 389 |
| Bean Rust | 393 |
| Healthy | 385 |
| **Total** | **1,167** |

The dataset is downloaded using KaggleHub and is not included in this repository.

## Project Structure

```text
BeanLeafLesionsClassification/
├── project.ipynb
└── README.md
```

The dataset is downloaded separately and excluded from version control.

## Methodology

### 1. Dataset Preparation

- Downloaded the dataset using KaggleHub.
- Automatically located the dataset root directory.
- Identified the expected class folders.
- Normalized class names for consistent label handling.
- Collected image paths, labels, and original dataset splits in a Pandas DataFrame.

### 2. Data Splitting

The original training directory was divided into training and validation subsets using stratified sampling.

The original held-out dataset split was reserved for final testing.

| Dataset | Samples |
|---|---:|
| Training | 878 |
| Validation | 156 |
| Testing | 133 |
| **Total** | **1,167** |

The validation subset was created from 15% of the original training data using `train_test_split` with `stratify`.

The held-out split was not used for training or model selection.

### 3. Label Encoding

Used Scikit-learn `LabelEncoder` to convert class names into numerical labels.

| Class | Encoded Label |
|---|---:|
| Angular Leaf Spot | 0 |
| Bean Rust | 1 |
| Healthy | 2 |

The encoder was fitted using training labels and reused for validation and testing.

### 4. Image Preprocessing

Used the preprocessing transformations associated with the pretrained GoogLeNet weights:

`GoogLeNet_Weights.DEFAULT`

This applies the recommended image resizing, center cropping, tensor conversion, and ImageNet normalization.

The resulting model input dimensions are:

- **Channels:** 3 (RGB)
- **Image Height:** 224
- **Image Width:** 224

### 5. Custom Dataset and DataLoaders

Implemented a custom `CustomImageDataset` class using `torch.utils.data.Dataset`.

The dataset handles:

- On-demand image loading using PIL.
- RGB image conversion.
- Image transformations.
- Numerical label encoding.

Separate DataLoaders were created for training, validation, and testing.

| Configuration | Value |
|---|---:|
| Batch Size | 8 |
| Image Size | 224 × 224 |
| Number of Channels | 3 |
| Number of Classes | 3 |

## Transfer Learning Architecture

### Pretrained Model

- **Architecture:** GoogLeNet (Inception v1)
- **Pretrained Weights:** ImageNet
- **Framework:** PyTorch / Torchvision

### Feature Extraction

The pretrained GoogLeNet parameters were frozen using:

`requires_grad = False`

The original fully connected classification layer was replaced with a new layer adapted to the three bean leaf classes.

### Classification Head

| Layer | Configuration |
|---|---|
| Original Fully Connected Input | 1,024 features |
| New Fully Connected Output | 3 classes |

Only the newly added classification layer was trained during this experiment.

**Trainable Parameters:** 3,075

Batch Normalization layers in the pretrained network were kept in evaluation mode during feature extraction to preserve their pretrained running statistics.

## Model Training

The model was trained using the following configuration:

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 8 |
| Epochs | 10 |
| Training Strategy | Feature Extraction |
| Model Selection | Lowest Validation Loss |

The training loop implements:

1. Forward propagation.
2. Loss calculation.
3. Gradient zeroing.
4. Backpropagation.
5. Optimizer updates.
6. Training loss and accuracy tracking.
7. Validation after each epoch.

The best model was selected based on validation loss.

**Best Validation Loss:** 0.2290 (Epoch 10)

**Validation Accuracy at Epoch 10:** 92.95%

## Evaluation Results

The selected model was evaluated on the held-out test dataset containing 133 images.

### Test Performance

| Metric | Result |
|---|---:|
| Test Loss | 0.2806 |
| Test Accuracy | **88.72%** |
| Macro Precision | 88.74% |
| Macro Recall | 88.75% |
| Macro F1-score | 88.72% |
| Weighted F1-score | 88.68% |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Angular Leaf Spot | 0.9048 | 0.8636 | 0.8837 | 44 |
| Bean Rust | 0.8444 | 0.8444 | 0.8444 | 45 |
| Healthy | 0.9130 | 0.9545 | 0.9333 | 44 |

### Evaluation Techniques

The notebook includes:

- Training and validation loss tracking.
- Training and validation accuracy tracking.
- Best model selection.
- Test loss and accuracy.
- Classification report.
- Confusion matrix.
- Actual versus predicted image visualization.

## Technologies

- Python
- PyTorch
- Torchvision
- GoogLeNet
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow (PIL)
- KaggleHub

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/ahmedabdrabo1/pytorch-deep-learning-projects.git
```

### 2. Navigate to the Project

```bash
cd pytorch-deep-learning-projects/03-pretrained-image-classification/BeanLeafLesionsClassification
```

### 3. Install Dependencies

```bash
pip install torch torchvision kagglehub numpy pandas matplotlib seaborn scikit-learn pillow jupyter
```

### 4. Launch the Notebook

```bash
jupyter notebook project.ipynb
```

The notebook downloads the dataset using KaggleHub and loads the pretrained GoogLeNet weights through Torchvision.

## Learning Objectives

Through this project, I practiced:

- Understanding transfer learning.
- Using pretrained CNN architectures.
- Applying ImageNet preprocessing.
- Freezing pretrained model parameters.
- Replacing classification heads.
- Training only selected model parameters.
- Handling Batch Normalization during feature extraction.
- Implementing training and validation loops.
- Selecting models based on validation loss.
- Evaluating multi-class image classification models.

---

**Part of:** [PyTorch Deep Learning Projects](https://github.com/ahmedabdrabo1/pytorch-deep-learning-projects)