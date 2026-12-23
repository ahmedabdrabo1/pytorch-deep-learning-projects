# Animal Faces Classification using PyTorch

A multi-class image classification project built with PyTorch using a custom Convolutional Neural Network (CNN).

The model learns to classify animal face images into three categories: **Cat, Dog, and Wild**.

This is the second project in my PyTorch Deep Learning Projects repository, focusing on image processing, CNN architecture, model training, and evaluation.

## Project Overview

The objective is to build a CNN from scratch that extracts visual features from animal face images and predicts their corresponding categories.

The project covers:

- Image dataset exploration and visualization.
- Image preprocessing and normalization.
- Custom PyTorch Dataset implementation.
- DataLoader preparation.
- CNN architecture design.
- Training and validation loops.
- Model selection using validation loss.
- Multi-class classification evaluation.

## Dataset

**Animal Faces-HQ (AFHQ)**

- **Source:** [Animal Faces Dataset – Kaggle](https://www.kaggle.com/datasets/andrewmvd/animal-faces)
- **Total Images:** 16,130
- **Image Classes:** 3
- **Image Format:** RGB
- **Original Image Size:** 512 × 512
- **Model Input Size:** 128 × 128

### Classes

| Class | Total Images |
|---|---:|
| Cat | 5,653 |
| Dog | 5,239 |
| Wild | 5,238 |
| **Total** | **16,130** |

The dataset is downloaded using `kagglehub` and is not included in this repository.

## Project Structure

```text
AnimalFaces/
├── project.ipynb
└── README.md
```

The dataset is downloaded separately and excluded from version control.

## Methodology

### 1. Dataset Preparation

- Downloaded the AFHQ dataset using KaggleHub.
- Located the original training and validation directories.
- Collected image paths and corresponding labels.
- Created a DataFrame to organize image metadata.
- Explored class distribution and dataset structure.

### 2. Data Splitting

The original training split was divided into training and validation subsets using stratified sampling.

The original validation folder was reserved as the final test dataset.

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 12,435 | 77.04% |
| Validation | 2,195 | 13.61% |
| Testing | 1,500 | 9.30% |
| **Total** | **16,130** | **100%** |

The validation subset was created using 15% of the original training data.

The final test set was kept separate from training and model selection.

### 3. Label Encoding

Used Scikit-learn `LabelEncoder` to convert animal categories into numerical labels.

| Class | Encoded Label |
|---|---:|
| Cat | 0 |
| Dog | 1 |
| Wild | 2 |

### 4. Image Preprocessing

Applied the following transformations:

- Resized images to 128 × 128 pixels.
- Converted images into PyTorch tensors.
- Applied RGB channel normalization using a mean and standard deviation of 0.5 per channel.

The normalized pixel values are mapped approximately to the range [-1, 1].

### 5. Custom Dataset and DataLoaders

Implemented a custom `CustomImageDataset` class by inheriting from `torch.utils.data.Dataset`.

The dataset handles:

- Image loading using PIL.
- RGB conversion.
- Image transformations.
- Label encoding.
- On-demand image loading.

Separate DataLoaders were created for training, validation, and testing.

| Configuration | Value |
|---|---:|
| Batch Size | 16 |
| Number of Classes | 3 |
| Image Dimensions | 128 × 128 |
| Number of Channels | 3 |

## CNN Architecture

Built a custom Convolutional Neural Network using PyTorch.

### Feature Extraction

The network consists of three convolutional blocks:

| Layer | Input Channels | Output Channels | Operations |
|---|---:|---:|---|
| Block 1 | 3 | 32 | Conv2d + ReLU + MaxPool |
| Block 2 | 32 | 64 | Conv2d + ReLU + MaxPool |
| Block 3 | 64 | 128 | Conv2d + ReLU + MaxPool |

Each convolution uses a 3 × 3 kernel with padding 1.

### Classification Head

- Adaptive Average Pooling to 4 × 4.
- Flatten.
- Fully Connected Layer: 2048 → 256.
- ReLU activation.
- Dropout (0.3).
- Output Layer: 256 → 3.

**Trainable Parameters:** 618,563

The model returns raw logits, which are passed directly to `CrossEntropyLoss`.

## Model Training

The model was trained using the following configuration:

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 16 |
| Epochs | 10 |
| Model Selection | Lowest Validation Loss |

The training loop implements:

1. Forward propagation.
2. Loss calculation.
3. Gradient zeroing.
4. Backpropagation.
5. Optimizer updates.
6. Training accuracy and loss tracking.

The model was evaluated on the validation set after each epoch.

The checkpoint with the lowest validation loss was retained for final evaluation.

**Best Validation Loss:** 0.0757 (Epoch 6).

## Evaluation Results

The selected model was evaluated on the independent test dataset containing 1,500 images.

### Test Accuracy

| Metric | Result |
|---|---:|
| Test Accuracy | **97.20%** |
| Macro Precision | 97.24% |
| Macro Recall | 97.20% |
| Macro F1-score | 97.20% |
| Weighted F1-score | 97.20% |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cat | 0.9877 | 0.9660 | 0.9767 | 500 |
| Dog | 0.9777 | 0.9640 | 0.9708 | 500 |
| Wild | 0.9517 | 0.9860 | 0.9686 | 500 |

### Model Evaluation

The evaluation process includes:

- Training and validation loss curves.
- Training and validation accuracy curves.
- Classification report.
- Confusion matrix.
- Visualization of actual and predicted labels.

These evaluations help understand overall performance and identify classification errors.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow (PIL)
- KaggleHub

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/ahmedabdrabo1/pytorch-deep-learning-projects.git
```

### 2. Navigate to the Project

```bash
cd pytorch-deep-learning-projects/02-image-classification/AnimalFaces
```

### 3. Install Dependencies

```bash
pip install torch torchvision kagglehub numpy pandas matplotlib seaborn scikit-learn pillow jupyter
```

### 4. Launch the Notebook

```bash
jupyter notebook project.ipynb
```

The notebook downloads the dataset automatically using KaggleHub.

## Learning Objectives

Through this project, I practiced:

- Understanding image data and preprocessing.
- Building custom PyTorch Dataset classes.
- Working with DataLoaders and mini-batch training.
- Understanding convolutional layers and pooling.
- Designing CNN architectures from scratch.
- Implementing multi-class classification.
- Writing training and evaluation loops.
- Monitoring validation performance.
- Selecting the best model using validation loss.
- Evaluating classification performance using multiple metrics.

---

**Part of:** [PyTorch Deep Learning Projects](https://github.com/ahmedabdrabo1/pytorch-deep-learning-projects)