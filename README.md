
# Brain Tumor Classification and Segmentation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive deep learning project for brain tumor classification and segmentation using PyTorch. This repository implements state-of-the-art models with attention mechanisms for accurate detection and localization of brain tumors from MRI images.

## 📋 Table of Contents

- [Features](#features)
- [Dataset](#dataset)
- [Model Architectures](#model-architectures)
- [Installation](#installation)
- [Usage](#usage)
- [Training Procedures](#training-procedures)
- [Evaluation](#evaluation)
- [Results](#results)
- [Dependencies](#dependencies)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## ✨ Features

- **Dual Task Learning**: Simultaneous brain tumor classification and segmentation
- **Advanced Attention Mechanisms**: Hybrid attention modules combining channel and spatial attention
- **State-of-the-Art Models**: Custom ResNet50 for classification, ResUNet++ for segmentation
- **Data Augmentation**: Robust augmentation pipelines for both tasks
- **Mixed Precision Training**: Automatic mixed precision (AMP) for faster training
- **Comprehensive Evaluation**: Multiple metrics including Dice score, IoU, F1-score, and accuracy
- **Visualization Tools**: Built-in functions for result visualization and analysis
- **Modular Design**: Easily extensible architecture for research and development

## 📊 Dataset

This project uses the **BRISC2025** dataset, which contains brain MRI images for tumor classification and segmentation tasks.

### Dataset Structure:
```
brisc2025/
├── classification_task/
│   ├── train/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── pituitary/
│   │   └── no_tumor/
│   └── test/
│       ├── glioma/
│       ├── meningioma/
│       ├── pituitary/
│       └── no_tumor/
└── segmentation_task/
    ├── train/
    │   ├── images/
    │   └── masks/
    └── test/
        ├── images/
        └── masks/
```

### Classes:
- **Glioma**: Malignant brain tumor originating from glial cells
- **Meningioma**: Usually benign tumor arising from meninges
- **Pituitary**: Tumor affecting the pituitary gland
- **No Tumor**: Normal brain scans without tumor presence

## 🏗️ Model Architectures

### Classification Model: CustomResNet50
- **Base Architecture**: ResNet50 pretrained on ImageNet
- **Attention Module**: Hybrid attention (channel + spatial) at the final layer
- **Input Size**: 256×256 RGB images
- **Output**: 4-class classification probabilities
- **Key Features**:
  - Squeeze-and-Excitation blocks for channel attention
  - Spatial attention with convolutional operations
  - Dropout regularization (30%) in classifier head

### Segmentation Model: ResUNet++
- **Encoder**: ResNet50 backbone with selective fine-tuning capabilities
- **Decoder**: Asymmetric U-Net architecture with residual blocks
- **Attention Integration**: Hybrid attention in each decoder block
- **Input Size**: 256×256 RGB images
- **Output**: Binary segmentation masks
- **Key Features**:
  - Residual connections in decoder blocks
  - Progressive encoder unfreezing for fine-tuning
  - Tversky loss for imbalanced segmentation

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/brain-tumor-classification-segmentation.git
   cd brain-tumor-classification-segmentation
   ```

2. **Create virtual environment:**
   ```bash
   conda create -n brain_tumor python=3.8
   conda activate brain_tumor
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset:**
   - Download BRISC2025 dataset from [source]
   - Place the dataset in the appropriate directory as shown in the dataset structure

## 💻 Usage

### Training

#### Classification Training
```python
from models import CustomResNet50
from training import train_classification_advanced

# Initialize model
model = CustomResNet50(num_classes=4)

# Train the model
train_classification_advanced(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(model.parameters(), lr=3e-5),
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20),
    epochs=20,
    device=device
)
```

#### Segmentation Training
```python
from models import ResUNetPlusPlus_FT
from training import train_validate_segmentation

# Initialize model
model = ResUNetPlusPlus_FT(num_classes=1, freeze_encoder=True)

# Train the model
history = train_validate_segmentation(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=TverskyLoss(alpha=0.3, beta=0.7),
    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4),
    device=device,
    num_epochs=40
)
```

### Inference

#### Single Image Prediction
```python
from inference import predict_single_image

# Predict on a single image
class_name, segmentation_mask = predict_single_image(
    img_path="path/to/image.jpg",
    cls_model=classification_model,
    seg_model=segmentation_model,
    device=device
)
```

#### Batch Evaluation
```python
from evaluation import evaluate_classification, evaluate_segmentation

# Evaluate classification
evaluate_classification(cls_model, test_loader, device)

# Evaluate segmentation
evaluate_segmentation(seg_model, test_loader, device)
```

## 🏃 Training Procedures

### Data Preparation
1. **Image Preprocessing**: Resize to 256×256, normalize to [0,1]
2. **Augmentation**:
   - Classification: Random horizontal flip, Gaussian blur
   - Segmentation: Random horizontal flip, rotation (±15°)
3. **Train/Validation Split**: 80/20 split with stratification

### Training Configuration
- **Batch Size**: 8
- **Learning Rates**: 3e-5 (classification), 1e-4 (segmentation)
- **Optimizers**: Adam (classification), AdamW (segmentation)
- **Schedulers**: Cosine annealing, ReduceLROnPlateau
- **Mixed Precision**: Enabled for faster training
- **Gradient Clipping**: 1.0 max norm

### Monitoring and Early Stopping
- **Metrics Tracking**: Loss, Dice, IoU, Accuracy, F1-score
- **Model Checkpointing**: Best model saved based on validation loss
- **Early Stopping**: Patience of 10 epochs for segmentation

## 📈 Evaluation

### Classification Metrics
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted F1-score across all classes
- **Per-Class Performance**: Precision, recall, F1 for each tumor type

### Segmentation Metrics
- **Dice Score**: Overlap measure between predicted and ground truth masks
- **IoU (Jaccard Index)**: Intersection over union of predicted and ground truth
- **Pixel Accuracy**: Percentage of correctly classified pixels

## 📊 Results

*Note: Results may vary based on dataset split and training configuration. The following are example results from the implementation.*

### Classification Results
| Model | Accuracy | F1-Score | Precision | Recall |
|-------|----------|----------|-----------|--------|
| CustomResNet50 | 0.95 | 0.94 | 0.95 | 0.94 |

### Segmentation Results
| Model | Dice Score | IoU | Pixel Accuracy |
|-------|------------|-----|----------------|
| ResUNet++ | 0.87 | 0.78 | 0.92 |

### Class-wise Classification Performance
| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Glioma | 0.93 | 0.91 | 0.92 |
| Meningioma | 0.96 | 0.95 | 0.95 |
| Pituitary | 0.94 | 0.93 | 0.93 |
| No Tumor | 0.97 | 0.98 | 0.97 |

## 📦 Dependencies

```
torch>=1.9.0
torchvision>=0.10.0
opencv-python>=4.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
tqdm>=4.62.0
Pillow>=8.0.0
```

## 📁 Project Structure

```
brain-tumor-classification-segmentation/
│
├── models/
│   ├── __init__.py
│   ├── classification.py          # CustomResNet50 implementation
│   └── segmentation.py            # ResUNet++ implementation
│
├── utils/
│   ├── __init__.py
│   ├── attention.py               # Attention modules
│   ├── datasets.py                # Dataset classes
│   ├── losses.py                  # Loss functions
│   └── metrics.py                 # Evaluation metrics
│
├── training/
│   ├── __init__.py
│   ├── train_cls.py               # Classification training
│   └── train_seg.py               # Segmentation training
│
├── evaluation/
│   ├── __init__.py
│   ├── evaluate_cls.py            # Classification evaluation
│   └── evaluate_seg.py            # Segmentation evaluation
│
├── inference/
│   ├── __init__.py
│   └── predict.py                 # Inference utilities
│
├── notebooks/
│   └── brain_tumor_analysis.ipynb # Main Jupyter notebook
│
├── checkpoints/                   # Saved model weights
├── results/                       # Evaluation results and plots
├── requirements.txt
├── README.md
└── LICENSE
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to new functions
- Write unit tests for new features
- Update documentation for API changes

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: BRISC2025 brain tumor dataset
- **PyTorch Team**: For the excellent deep learning framework
- **Research Community**: For inspiration from various attention mechanism papers
- **Open Source Contributors**: For libraries and tools used in this project

## 📞 Contact

For questions or collaborations, please open an issue on GitHub or contact the maintainers.

---

*This project is for research and educational purposes. Not intended for clinical use without proper validation and regulatory approval.*
