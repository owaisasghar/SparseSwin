# SparseSwin: Experimental Reproduction and Analysis

[![Paper](https://img.shields.io/badge/Paper-Neurocomputing-blue)](https://doi.org/10.1016/j.neucom.2024.127433)
[![Code](https://img.shields.io/badge/Code-PyTorch-red)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIFAR10%2F100%2FCOCO-green)](https://www.cs.toronto.edu/~kriz/cifar.html)

This repository contains the experimental reproduction and analysis of the SparseSwin paper, including comprehensive experiments on CIFAR-10, CIFAR-100, and MS COCO datasets.

## 📋 Table of Contents

- [Paper Abstract](#paper-abstract)
- [Experimental Results Summary](#experimental-results-summary)
- [Installation](#installation)
- [Datasets](#datasets)
- [Usage](#usage)
- [File Structure](#file-structure)
- [Experiment Details](#experiment-details)
- [Citation](#citation)

## 📄 Paper Abstract

Advancements in computer vision research have put transformer architecture as the state-of-the-art in computer vision tasks. One of the known drawbacks of the transformer architecture is the high number of parameters, this can lead to a more complex and inefficient algorithm. This paper aims to reduce the number of parameters and in turn, made the transformer more efficient. We present Sparse Transformer (SparTa) Block, a modified transformer block with an addition of a sparse token converter that reduces the dimension of high-level features to the number of latent tokens. We implemented the SparTa Block within the Swin-T architecture (SparseSwin) to leverage Swin's proficiency in extracting low-level features and enhance its capability to extract information from high-level features while reducing the number of parameters.

## 🎯 Experimental Results Summary

### Task 2: Paper Reproduction (CIFAR-10 & CIFAR-100)

| Dataset   | Our Results | Paper Results | Gap    | Epochs | Notes |
|-----------|-------------|---------------|--------|--------|-------|
| CIFAR-10  | **96.31%**  | 97.43%        | -1.12% | 100    | Excellent reproduction |
| CIFAR-100 | **81.63%**  | 85.35%        | -3.72% | 72     | Good results, could improve with more training |

### Task 3: MS COCO Object Detection

| Metric | Result | Performance Level |
|--------|--------|------------------|
| mAP@[.5:.95] | **25.5%** | Fair (compared to YOLO benchmarks) |
| mAP@.5 | **40.2%** | Good for sparse transformer |
| mAP@.75 | **27.1%** | Reasonable precision |
| mAP (small) | **6.7%** | Challenging for small objects |
| mAP (medium) | **29.7%** | Good performance |
| mAP (large) | **40.7%** | Strong on large objects |

### Task 4: Swin vs SparseSwin Comparison (CIFAR-10)

| Model | Architecture | Accuracy | Parameters | Pretrained | Notes |
|-------|-------------|----------|------------|------------|-------|
| **Swin Transformer** | Swin-Tiny | **98.16%** | ~28M | ✅ Yes | Baseline model |
| **SparseSwin** | SparseSwin-Tiny | **97.00%** | ~27M | ❌ No | With SparTa blocks |

**Key Findings:**
- SparseSwin achieves competitive accuracy with fewer parameters
- The 1.16% gap may be due to pretraining advantage of baseline Swin
- SparseSwin shows promise for efficient transformer design

## 🚀 Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-compatible GPU (recommended)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/owaisasghar/SparseSwin.git
   cd SparseSwin
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Datasets

The experiments use three main datasets:

- **CIFAR-10**: Automatically downloaded via torchvision
- **CIFAR-100**: Automatically downloaded via torchvision  
- **MS COCO**: Download and extract to `./coco/` directory

### COCO Dataset Setup
```bash
# Download COCO 2017 dataset
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

# Extract to coco directory
unzip train2017.zip -d coco/
unzip val2017.zip -d coco/
unzip annotations_trainval2017.zip -d coco/
```

## 💻 Usage

### 1. CIFAR-10/100 Reproduction

**Train SparseSwin on CIFAR-10:**
```bash
python train_cifar.py  # For CIFAR-10 (uncomment lines 30-39)
```

**Train SparseSwin on CIFAR-100:**
```bash
python train_cifar.py  # For CIFAR-100 (default configuration)
```

**Alternative training with arguments:**
```bash
python train_cifar_args.py --dataset cifar10 --epochs 100 --batch_size 12
python train_cifar_args.py --dataset cifar100 --epochs 100 --batch_size 12
```

### 2. MS COCO Object Detection

**Train SparseSwin on COCO:**
```bash
cd SparseSwinDet
python train.py \
    --sparseswin_type base \
    --image_size 512 \
    --batch_size 4 \
    --lr 1e-4 \
    --num_epochs 50 \
    --data_path ../coco \
    --saved_path trained_models \
    --log_path tensorboard_logs
```

**Evaluate mAP:**
```bash
python mAP_evaluation.py --model_path trained_models/best_model.pth
```

### 3. Swin vs SparseSwin Comparison

**Train baseline Swin Transformer:**
```bash
python train_swin_baseline.py
```

**Train SparseSwin:**
```bash
python train_sparseswin.py
```

**Monitor with Weights & Biases:**
- Both scripts automatically log to W&B project: `SparseSwin-CIFAR10-Comparison`
- View training progress, metrics, and model comparisons in your W&B dashboard

### 4. Inference and Testing

**Test on demo images:**
```bash
python demo_inference.py
```

**Test on CIFAR test sets:**
```bash
python test_cifar10_images.py
python test_cifar100_images.py
```

**Inference with trained models:**
```bash
python inference_sparseswin.py --model_path SavedModel/cifar10/SparseSwin_l1_1e-4.pt
```

## 📁 File Structure

```
SparseSwin/
├── Models/                          # Model architectures
│   ├── SparseSwin.py               # SparseSwin implementation
│   ├── SparseSwinEncoder.py        # Encoder components
│   └── MultiHeadAttention.py       # Attention mechanisms
├── SparseSwinDet/                   # Object detection variant
│   ├── train.py                    # COCO training script
│   ├── mAP_evaluation.py           # COCO evaluation
│   └── src/                        # Detection-specific modules
├── SavedModel/                      # Trained model checkpoints
│   ├── cifar10/                    # CIFAR-10 models
│   ├── cifar100/                   # CIFAR-100 models
│   └── imagenet100/                # ImageNet-100 models
├── checkpoints/                     # Training checkpoints
├── datasets/                        # Downloaded datasets
├── coco/                           # MS COCO dataset
├── demo_images/                     # Sample test images
├── train_cifar.py                  # CIFAR training (main)
├── train_cifar_args.py             # CIFAR training (with args)
├── train_sparseswin.py             # SparseSwin CIFAR-10 training
├── train_swin_baseline.py          # Baseline Swin training
├── inference_sparseswin.py         # Model inference script
├── test_cifar10_images.py          # CIFAR-10 testing
├── test_cifar100_images.py         # CIFAR-100 testing
├── build_model.py                  # Model building utilities
├── traintest.py                    # Training/testing functions
├── checkpoint_utils.py             # Checkpoint management
└── requirements.txt                # Dependencies
```

## 🔬 Experiment Details

### Training Configuration

**CIFAR Experiments:**
- Optimizer: AdamW
- Learning Rate: 5e-5
- Weight Decay: 0.01
- Batch Size: 12 (CIFAR), 32 (comparison)
- Image Size: 224x224
- Scheduler: CosineAnnealingLR (comparison experiments)

**COCO Experiments:**
- Optimizer: AdamW  
- Learning Rate: 1e-4
- Batch Size: 4
- Image Size: 512x512
- Epochs: 50

### Model Configurations

**SparseSwin Settings:**
- Architecture: SparseSwin-Tiny/Base
- Latent Tokens: 49
- Latent Dimensions: 256
- Regularization: L1 (λ=1e-5)
- Sparse Transformer Blocks: 2

### Monitoring and Logging

- **Weights & Biases**: Automatic experiment tracking
- **TensorBoard**: Training metrics visualization
- **Checkpoints**: Automatic model saving and resuming

## 📈 Performance Analysis

### Strengths
1. **Parameter Efficiency**: SparseSwin achieves competitive results with fewer parameters
2. **Scalability**: SparTa blocks maintain efficiency with larger input sizes
3. **Versatility**: Applicable to classification, detection, and segmentation tasks

### Areas for Improvement
1. **CIFAR-100**: Could benefit from longer training and hyperparameter tuning
2. **COCO Detection**: Performance gap compared to specialized object detectors
3. **Pretraining**: SparseSwin could benefit from ImageNet pretraining

### Future Work
- [ ] Implement learning rate warmup for CIFAR-100
- [ ] Add stronger data augmentation techniques
- [ ] Explore different latent token configurations
- [ ] Compare with other efficient transformer variants

## 📝 Citation

```bibtex
@article{PINASTHIKA2024127433,
    title = {SparseSwin: Swin transformer with sparse transformer block},
    journal = {Neurocomputing},
    volume = {580},
    pages = {127433},
    year = {2024},
    issn = {0925-2312},
    doi = {https://doi.org/10.1016/j.neucom.2024.127433},
    url = {https://www.sciencedirect.com/science/article/pii/S0925231224002042},
    author = {Krisna Pinasthika and Blessius Sheldo Putra Laksono and Riyandi Banovbi Putera Irsal and Syifa' Hukma Shabiyya and Novanto Yudistira},
    keywords = {CIFAR10, CIFAR100, Computer vision, Image classification, ImageNet100, Transformer}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Acknowledgments

- Original SparseSwin paper authors
- PyTorch and torchvision teams
- CIFAR and COCO dataset providers
- Weights & Biases for experiment tracking
