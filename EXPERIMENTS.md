# Swin Transformer vs SparseSwin on CIFAR-10

This document provides instructions for training and comparing the standard Swin Transformer with SparseSwin on the CIFAR-10 dataset.

## Prerequisites

- Python 3.8+
- PyTorch 2.0+
- torchvision
- CUDA-compatible GPU (recommended)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/KrisnaPinasthika/SparseSwin.git
   cd SparseSwin
   ```

2. Install the required packages:
   ```bash
   pip install torch torchvision numpy
   ```

## Training the Models

### 1. Standard Swin Transformer

To train the standard Swin Transformer (baseline) on CIFAR-10:

```bash
python train_swin_baseline.py
```

This script will:
- Download the CIFAR-10 dataset (if not already present)
- Train a Swin-Tiny model on CIFAR-10
- Save the best model as `best_swin_baseline.pth`
- Print training progress and validation accuracy

### 2. SparseSwin

To train the SparseSwin model on CIFAR-10:

```bash
python train_sparseswin.py
```

This script will:
- Download the CIFAR-10 dataset (if not already present)
- Train a SparseSwin model (Swin-Tiny with SparTa blocks) on CIFAR-10
- Save the model checkpoints in the `SavedModel/cifar10/` directory
- Print training progress and validation accuracy

## Expected Results

Based on the paper, we expect:

| Model | Parameters | Top-1 Accuracy (CIFAR-10) |
|-------|------------|---------------------------|
| Swin-Tiny | ~28M | ~95-96% |
| SparseSwin | ~27M | ~97.4% |

## Monitoring Training

You can monitor the training progress using the console output. Both scripts will display:
- Training loss and accuracy
- Validation loss and accuracy
- Best model saved when validation accuracy improves

## Comparing Results

After training both models, you can compare their performance by:

1. Checking the final validation accuracy reported in the console output
2. Looking at the saved model files for the best validation accuracy
3. Optionally, you can create a comparison script to evaluate both models on the test set

## Notes

- Training times will vary based on your hardware. With a modern GPU, expect several hours for 100 epochs.
- The models use different configurations (e.g., learning rate, batch size) that were found to work well in practice.
- You may need to adjust the batch size based on your GPU memory.

## References

- [SparseSwin: Swin Transformer with Sparse Transformer Block](https://doi.org/10.1016/j.neucom.2024.127433)
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)
