# 🚀 Quick Start Guide

This guide helps you quickly reproduce the main experimental results from the SparseSwin research.

## ⚡ 5-Minute Setup

```bash
# 1. Clone and setup
git clone https://github.com/owaisasghar/SparseSwin.git
cd SparseSwin
python3 -m venv env
source env/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run quick CIFAR-10 test (1 epoch)
python train_cifar_args.py --dataset cifar10 --epochs 1 --batch_size 12
```

## 📊 Reproduce Main Results

### CIFAR-10 (Expected: ~96% accuracy)
```bash
# Train SparseSwin on CIFAR-10 for 100 epochs
python train_cifar_args.py --dataset cifar10 --epochs 100 --batch_size 12
```

### CIFAR-100 (Expected: ~81% accuracy)
```bash
# Train SparseSwin on CIFAR-100 for 72+ epochs
python train_cifar_args.py --dataset cifar100 --epochs 100 --batch_size 12
```

### Model Comparison (Swin vs SparseSwin)
```bash
# Train both models and compare (with W&B logging)
python train_swin_baseline.py      # Expected: ~98% accuracy
python train_sparseswin.py          # Expected: ~97% accuracy
```

## 🔍 Test Pre-trained Models

```bash
# Test on sample images (requires trained models)
python demo_inference.py

# Test on CIFAR test sets
python test_cifar10_images.py
python test_cifar100_images.py
```

## 📈 Monitor Training

- **Weights & Biases**: Visit your W&B dashboard for real-time training metrics
- **Console**: All scripts print training progress to terminal
- **Checkpoints**: Models automatically saved in `SavedModel/` and `checkpoints/`

## 🎯 Expected Timeline

| Task | Time | Result |
|------|------|---------|
| 1 epoch CIFAR-10 | ~5 minutes | ~93% accuracy |
| 100 epochs CIFAR-10 | ~6 hours | ~96% accuracy |
| 100 epochs CIFAR-100 | ~6 hours | ~81% accuracy |
| Model comparison | ~12 hours | Swin: ~98%, SparseSwin: ~97% |

## 🚨 Common Issues

**CUDA out of memory?**
```bash
# Reduce batch size
python train_cifar_args.py --dataset cifar10 --epochs 100 --batch_size 8
```

**Dataset download fails?**
- CIFAR datasets download automatically
- For COCO, manually download and extract to `./coco/`

**Missing wandb login?**
```bash
wandb login  # Enter your API key
```

## 📂 Quick Results Check

After training, check these files for results:
```bash
# Training logs
cat logs/training.log

# Saved models
ls SavedModel/cifar10/
ls SavedModel/cifar100/

# W&B dashboard
open https://wandb.ai/your-username/SparseSwin-CIFAR10-Comparison
```

## ✅ Verify Installation

```python
# Test basic imports
python -c "import torch, torchvision, wandb; print('Setup successful!')"
```

That's it! You should now be able to reproduce all the main experimental results. For detailed documentation, see the main [README.md](README.md). 