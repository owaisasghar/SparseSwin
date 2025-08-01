#!/bin/bash

# SparseSwin Setup Script
# This script sets up the environment for running SparseSwin experiments

set -e  # Exit on any error

echo "🚀 Setting up SparseSwin environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Error: Python 3.8+ is required. Found: $python_version"
    exit 1
fi

echo "✅ Python version: $python_version"

# Create virtual environment
echo "📦 Creating virtual environment..."
if [ ! -d "env" ]; then
    python3 -m venv env
else
    echo "Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source env/bin/activate

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📥 Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    echo "❌ requirements.txt not found!"
    exit 1
fi

# Check CUDA availability
echo "🔍 Checking CUDA availability..."
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p datasets/torch_cifar10
mkdir -p datasets/torch_cifar100
mkdir -p SavedModel/cifar10
mkdir -p SavedModel/cifar100
mkdir -p checkpoints
mkdir -p logs

# Test basic imports
echo "🧪 Testing basic imports..."
python3 -c "
import torch
import torchvision
import numpy as np
import matplotlib.pyplot as plt
print('✅ All basic imports successful!')
"

# Optional: Test wandb
echo "🔍 Checking Weights & Biases setup..."
if python3 -c "import wandb" 2>/dev/null; then
    echo "✅ wandb is installed"
    echo "💡 Don't forget to run 'wandb login' to set up your API key"
else
    echo "⚠️ wandb import failed (this is okay if you installed without optional dependencies)"
fi

echo ""
echo "🎉 Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate the environment: source env/bin/activate"
echo "2. (Optional) Login to wandb: wandb login"
echo "3. Run a quick test: python train_cifar_args.py --dataset cifar10 --epochs 1 --batch_size 8"
echo ""
echo "📚 See README.md for detailed usage instructions"
echo "🚀 See QUICK_START.md for quick reproduction guide" 