import torch
import torchvision.transforms as transforms 
from torchvision import datasets
import numpy as np 
from traintest import train_with_checkpoints
import build_model as build
import os
import wandb
import glob

# Set random seed for reproducibility
torch.random.manual_seed(1)

def save_checkpoint(epoch, model, optimizer, best_accuracy, checkpoint_dir, additional_info=None):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_accuracy': best_accuracy,
    }
    
    # Add any additional info
    if additional_info:
        checkpoint.update(additional_info)
    
    # Save with epoch number
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch:03d}.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Also save as latest checkpoint
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    torch.save(checkpoint, latest_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")

def load_latest_checkpoint(checkpoint_dir, model, optimizer):
    """Load the latest checkpoint if it exists"""
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    
    if os.path.exists(latest_path):
        print(f"Loading checkpoint from {latest_path}")
        checkpoint = torch.load(latest_path)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        best_accuracy = checkpoint['best_accuracy']
        
        print(f"Resuming training from epoch {start_epoch}")
        print(f"Previous best accuracy: {best_accuracy:.4f}")
        
        return start_epoch, best_accuracy, True
    else:
        print("No checkpoint found. Starting training from scratch.")
        return 0, 0.0, False

def main():
    # Create datasets directory if it doesn't exist
    os.makedirs('./datasets/torch_cifar10', exist_ok=True)
    
    # Dataset Configuration
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    data_transform = {
        'train': transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize(mean, std)
        ]), 
        'val': transforms.Compose([
            transforms.ToTensor(), 
            transforms.Resize((224, 224)),
            transforms.Normalize(mean, std)
        ])
    }

    # Load CIFAR-10 dataset
    print("Loading CIFAR-10 dataset...")
    train_dataset = datasets.CIFAR10(
        root='./datasets/torch_cifar10/', 
        train=True, 
        transform=data_transform['train'], 
        download=True)

    val_dataset = datasets.CIFAR10(
        root='./datasets/torch_cifar10/', 
        train=False, 
        transform=data_transform['val'], 
        download=True)

    # Create data loaders
    batch_size = 32
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4, 
        pin_memory=True)

    # Model configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # SparseSwin configuration
    swin_type = 'tiny'
    num_classes = 10  # CIFAR-10 has 10 classes
    ltoken_num = 49  # Number of latent tokens
    ltoken_dims = 256  # Dimension of each latent token
    num_heads = 16  # Number of attention heads
    lf = 2  # Number of transformer layers in the sparse block
    epochs = 100
    reg_type = 'l1'  # Regularization type
    reg_lambda = 1e-5  # Regularization lambda
    
    # Build the model
    print("Building SparseSwin model...")
    model = build.buildSparseSwin(
        image_resolution=224,
        swin_type=swin_type, 
        num_classes=num_classes, 
        ltoken_num=ltoken_num, 
        ltoken_dims=ltoken_dims, 
        num_heads=num_heads, 
        qkv_bias=True,
        lf=lf, 
        attn_drop_prob=0.0, 
        lin_drop_prob=0.0, 
        freeze_12=True,  # Freeze first 2 stages of Swin
        device=device
    )
    
    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Create checkpoint directory
    checkpoint_dir = f'./checkpoints/sparseswin_lf{lf}_ltoken{ltoken_num}'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Try to load checkpoint
    start_epoch, best_accuracy, resumed = load_latest_checkpoint(checkpoint_dir, model, optimizer)
    
    # Initialize Weights & Biases
    run_name = f"SparseSwin-{swin_type}-CIFAR10-lf{lf}-ltoken{ltoken_num}"
    if resumed:
        run_name += f"-resumed-epoch-{start_epoch}"
        
    run = wandb.init(
        project="SparseSwin-CIFAR10-Comparison",
        name=run_name,
        config={
            "model_type": "SparseSwin with Sparse Transformer Block",
            "architecture": f"SparseSwin-{swin_type}",
            "dataset": "CIFAR-10",
            "batch_size": batch_size,
            "learning_rate": 5e-5,
            "weight_decay": 0.01,
            "num_epochs": epochs,
            "optimizer": "AdamW",
            "swin_type": swin_type,
            "num_classes": num_classes,
            "ltoken_num": ltoken_num,
            "ltoken_dims": ltoken_dims,
            "num_heads": num_heads,
            "lf": lf,
            "reg_type": reg_type,
            "reg_lambda": reg_lambda,
            "freeze_12": True,
            "image_size": 224,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "resumed_from_epoch": start_epoch if resumed else None,
        },
        tags=["sparseswin", "sparse-transformer", "cifar10", "classification", f"lf-{lf}", f"ltoken-{ltoken_num}"] + (["resumed"] if resumed else [])
    )
    
    # Watch model for gradient tracking
    wandb.watch(model, log="all", log_freq=100)
    
    # Training configuration
    show_per = 10  # Show training progress every N batches
    
    # Create output directory
    os.makedirs('./SavedModel/cifar10', exist_ok=True)
    
    print("Starting training...")
    train_with_checkpoints(
        train_loader=train_loader,
        swin_type=swin_type,
        dataset='cifar10',
        epochs=epochs,
        model=model,
        lf=lf,
        token_num=ltoken_num,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        show_per=show_per,
        reg_type=reg_type,
        reg_lambda=reg_lambda,
        val_loader=val_loader,
        checkpoint_dir=checkpoint_dir,
        start_epoch=start_epoch,
        best_accuracy=best_accuracy
    )
    
    # Finish wandb run
    wandb.finish()
    
    print("Training complete!")

if __name__ == '__main__':
    main()
