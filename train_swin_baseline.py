import torch
import torchvision.transforms as transforms 
from torchvision import datasets
import numpy as np 
from traintest import train
from torchvision.models import swin_t, Swin_T_Weights
import torch.nn as nn
import wandb
import os
import glob

# Set random seed for reproducibility
torch.random.manual_seed(1)

def save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy, val_accuracy, val_loss, checkpoint_dir):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_accuracy': best_accuracy,
        'val_accuracy': val_accuracy,
        'val_loss': val_loss,
    }
    
    # Save with epoch number
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch:03d}.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Also save as latest checkpoint
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    torch.save(checkpoint, latest_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")

def load_latest_checkpoint(checkpoint_dir, model, optimizer, scheduler):
    """Load the latest checkpoint if it exists"""
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    
    if os.path.exists(latest_path):
        print(f"Loading checkpoint from {latest_path}")
        checkpoint = torch.load(latest_path)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        best_accuracy = checkpoint['best_accuracy']
        
        print(f"Resuming training from epoch {start_epoch}")
        print(f"Previous best accuracy: {best_accuracy:.2f}%")
        
        return start_epoch, best_accuracy, True
    else:
        print("No checkpoint found. Starting training from scratch.")
        return 0, 0.0, False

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

# Model definition
class SwinBaseline(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super(SwinBaseline, self).__init__()
        # Load pretrained Swin-Tiny
        self.backbone = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Replace the head for CIFAR-10
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)

if __name__ == '__main__':
    # Training configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    model = SwinBaseline(num_classes=10, pretrained=True).to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    num_epochs = 100
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Create checkpoint directory
    checkpoint_dir = './checkpoints/swin_baseline'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Try to load checkpoint
    start_epoch, best_accuracy, resumed = load_latest_checkpoint(checkpoint_dir, model, optimizer, scheduler)
    
    # Initialize Weights & Biases
    run_name = "Swin-Baseline-CIFAR10"
    if resumed:
        run_name += f"-resumed-epoch-{start_epoch}"
    
    run = wandb.init(
        project="SparseSwin-CIFAR10-Comparison",
        name=run_name,
        config={
            "model_type": "Swin Transformer Baseline",
            "architecture": "Swin-Tiny",
            "dataset": "CIFAR-10",
            "batch_size": batch_size,
            "learning_rate": 5e-5,
            "weight_decay": 0.01,
            "num_epochs": num_epochs,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "pretrained": True,
            "image_size": 224,
            "num_classes": 10,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "resumed_from_epoch": start_epoch if resumed else None,
        },
        tags=["baseline", "swin-transformer", "cifar10", "classification"] + (["resumed"] if resumed else [])
    )
    
    # Watch model for gradient tracking
    wandb.watch(model, log="all", log_freq=100)
    
    # Training loop
    print("Starting training...")
    for epoch in range(start_epoch, num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        batch_losses = []
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Statistics
            batch_loss = loss.item()
            running_loss += batch_loss
            batch_losses.append(batch_loss)
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Log batch-level metrics to wandb
            step = epoch * len(train_loader) + i
            wandb.log({
                "train/batch_loss": batch_loss,
                "train/batch_accuracy": 100. * predicted.eq(labels).sum().item() / labels.size(0),
                "train/learning_rate": optimizer.param_groups[0]['lr'],
                "epoch": epoch,
                "step": step
            }, step=step)
            
            if (i + 1) % 10 == 0 or (i + 1) == len(train_loader):
                current_acc = 100.*correct/total
                print(f"\rEpoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], "
                      f"Loss: {running_loss/(i+1):.4f}, Acc: {current_acc:.2f}%", end='', flush=True)
        
        # Print final newline after step updates for this epoch
        print()  # Move to next line after the updating step line
        
        # Calculate epoch-level training metrics
        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = 100. * correct / total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        # Calculate validation metrics
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100. * val_correct / val_total
        
        # Log epoch-level metrics to wandb (use same step as last batch)
        final_step = epoch * len(train_loader) + len(train_loader) - 1
        wandb.log({
            "train/epoch_loss": epoch_train_loss,
            "train/epoch_accuracy": epoch_train_acc,
            "val/epoch_loss": epoch_val_loss,
            "val/epoch_accuracy": epoch_val_acc,
            "learning_rate": optimizer.param_groups[0]['lr'],
            "epoch": epoch + 1
        }, step=final_step)
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train - Loss: {epoch_train_loss:.4f}, Accuracy: {epoch_train_acc:.2f}%")
        print(f"  Val   - Loss: {epoch_val_loss:.4f}, Accuracy: {epoch_val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save checkpoint after each epoch
        save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy, epoch_val_acc, epoch_val_loss, checkpoint_dir)
        
        # Save best model
        if epoch_val_acc > best_accuracy:
            print(f"New best model! Accuracy: {epoch_val_acc:.2f}% (previous: {best_accuracy:.2f}%)")
            
            # Create directory if it doesn't exist
            os.makedirs('./SavedModel/cifar10', exist_ok=True)
            
            # Save model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': epoch_val_acc,
                'val_loss': epoch_val_loss,
            }, './SavedModel/cifar10/swin_baseline_best.pth')
            
            # Log best model to wandb
            wandb.log({
                "best_val_accuracy": epoch_val_acc,
                "best_val_loss": epoch_val_loss,
                "best_epoch": epoch + 1
            })
            
            best_accuracy = epoch_val_acc
        
        # Update learning rate
        scheduler.step()
        
        print("-" * 60)
    
    print(f"Training complete. Best validation accuracy: {best_accuracy:.2f}%")
    
    # Log final summary
    wandb.log({
        "final/best_accuracy": best_accuracy,
        "final/total_epochs": num_epochs
    })
    
    # Finish wandb run
    wandb.finish()
