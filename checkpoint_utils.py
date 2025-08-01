#!/usr/bin/env python3
"""
Checkpoint Utilities for SparseSwin Training

This script provides utilities to manage training checkpoints for both
Swin baseline and SparseSwin models.
"""

import os
import torch
import glob
import argparse
from datetime import datetime

def list_checkpoints(checkpoint_dir):
    """List all checkpoints in a directory"""
    if not os.path.exists(checkpoint_dir):
        print(f"Checkpoint directory not found: {checkpoint_dir}")
        return []
    
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.pth"))
    checkpoints.sort()
    
    print(f"\nCheckpoints in {checkpoint_dir}:")
    print("-" * 50)
    
    if not checkpoints:
        print("No checkpoints found.")
        return []
    
    for i, checkpoint_path in enumerate(checkpoints):
        # Load checkpoint to get info
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_accuracy', 'N/A')
        
        # Get file size and modification time
        stat = os.stat(checkpoint_path)
        size_mb = stat.st_size / (1024 * 1024)
        mod_time = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
        
        print(f"{i+1:2d}. Epoch {epoch:3d} | Best Acc: {best_acc:6.4f} | Size: {size_mb:5.1f}MB | {mod_time}")
    
    return checkpoints

def clean_old_checkpoints(checkpoint_dir, keep_last_n=5):
    """Keep only the last N checkpoints to save disk space"""
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.pth"))
    checkpoints.sort()
    
    if len(checkpoints) <= keep_last_n:
        print(f"Only {len(checkpoints)} checkpoints found. Nothing to clean.")
        return
    
    to_delete = checkpoints[:-keep_last_n]
    
    print(f"Cleaning old checkpoints (keeping last {keep_last_n}):")
    for checkpoint_path in to_delete:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        epoch = checkpoint['epoch']
        print(f"  Deleting epoch {epoch}: {os.path.basename(checkpoint_path)}")
        os.remove(checkpoint_path)
    
    print(f"Cleaned {len(to_delete)} old checkpoints.")

def resume_info(checkpoint_dir):
    """Show information about resuming training"""
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    
    if not os.path.exists(latest_path):
        print(f"No 'latest_checkpoint.pth' found in {checkpoint_dir}")
        return
    
    checkpoint = torch.load(latest_path, map_location='cpu')
    epoch = checkpoint['epoch']
    best_acc = checkpoint.get('best_accuracy', 'N/A')
    
    print(f"\nResume Info for {checkpoint_dir}:")
    print("-" * 50)
    print(f"Last completed epoch: {epoch}")
    print(f"Best accuracy so far: {best_acc:.4f}")
    print(f"Training will resume from epoch: {epoch + 1}")
    
    # Check if training history is available
    if 'train_hist' in checkpoint:
        hist_len = len(checkpoint['train_hist'])
        print(f"Training history available: {hist_len} epochs")

def main():
    parser = argparse.ArgumentParser(description='Checkpoint Management Utilities')
    parser.add_argument('command', choices=['list', 'clean', 'info'], 
                       help='Command to execute')
    parser.add_argument('--checkpoint-dir', '-d', required=True,
                       help='Path to checkpoint directory')
    parser.add_argument('--keep', '-k', type=int, default=5,
                       help='Number of checkpoints to keep when cleaning (default: 5)')
    
    args = parser.parse_args()
    
    if args.command == 'list':
        list_checkpoints(args.checkpoint_dir)
    elif args.command == 'clean':
        clean_old_checkpoints(args.checkpoint_dir, args.keep)
    elif args.command == 'info':
        resume_info(args.checkpoint_dir)

if __name__ == '__main__':
    main() 