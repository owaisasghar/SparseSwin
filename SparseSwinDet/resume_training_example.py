#!/usr/bin/env python3
"""
Example script showing how to use checkpoint functionality with SparseSwin training.

This script demonstrates:
1. How to start training from scratch
2. How to resume training from a checkpoint
3. How to find the latest checkpoint
"""

import os
import glob
import argparse


def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint in the checkpoint directory"""
    if not os.path.exists(checkpoint_dir):
        return None
    
    # Look for latest_checkpoint.pth first
    latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
    if os.path.exists(latest_path):
        return latest_path
    
    # If no latest checkpoint, find the highest numbered checkpoint
    checkpoint_pattern = os.path.join(checkpoint_dir, "checkpoint_epoch_*.pth")
    checkpoints = glob.glob(checkpoint_pattern)
    
    if not checkpoints:
        return None
    
    # Sort by epoch number and return the latest
    checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
    return checkpoints[-1]


def main():
    parser = argparse.ArgumentParser("Resume training example")
    parser.add_argument("--checkpoint_dir", type=str, default="trained_models/checkpoints",
                        help="Directory containing checkpoints")
    parser.add_argument("--auto_resume", action="store_true",
                        help="Automatically resume from latest checkpoint if available")
    
    args = parser.parse_args()
    
    # Example training command
    base_cmd = [
        "python", "SparseSwinDet/train.py",
        "--sparseswin_type", "base",
        "--image_size", "512",
        "--batch_size", "4",
        "--lr", "1e-4",
        "--num_epochs", "300",
        "--data_path", "/home/uwais/a9/SparseSwin/coco",
        "--saved_path", "trained_models",
        "--log_path", "tensorboard_logs"
    ]
    
    if args.auto_resume:
        latest_checkpoint = find_latest_checkpoint(args.checkpoint_dir)
        if latest_checkpoint:
            print(f"Found latest checkpoint: {latest_checkpoint}")
            base_cmd.extend(["--resume", latest_checkpoint])
            print("Resuming training from checkpoint...")
        else:
            print("No checkpoint found. Starting training from scratch...")
    
    # Print the command that would be executed
    cmd_str = " ".join(base_cmd)
    print("\nCommand to execute:")
    print(cmd_str)
    print("\nTo actually run this command, copy and paste it into your terminal.")
    
    # Examples of manual resume commands
    print("\n" + "="*60)
    print("CHECKPOINT USAGE EXAMPLES:")
    print("="*60)
    print("\n1. Start training from scratch:")
    print("   python SparseSwinDet/train.py --sparseswin_type base --image_size 512 --batch_size 4 --lr 1e-4 --num_epochs 300 --data_path /home/uwais/a9/SparseSwin/coco --saved_path trained_models --log_path tensorboard_logs")
    
    print("\n2. Resume from latest checkpoint:")
    latest_checkpoint = find_latest_checkpoint(args.checkpoint_dir)
    if latest_checkpoint:
        print(f"   python SparseSwinDet/train.py --sparseswin_type base --image_size 512 --batch_size 4 --lr 1e-4 --num_epochs 300 --data_path /home/uwais/a9/SparseSwin/coco --saved_path trained_models --log_path tensorboard_logs --resume {latest_checkpoint}")
    else:
        print("   python SparseSwinDet/train.py --sparseswin_type base --image_size 512 --batch_size 4 --lr 1e-4 --num_epochs 300 --data_path /home/uwais/a9/SparseSwin/coco --saved_path trained_models --log_path tensorboard_logs --resume trained_models/checkpoints/latest_checkpoint.pth")
    
    print("\n3. Resume from specific epoch:")
    print("   python SparseSwinDet/train.py --sparseswin_type base --image_size 512 --batch_size 4 --lr 1e-4 --num_epochs 300 --data_path /home/uwais/a9/SparseSwin/coco --saved_path trained_models --log_path tensorboard_logs --resume trained_models/checkpoints/checkpoint_epoch_050.pth")
    
    print("\n4. Change checkpoint save interval (save every 5 epochs):")
    print("   python SparseSwinDet/train.py --sparseswin_type base --image_size 512 --batch_size 4 --lr 1e-4 --num_epochs 300 --data_path /home/uwais/a9/SparseSwin/coco --saved_path trained_models --log_path tensorboard_logs --save_interval 5")
    
    print("\nNOTE: Checkpoints will be saved to: trained_models/checkpoints/")
    print("      - checkpoint_epoch_XXX.pth: Specific epoch checkpoints")
    print("      - latest_checkpoint.pth: Always contains the most recent checkpoint")
    

if __name__ == "__main__":
    main() 