# SparseSwin Training Checkpoint Functionality

This document explains how to use the checkpoint functionality added to the SparseSwin training script.

## Features

The training script now includes robust checkpoint functionality that allows you to:

1. **Save model state after each epoch** (or at specified intervals)
2. **Resume training** from any saved checkpoint
3. **Automatically handle interruptions** and resume seamlessly
4. **Track training progress** across multiple sessions

## What is Saved in Checkpoints

Each checkpoint contains:
- Model state (weights and biases)
- Optimizer state (momentum, learning rate schedule, etc.)
- Scheduler state (learning rate scheduling info)
- Current epoch number
- Best validation loss achieved so far
- Best epoch number
- Training configuration

## New Command Line Arguments

- `--resume <checkpoint_path>`: Resume training from a specific checkpoint
- `--save_interval <N>`: Save checkpoint every N epochs (default: 1)

## Usage Examples

### 1. Start Training from Scratch
```bash
python SparseSwinDet/train.py \
    --sparseswin_type base \
    --image_size 512 \
    --batch_size 4 \
    --lr 1e-4 \
    --num_epochs 300 \
    --data_path /home/uwais/a9/SparseSwin/coco \
    --saved_path trained_models \
    --log_path tensorboard_logs
```

### 2. Resume from Latest Checkpoint
```bash
python SparseSwinDet/train.py \
    --sparseswin_type base \
    --image_size 512 \
    --batch_size 4 \
    --lr 1e-4 \
    --num_epochs 300 \
    --data_path /home/uwais/a9/SparseSwin/coco \
    --saved_path trained_models \
    --log_path tensorboard_logs \
    --resume trained_models/checkpoints/latest_checkpoint.pth
```

### 3. Resume from Specific Epoch
```bash
python SparseSwinDet/train.py \
    --sparseswin_type base \
    --image_size 512 \
    --batch_size 4 \
    --lr 1e-4 \
    --num_epochs 300 \
    --data_path /home/uwais/a9/SparseSwin/coco \
    --saved_path trained_models \
    --log_path tensorboard_logs \
    --resume trained_models/checkpoints/checkpoint_epoch_050.pth
```

### 4. Save Checkpoints Less Frequently (every 5 epochs)
```bash
python SparseSwinDet/train.py \
    --sparseswin_type base \
    --image_size 512 \
    --batch_size 4 \
    --lr 1e-4 \
    --num_epochs 300 \
    --data_path /home/uwais/a9/SparseSwin/coco \
    --saved_path trained_models \
    --log_path tensorboard_logs \
    --save_interval 5
```

## Checkpoint File Structure

Checkpoints are saved in the following structure:
```
trained_models/
├── checkpoints/
│   ├── latest_checkpoint.pth          # Always the most recent checkpoint
│   ├── checkpoint_epoch_000.pth       # Specific epoch checkpoints
│   ├── checkpoint_epoch_001.pth
│   ├── checkpoint_epoch_002.pth
│   └── ...
└── signatrix_sparseswin_coco.pth      # Best model (unchanged)
```

## Helper Script

Use the `resume_training_example.py` script to help manage checkpoints:

```bash
# Show usage examples
python SparseSwinDet/resume_training_example.py

# Automatically find and resume from latest checkpoint
python SparseSwinDet/resume_training_example.py --auto_resume
```

## Important Notes

1. **Automatic Recovery**: If your training is interrupted (power outage, system crash, etc.), you can simply resume from the latest checkpoint without losing progress.

2. **WandB Integration**: When resuming, the run name will include "resumed-epoch{N}" to indicate it was resumed from a checkpoint.

3. **Best Model**: The best model is still saved separately as before (when validation loss improves).

4. **Disk Space**: Checkpoints can be large. Consider using `--save_interval` > 1 for longer training runs to save disk space.

5. **Compatibility**: Make sure to use the same model configuration when resuming (sparseswin_type, image_size, etc.).

## Troubleshooting

**Problem**: "FileNotFoundError" when resuming
- **Solution**: Make sure the checkpoint path is correct and the file exists

**Problem**: "RuntimeError: Error(s) in loading state_dict"
- **Solution**: Ensure you're using the same model configuration as when the checkpoint was saved

**Problem**: Training starts from epoch 0 even with --resume
- **Solution**: Check that the checkpoint file is valid and not corrupted

## Example Recovery Scenario

1. Start training:
   ```bash
   python SparseSwinDet/train.py --sparseswin_type base --num_epochs 300 ...
   ```

2. Training stops unexpectedly at epoch 47

3. Resume training:
   ```bash
   python SparseSwinDet/train.py --sparseswin_type base --num_epochs 300 ... --resume trained_models/checkpoints/latest_checkpoint.pth
   ```

4. Training continues from epoch 48, preserving all optimizer state and progress! 