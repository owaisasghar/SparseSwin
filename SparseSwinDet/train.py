import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset import CocoDataset, Resizer, Normalizer, Augmenter, collater
from src.model import SparseSwinDet 
from tensorboardX import SummaryWriter
import shutil
import numpy as np
from tqdm.autonotebook import tqdm
import wandb
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import random


def get_args():
    parser = argparse.ArgumentParser("SparseSwin: Swin transformer with sparse transformer block")
    parser.add_argument("--sparseswin_type", type=str, help="SparseSwin Type: tiny, small, or base")
    parser.add_argument("--image_size", type=int, default=512, help="The common width and height for all images")
    parser.add_argument("--batch_size", type=int, default=8, help="The number of images per batch")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument('--alpha', type=float, default=0.25)
    parser.add_argument('--gamma', type=float, default=1.5)
    parser.add_argument("--num_epochs", type=int, default=500)
    parser.add_argument("--test_interval", type=int, default=1, help="Number of epoches between testing phases")
    parser.add_argument("--es_min_delta", type=float, default=0.0,
                        help="Early stopping's parameter: minimum change loss to qualify as an improvement")
    parser.add_argument("--es_patience", type=int, default=0,
                        help="Early stopping's parameter: number of epochs with no improvement after which training will be stopped. Set to 0 to disable this technique.")
    parser.add_argument("--data_path", type=str, default="data/", help="the root folder of dataset")
    parser.add_argument("--log_path", type=str, default="tensorboard/signatrix_sparseswin_coco")
    parser.add_argument("--saved_path", type=str, default="trained_models")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--save_interval", type=int, default=1, help="Save checkpoint every N epochs")

    args = parser.parse_args()
    return args


def log_sample_images(model, data_loader, device, num_samples=8, epoch=0, split="train"):
    """Log sample images with predictions to WandB"""
    model.eval()
    images_logged = 0
    wandb_images = []
    
    # COCO class names for visualization
    coco_class_names = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
        'hair drier', 'toothbrush'
    ]
    
    with torch.no_grad():
        for batch_idx, data in enumerate(data_loader):
            if images_logged >= num_samples:
                break
                
            # Get batch - process one image at a time for inference
            imgs = data['img'].to(device).float()
            
            # Process each image in the batch
            for img_idx in range(min(imgs.shape[0], num_samples - images_logged)):
                if images_logged >= num_samples:
                    break
                
                # Get single image for inference
                single_img = imgs[img_idx:img_idx+1]  # Keep batch dimension
                
                # Get predictions - model returns [nms_scores, nms_class, transformed_anchors]
                try:
                    predictions = model(single_img)
                    nms_scores, nms_class, nms_boxes = predictions
                except Exception as e:
                    print(f"Error during inference: {e}")
                    continue
                    
                # Convert tensor to numpy array for visualization
                img_np = single_img[0].cpu().numpy().transpose(1, 2, 0)
                
                # Denormalize image (assuming ImageNet normalization)
                img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                
                # Create visualization
                fig, axes = plt.subplots(1, 2, figsize=(15, 7))
                
                # Original image
                axes[0].imshow(img_np)
                axes[0].set_title(f"Original Image - {split}")
                axes[0].axis('off')
                
                # Image with predictions
                pred_img = img_np.copy()
                
                # Draw predictions if any exist
                if len(nms_scores) > 0:
                    for i in range(len(nms_scores)):
                        score = float(nms_scores[i])
                        class_id = int(nms_class[i])
                        box = nms_boxes[i]
                        
                        if score > 0.3:  # confidence threshold
                            x1, y1, x2, y2 = box.cpu().numpy()
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                            
                            # Draw bounding box
                            cv2.rectangle(pred_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            
                            # Get class name
                            class_name = coco_class_names[class_id] if class_id < len(coco_class_names) else f"class_{class_id}"
                            
                            # Draw label
                            label = f"{class_name}: {score:.2f}"
                            cv2.putText(pred_img, label, (x1, y1-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                axes[1].imshow(pred_img)
                axes[1].set_title(f"Predictions - {split} (detections: {len(nms_scores)})")
                axes[1].axis('off')
                
                plt.tight_layout()
                
                # Log to WandB
                wandb_images.append(wandb.Image(fig, caption=f"{split}_epoch_{epoch}_sample_{images_logged}"))
                
                plt.close(fig)
                images_logged += 1
                
            if images_logged >= num_samples:
                break
    
    # Log all images at once
    if wandb_images:
        wandb.log({f"{split}_samples": wandb_images}, step=epoch)


def save_checkpoint(model, optimizer, scheduler, epoch, best_loss, best_epoch, opt, filepath):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_loss': best_loss,
        'best_epoch': best_epoch,
        'opt': opt
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(filepath, model, optimizer, scheduler, device):
    """Load training checkpoint"""
    print(f"Loading checkpoint: {filepath}")
    checkpoint = torch.load(filepath, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint['epoch']
    best_loss = checkpoint['best_loss']
    best_epoch = checkpoint['best_epoch']
    
    print(f"Checkpoint loaded: resuming from epoch {epoch + 1}, best loss: {best_loss:.5f}")
    return epoch, best_loss, best_epoch


def train(opt):
    num_gpus = 1
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        torch.cuda.manual_seed(123)
    else:
        torch.manual_seed(123)

    training_params = {
        "batch_size": opt.batch_size * num_gpus,
        "shuffle": True,
        "drop_last": True,
        "collate_fn": collater,
        "num_workers": 2
    }

    test_params = {
        "batch_size": opt.batch_size,
        "shuffle": False,
        "drop_last": False,
        "collate_fn": collater,
        "num_workers": 2
    }

    training_set = CocoDataset(
        root_dir=opt.data_path, 
        set="train2017",
        transform=transforms.Compose([
            Normalizer(), 
            Augmenter(), 
            Resizer(common_size=opt.image_size)
        ])
    )
    training_generator = DataLoader(training_set, **training_params)

    test_set = CocoDataset(
        root_dir=opt.data_path, 
        set="val2017",
        transform=transforms.Compose([
            Normalizer(), 
            Resizer(common_size=opt.image_size)
        ])
    )
    test_generator = DataLoader(test_set, **test_params)
    
    device = torch.device('cuda')
    model = SparseSwinDet(
                sparseswin_type=opt.sparseswin_type, 
                num_classes=training_set.num_classes(), 
                input_resolution=opt.image_size, 
                device=device
            ).to(device)


    if os.path.isdir(opt.log_path):
        shutil.rmtree(opt.log_path)
    os.makedirs(opt.log_path)

    if not os.path.isdir(opt.saved_path):
        os.makedirs(opt.saved_path)

    # Create checkpoints directory
    checkpoint_dir = os.path.join(opt.saved_path, "checkpoints")
    if not os.path.isdir(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    writer = SummaryWriter(opt.log_path)
    if torch.cuda.is_available():
        model = model.cuda()
        # model = nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    best_loss = 1e5
    best_epoch = 0
    start_epoch = 0
    
    # Load checkpoint if resume is specified
    if opt.resume:
        start_epoch, best_loss, best_epoch = load_checkpoint(
            opt.resume, model, optimizer, scheduler, device
        )
        start_epoch += 1  # Start from next epoch
    
    model.train()

    num_iter_per_epoch = len(training_generator)
    
    # Print training configuration
    print("=" * 60)
    print("Training Configuration:")
    print(f"Model: SparseSwin-{opt.sparseswin_type}")
    print(f"Image size: {opt.image_size}")
    print(f"Batch size: {opt.batch_size}")
    print(f"Learning rate: {opt.lr}")
    print(f"Total epochs: {opt.num_epochs}")
    print(f"Start epoch: {start_epoch}")
    print(f"Best loss so far: {best_loss:.5f}")
    print(f"Checkpoint save interval: {opt.save_interval}")
    if opt.resume:
        print(f"Resuming from checkpoint: {opt.resume}")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    print("=" * 60)
    
    # Enhanced WandB initialization
    run_name = f"SparseSwin-{opt.sparseswin_type}-{opt.image_size}px-lr{opt.lr}"
    if opt.resume:
        run_name += f"-resumed-epoch{start_epoch}"
    
    run = wandb.init(
        project="SparseSwin-Detection-COCO",
        name=run_name,
        config={
            "model_type": "SparseSwin Detection",
            "sparseswin_type": opt.sparseswin_type,
            "image_size": opt.image_size,
            "batch_size": opt.batch_size,
            "learning_rate": opt.lr,
            "num_epochs": opt.num_epochs,
            "alpha": opt.alpha,
            "gamma": opt.gamma,
            "optimizer": "Adam",
            "scheduler": "ReduceLROnPlateau",
            "dataset": "COCO",
            "num_classes": training_set.num_classes(),
            "train_samples": len(training_set),
            "val_samples": len(test_set),
            "num_gpus": num_gpus,
            "resumed_from": opt.resume if opt.resume else None,
            "start_epoch": start_epoch,
            "save_interval": opt.save_interval,
        },
        tags=["object-detection", "sparse-swin", "coco", opt.sparseswin_type]
    )
    
    # Watch model for gradient tracking
    wandb.watch(model, log="all", log_freq=100)
    
    for epoch in range(start_epoch, opt.num_epochs):
        model.train()
        # if torch.cuda.is_available():
        #     model.module.freeze_bn()
        # else:
        #     model.freeze_bn()
        epoch_loss = []
        epoch_cls_loss = []
        epoch_reg_loss = []
        progress_bar = tqdm(training_generator)
        
        for iter, data in enumerate(progress_bar):
            # try:
            optimizer.zero_grad()
            if torch.cuda.is_available():
                cls_loss, reg_loss = model([data['img'].cuda().float(), data['annot'].cuda()])
            else:
                cls_loss, reg_loss = model([data['img'].float(), data['annot']])

            cls_loss = cls_loss.mean()
            reg_loss = reg_loss.mean()

            loss = cls_loss + reg_loss
            if loss == 0:
                continue
            loss.backward()
            
            # Calculate gradient norm
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            
            optimizer.step()
            epoch_loss.append(float(loss))
            epoch_cls_loss.append(float(cls_loss))
            epoch_reg_loss.append(float(reg_loss))
            
            total_loss = np.mean(epoch_loss)

            progress_bar.set_description(
                'Epoch: {}/{}. Iteration: {}/{}. Cls loss: {:.5f}. Reg loss: {:.5f}. Batch loss: {:.5f} Total loss: {:.5f}'.format(
                    epoch + 1, opt.num_epochs, iter + 1, num_iter_per_epoch, cls_loss, reg_loss, loss,
                    total_loss))
            writer.add_scalar('Train/Total_loss', total_loss, epoch * num_iter_per_epoch + iter)
            writer.add_scalar('Train/Regression_loss', reg_loss, epoch * num_iter_per_epoch + iter)
            writer.add_scalar('Train/Classfication_loss (focal loss)', cls_loss, epoch * num_iter_per_epoch + iter)

            # Enhanced WandB logging
            step = epoch * num_iter_per_epoch + iter
            wandb.log({
                "train/total_loss": total_loss,
                "train/cls_loss": float(cls_loss),
                "train/reg_loss": float(reg_loss),
                "train/batch_loss": float(loss),
                "train/gradient_norm": float(grad_norm),
                "train/learning_rate": optimizer.param_groups[0]['lr'],
                "epoch": epoch,
                "step": step
            }, step=step)

            # except Exception as e:
            #     print(e)
            #     continue
        
        # Log epoch summary
        epoch_train_loss = np.mean(epoch_loss)
        epoch_train_cls = np.mean(epoch_cls_loss)
        epoch_train_reg = np.mean(epoch_reg_loss)
        
        scheduler.step(epoch_train_loss)

        if epoch % opt.test_interval == 0:
            model.eval()
            loss_regression_ls = []
            loss_classification_ls = []
            for iter, data in enumerate(test_generator):
                with torch.no_grad():
                    if torch.cuda.is_available():
                        cls_loss, reg_loss = model([data['img'].cuda().float(), data['annot'].cuda()])
                    else:
                        cls_loss, reg_loss = model([data['img'].float(), data['annot']])

                    cls_loss = cls_loss.mean()
                    reg_loss = reg_loss.mean()

                    loss_classification_ls.append(float(cls_loss))
                    loss_regression_ls.append(float(reg_loss))

            val_cls_loss = np.mean(loss_classification_ls)
            val_reg_loss = np.mean(loss_regression_ls)
            val_total_loss = val_cls_loss + val_reg_loss

            print(
                'Epoch: {}/{}. Classification loss: {:1.5f}. Regression loss: {:1.5f}. Total loss: {:1.5f}'.format(
                    epoch + 1, opt.num_epochs, val_cls_loss, val_reg_loss, val_total_loss))
            
            writer.add_scalar('Test/Total_loss', val_total_loss, epoch)
            writer.add_scalar('Test/Regression_loss', val_reg_loss, epoch)
            writer.add_scalar('Test/Classfication_loss (focal loss)', val_cls_loss, epoch)

            # Enhanced WandB validation logging
            wandb.log({
                "val/total_loss": val_total_loss,
                "val/cls_loss": val_cls_loss,
                "val/reg_loss": val_reg_loss,
                "train/epoch_total_loss": epoch_train_loss,
                "train/epoch_cls_loss": epoch_train_cls,
                "train/epoch_reg_loss": epoch_train_reg,
                "epoch": epoch
            }, step=epoch)
            
            # Log sample images every 10 epochs or at the first epoch
            if epoch % 10 == 0 or epoch == 0:
                try:
                    log_sample_images(model, training_generator, device, num_samples=4, epoch=epoch, split="train")
                    log_sample_images(model, test_generator, device, num_samples=4, epoch=epoch, split="val")
                except Exception as e:
                    print(f"Error logging sample images: {e}")

            if val_total_loss + opt.es_min_delta < best_loss:
                best_loss = val_total_loss
                best_epoch = epoch
                
                # Save model
                model_path = os.path.join(opt.saved_path, "signatrix_sparseswin_coco.pth")
                torch.save(model, model_path)
                
                # Log best model as artifact
                artifact = wandb.Artifact(
                    name=f"sparseswin-{opt.sparseswin_type}-best-model", 
                    type="model",
                    description=f"Best SparseSwin {opt.sparseswin_type} model on COCO dataset"
                )
                artifact.add_file(model_path)
                run.log_artifact(artifact)
                
                # Log best metrics
                wandb.log({
                    "best/val_loss": best_loss,
                    "best/epoch": best_epoch
                }, step=epoch)

            # Save checkpoint after each epoch (or based on save_interval)
            if epoch % opt.save_interval == 0 or epoch == opt.num_epochs - 1:
                checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch:03d}.pth")
                save_checkpoint(model, optimizer, scheduler, epoch, best_loss, best_epoch, opt, checkpoint_path)
                
                # Also save latest checkpoint
                latest_checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
                save_checkpoint(model, optimizer, scheduler, epoch, best_loss, best_epoch, opt, latest_checkpoint_path)

#                 dummy_input = torch.rand(opt.batch_size, 3, opt.image_size, opt.image_size)
#                 if torch.cuda.is_available():
#                     dummy_input = dummy_input.cuda()
#                 if isinstance(model, nn.DataParallel):
#                     model.module.backbone_net.model.set_swish(memory_efficient=False)

#                     torch.onnx.export(model.module, dummy_input,
#                                         os.path.join(opt.saved_path, "signatrix_efficientdet_coco.onnx"),
#                                         verbose=False)
#                     model.module.backbone_net.model.set_swish(memory_efficient=True)
#                 else:
#                     model.backbone_net.model.set_swish(memory_efficient=False)

#                     torch.onnx.export(model, dummy_input,
#                                         os.path.join(opt.saved_path, "signatrix_efficientdet_coco.onnx"),
#                                         verbose=False)
#                     model.backbone_net.model.set_swish(memory_efficient=True)

            # Early stopping
            if epoch - best_epoch > opt.es_patience > 0:
                print("Stop training at epoch {}. The lowest loss achieved is {}".format(epoch, val_total_loss))
                break
    
    # Final logging
    wandb.log({
        "training/final_epoch": epoch,
        "training/best_epoch": best_epoch,
        "training/best_val_loss": best_loss
    })
    
    writer.close()
    wandb.finish()


if __name__ == "__main__":
    opt = get_args()
    train(opt)
