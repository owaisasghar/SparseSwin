import torch
import os 
import numpy as np 
import pandas as pd
import wandb

def save_checkpoint(epoch, model, optimizer, best_accuracy, checkpoint_dir, train_hist=None):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_accuracy': best_accuracy,
    }
    
    if train_hist is not None:
        checkpoint['train_hist'] = train_hist
    
    # Save with epoch number
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch:03d}.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Also save as latest checkpoint
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    torch.save(checkpoint, latest_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")

def train_with_checkpoints(train_loader, swin_type, dataset, epochs, model, lf, token_num,
                optimizer, criterion, device, show_per,  
                reg_type=None, reg_lambda=0., val_loader=None,
                checkpoint_dir=None, start_epoch=0, best_accuracy=0.0):
    """Training function with checkpoint support"""
    model.train()
    total_batch = train_loader.__len__()
    train_test_hist = []
    
    # Load existing history if resuming
    if start_epoch > 0 and checkpoint_dir:
        latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
        if os.path.exists(latest_path):
            checkpoint = torch.load(latest_path)
            if 'train_hist' in checkpoint:
                train_test_hist = checkpoint['train_hist']
                print(f"Loaded training history with {len(train_test_hist)} epochs")
    
    specific_dir = f'./SavedModel/{dataset}/SparseSwin_reg_{reg_type}_lbd_{reg_lambda}_lf_{lf}_{token_num}'
    if not os.path.exists(specific_dir):
        os.makedirs(specific_dir, exist_ok=True)
    
    print(f"[TRAIN] Total : {total_batch} | type : {swin_type} | Regularization : {reg_type} with lamda : {reg_lambda}")
    print(f"Starting from epoch {start_epoch + 1} (best accuracy so far: {best_accuracy:.4f})")
    
    for epoch in range(start_epoch, epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        running_loss, n_correct, n_sample = 0.0, 0.0, 0.0
        batch_losses = []
        reg_losses = []

        for i, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            if swin_type.lower() == "swin_transformer_tiny" or swin_type.lower() == "swin_transformer_small" or swin_type.lower() == "swin_transformer_base":
                outputs = model(inputs)
                attn_weights = []  # No attention weights for baseline models
            else:
                outputs, attn_weights, _ = model(inputs)
            
            reg = 0
            if reg_type == 'l1':                
                for attn_w in attn_weights: 
                    reg += torch.sum(torch.abs(attn_w))
                    
            elif reg_type == 'l2':
                for attn_w in attn_weights: 
                    reg += torch.sum(attn_w**2)
                        
            reg = reg_lambda * reg
            reg_losses.append(reg.item() if reg != 0 else 0.0)
            
            base_loss = criterion(outputs, labels)
            loss = base_loss + reg
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batch_losses.append(loss.item())

            with torch.no_grad(): 
                n_correct_per_batch = torch.sum(torch.argmax(outputs, dim=1) == labels)
                n_correct += n_correct_per_batch
                n_sample += labels.shape[0]
                acc = n_correct / n_sample
                
                # Log batch-level metrics to wandb
                step = epoch * total_batch + i
                batch_acc = n_correct_per_batch.float() / labels.shape[0]
                
                wandb.log({
                    "train/batch_loss": loss.item(),
                    "train/batch_base_loss": base_loss.item(),
                    "train/batch_reg_loss": reg.item() if reg != 0 else 0.0,
                    "train/batch_accuracy": batch_acc.item(),
                    "epoch": epoch,
                    "step": step
                }, step=step)

            if ((i + 1) % show_per == 0) or ((i + 1) == total_batch):
                print(f'\r  [{i + 1}/{total_batch}] Loss: {(running_loss / (i + 1)):.4f} Acc : {acc:.4f}', end='', flush=True)

        # Print final newline after step updates for this epoch
        print()  # Move to next line after the updating step line
        
        # Calculate epoch-level training metrics
        epoch_train_loss = running_loss / total_batch
        epoch_train_acc = n_correct / n_sample
        
        print(f'Loss: {epoch_train_loss:.4f} Acc : {epoch_train_acc:.4f}')
        
        # Validation phase
        if val_loader is not None:
            test_loss, test_acc = test(val_loader, swin_type=swin_type, model=model, criterion=criterion, device=device)
        else:
            test_loss, test_acc = 0.0, 0.0
        
        train_loss, train_acc = epoch_train_loss, epoch_train_acc

        test_loss, train_loss = round(test_loss, 4), round(train_loss, 4)
        train_test_hist.append([train_loss, round(train_acc.item(), 4), test_loss, round(test_acc.item(), 4)])
        
        # Log epoch-level metrics to wandb (use same step as last batch)
        final_step = epoch * total_batch + total_batch - 1
        wandb.log({
            "train/epoch_loss": train_loss,
            "train/epoch_accuracy": train_acc.item(),
            "train/epoch_reg_loss": np.mean(reg_losses) if reg_losses else 0.0,
            "val/epoch_loss": test_loss,
            "val/epoch_accuracy": test_acc.item() if val_loader is not None else 0.0,
            "epoch": epoch + 1
        }, step=final_step)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        if val_loader is not None:
            print(f"  Val   - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
        
        # Save checkpoint after each epoch
        if checkpoint_dir:
            save_checkpoint(epoch, model, optimizer, best_accuracy, checkpoint_dir, train_test_hist)
        
        # Save best model
        if val_loader is not None and test_acc >= best_accuracy:
            best_accuracy = test_acc
            torch.save(model.state_dict(), f'{specific_dir}/model_{epoch+1}.pt')
            
            # Log best model metrics to wandb
            wandb.log({
                "best_val_accuracy": test_acc.item(),
                "best_val_loss": test_loss,
                "best_epoch": epoch + 1
            })
            
            print(f"New best model! Accuracy: {test_acc:.4f} (epoch {epoch+1})")
        elif val_loader is None:
            # Save model if no validation set
            torch.save(model.state_dict(), f'{specific_dir}/model_{epoch+1}.pt')
        
        print("-" * 60)
    
    train_test_hist = np.array(train_test_hist)
    df = pd.DataFrame()
    df['train_loss'] = train_test_hist[:, 0]
    df['train_acc'] = train_test_hist[:, 1]
    df['test_loss'] = train_test_hist[:, 2]
    df['test_acc'] = train_test_hist[:, 3]
    df.to_csv(f'{specific_dir}/hist.csv', index=None)
    
    # Log final summary
    if val_loader is not None:
        wandb.log({
            "final/best_val_accuracy": best_accuracy.item(),
            "final/total_epochs": epochs
        })
    
    print(f"Training complete. Best validation accuracy: {best_accuracy:.4f}" if val_loader is not None else "Training complete.")

def train(train_loader, swin_type, dataset, epochs, model, lf, token_num,
                optimizer, criterion, device, show_per,  
                reg_type=None, reg_lambda=0., val_loader=None):
    model.train()
    total_batch = train_loader.__len__()
    train_test_hist = []
    best_test_acc = -99
    
    specific_dir = f'./SavedModel/{dataset}/SparseSwin_reg_{reg_type}_lbd_{reg_lambda}_lf_{lf}_{token_num}'
    if f'SparseSwin_reg_{reg_type}_lbd_{reg_lambda}_lf_{lf}_{token_num}' not in os.listdir(f'./SavedModel/{dataset}/'): 
        os.mkdir(specific_dir)
    
    print(f"[TRAIN] Total : {total_batch} | type : {swin_type} | Regularization : {reg_type} with lamda : {reg_lambda}")
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        running_loss, n_correct, n_sample = 0.0, 0.0, 0.0
        batch_losses = []
        reg_losses = []

        for i, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            if swin_type.lower() == "swin_transformer_tiny" or swin_type.lower() == "swin_transformer_small" or swin_type.lower() == "swin_transformer_base":
                outputs = model(inputs)
                attn_weights = []  # No attention weights for baseline models
            else:
                outputs, attn_weights, _ = model(inputs)
            
            reg = 0
            if reg_type == 'l1':                
                for attn_w in attn_weights: 
                    reg += torch.sum(torch.abs(attn_w))
                    
            elif reg_type == 'l2':
                for attn_w in attn_weights: 
                    reg += torch.sum(attn_w**2)
                        
            reg = reg_lambda * reg
            reg_losses.append(reg.item() if reg != 0 else 0.0)
            
            base_loss = criterion(outputs, labels)
            loss = base_loss + reg
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batch_losses.append(loss.item())

            with torch.no_grad(): 
                n_correct_per_batch = torch.sum(torch.argmax(outputs, dim=1) == labels)
                n_correct += n_correct_per_batch
                n_sample += labels.shape[0]
                acc = n_correct / n_sample
                
                # Log batch-level metrics to wandb
                step = epoch * total_batch + i
                batch_acc = n_correct_per_batch.float() / labels.shape[0]
                
                wandb.log({
                    "train/batch_loss": loss.item(),
                    "train/batch_base_loss": base_loss.item(),
                    "train/batch_reg_loss": reg.item() if reg != 0 else 0.0,
                    "train/batch_accuracy": batch_acc.item(),
                    "epoch": epoch,
                    "step": step
                }, step=step)

            if ((i + 1) % show_per == 0) or ((i + 1) == total_batch):
                print(f'\r  [{i + 1}/{total_batch}] Loss: {(running_loss / (i + 1)):.4f} Acc : {acc:.4f}', end='', flush=True)

        # Print final newline after step updates for this epoch
        print()  # Move to next line after the updating step line
        
        # Calculate epoch-level training metrics
        epoch_train_loss = running_loss / total_batch
        epoch_train_acc = n_correct / n_sample
        
        print(f'Loss: {epoch_train_loss:.4f} Acc : {epoch_train_acc:.4f}')
        
        # Validation phase
        if val_loader is not None:
            test_loss, test_acc = test(val_loader, swin_type=swin_type, model=model, criterion=criterion, device=device)
        else:
            test_loss, test_acc = 0.0, 0.0
        
        train_loss, train_acc = epoch_train_loss, epoch_train_acc

        test_loss, train_loss = round(test_loss, 4), round(train_loss, 4)
        train_test_hist.append([train_loss, round(train_acc.item(), 4), test_loss, round(test_acc.item(), 4)])
        
        # Log epoch-level metrics to wandb (use same step as last batch)
        final_step = epoch * total_batch + total_batch - 1
        wandb.log({
            "train/epoch_loss": train_loss,
            "train/epoch_accuracy": train_acc.item(),
            "train/epoch_reg_loss": np.mean(reg_losses) if reg_losses else 0.0,
            "val/epoch_loss": test_loss,
            "val/epoch_accuracy": test_acc.item() if val_loader is not None else 0.0,
            "epoch": epoch + 1
        }, step=final_step)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        if val_loader is not None:
            print(f"  Val   - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
        print("-" * 60)
        
        # Save best model
        if val_loader is not None and test_acc >= best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), f'{specific_dir}/model_{epoch+1}.pt')
            
            # Log best model metrics to wandb
            wandb.log({
                "best_val_accuracy": test_acc.item(),
                "best_val_loss": test_loss,
                "best_epoch": epoch + 1
            })
            
            print(f"Saving best model with accuracy: {test_acc:.4f}")
        elif val_loader is None:
            # Save model if no validation set
            torch.save(model.state_dict(), f'{specific_dir}/model_{epoch+1}.pt')
    
    train_test_hist = np.array(train_test_hist)
    df = pd.DataFrame()
    df['train_loss'] = train_test_hist[:, 0]
    df['train_acc'] = train_test_hist[:, 1]
    df['test_loss'] = train_test_hist[:, 2]
    df['test_acc'] = train_test_hist[:, 3]
    df.to_csv(f'{specific_dir}/hist.csv', index=None)
    
    # Log final summary
    if val_loader is not None:
        wandb.log({
            "final/best_val_accuracy": best_test_acc.item(),
            "final/total_epochs": epochs
        })
    
    print(f"Training complete. Best validation accuracy: {best_test_acc:.4f}" if val_loader is not None else "Training complete.")

def test(val_loader, swin_type, model, criterion, device):
    model.eval()

    with torch.no_grad():
        total_batch = val_loader.__len__()
        print(f"[TEST] Total : {total_batch} | type : {swin_type}")
        running_loss, n_correct, n_sample = 0.0, 0.0, 0.0

        for i, data in enumerate(val_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            # forward 
            if swin_type.lower() == "swin_transformer_tiny" or swin_type.lower() == "swin_transformer_small" or swin_type.lower() == "swin_transformer_base":
                outputs = model(inputs)
            else:
                outputs, attn_weights, _ = model(inputs)
                
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            n_correct_per_batch = torch.sum(torch.argmax(outputs, dim=1) == labels)
            n_correct += n_correct_per_batch
            n_sample += labels.shape[0]
            acc = n_correct / n_sample

    print(f'[Model : {swin_type}] Loss: {(running_loss / total_batch):.4f} Acc : {(n_correct / n_sample):.4f}')
    print()
    return (running_loss / total_batch), (n_correct / n_sample)