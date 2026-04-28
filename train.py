import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import json
from datetime import datetime

from config import config
from dataset import get_data_loaders, get_synthetic_loaders
from unet import get_model
from losses import get_loss_function
from metrics import SegmentationMetrics, compute_all_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if self.mode == 'max':
            self.is_better = lambda score, best: score > (best + self.min_delta)
        else:
            self.is_better = lambda score, best: score < (best - self.min_delta)
    
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    metrics = SegmentationMetrics(num_classes=config.num_classes, smooth=config.dice_smooth)
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f'Train Epoch {epoch}')
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        metrics.update(outputs, masks, from_logits=True)
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{metrics.total_dice / (batch_idx + 1):.4f}'
        })
    
    avg_loss = total_loss / len(dataloader.dataset)
    epoch_metrics = metrics.compute()
    
    return avg_loss, epoch_metrics


def validate(model, dataloader, criterion, device, epoch=None):
    model.eval()
    metrics = SegmentationMetrics(num_classes=config.num_classes, smooth=config.dice_smooth)
    total_loss = 0.0
    
    with torch.no_grad():
        desc = 'Val' if epoch is None else f'Val Epoch {epoch}'
        pbar = tqdm(dataloader, desc=desc)
        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            total_loss += loss.item() * images.size(0)
            metrics.update(outputs, masks, from_logits=True)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{metrics.total_dice / (batch_idx + 1):.4f}'
            })
    
    avg_loss = total_loss / len(dataloader.dataset)
    epoch_metrics = metrics.compute()
    
    return avg_loss, epoch_metrics


def test(model, dataloader, device):
    model.eval()
    metrics = SegmentationMetrics(num_classes=config.num_classes, smooth=config.dice_smooth)
    
    all_outputs = []
    all_masks = []
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Test'):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            metrics.update(outputs, masks, from_logits=True)
            
            all_outputs.append(outputs.cpu())
            all_masks.append(masks.cpu())
    
    test_metrics = metrics.compute()
    
    return test_metrics, torch.cat(all_outputs), torch.cat(all_masks)


def save_checkpoint(model, optimizer, scheduler, epoch, best_dice, filename):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_dice': best_dice
    }
    torch.save(checkpoint, filename)
    print(f'Checkpoint saved: {filename}')


def load_checkpoint(model, optimizer, scheduler, filename, device):
    if os.path.exists(filename):
        checkpoint = torch.load(filename, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_dice = checkpoint['best_dice']
        print(f'Checkpoint loaded: {filename} (Epoch {start_epoch})')
        return start_epoch, best_dice
    return 1, 0.0


def save_training_history(history, filepath):
    with open(filepath, 'w') as f:
        json.dump(history, f, indent=4)
    print(f'Training history saved: {filepath}')


def main(args):
    print(f'Training started at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    
    set_seed(config.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.device = device
    print(f'Using device: {device}')
    
    config.create_dirs()
    
    if args.use_synthetic:
        print('Using synthetic data for testing...')
        train_loader, val_loader, test_loader = get_synthetic_loaders(
            num_train=args.synthetic_train,
            num_val=args.synthetic_val,
            num_test=args.synthetic_test
        )
    else:
        train_loader, val_loader, test_loader = get_data_loaders()
    
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    print(f'Test samples: {len(test_loader.dataset)}')
    
    model = get_model(
        model_type=args.model_type,
        n_channels=config.input_channels,
        n_classes=config.num_classes
    ).to(device)
    
    print(f'Model: {args.model_type}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())}')
    
    criterion = get_loss_function(
        loss_type=args.loss_type,
        smooth=config.dice_smooth,
        from_logits=True,
        num_classes=config.num_classes
    )
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        mode='max'
    )
    
    start_epoch = 1
    best_dice = 0.0
    
    if args.resume and os.path.exists(config.last_model_path):
        start_epoch, best_dice = load_checkpoint(
            model, optimizer, scheduler,
            config.last_model_path, device
        )
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_dice': [],
        'val_dice': [],
        'train_iou': [],
        'val_iou': [],
        'learning_rate': [],
        'best_dice': 0.0,
        'best_epoch': 0
    }
    
    if os.path.exists(os.path.join(config.checkpoint_dir, 'history.json')):
        with open(os.path.join(config.checkpoint_dir, 'history.json'), 'r') as f:
            history = json.load(f)
    
    print(f'Starting training from epoch {start_epoch}')
    
    for epoch in range(start_epoch, config.num_epochs + 1):
        print(f'\n{"="*50}')
        print(f'Epoch {epoch}/{config.num_epochs}')
        print(f'{"="*50}')
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Learning rate: {current_lr}')
        history['learning_rate'].append(current_lr)
        
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, epoch
        )
        
        print(f'\nTrain Loss: {train_loss:.4f}, Dice: {train_metrics["dice"]:.4f}, IoU: {train_metrics["iou"]:.4f}')
        print(f'Val   Loss: {val_loss:.4f}, Dice: {val_metrics["dice"]:.4f}, IoU: {val_metrics["iou"]:.4f}')
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_dice'].append(train_metrics['dice'])
        history['val_dice'].append(val_metrics['dice'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_iou'].append(val_metrics['iou'])
        
        scheduler.step(val_metrics['dice'])
        
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            history['best_dice'] = best_dice
            history['best_epoch'] = epoch
            save_checkpoint(
                model, optimizer, scheduler,
                epoch, best_dice, config.best_model_path
            )
            print(f'New best model! Dice: {best_dice:.4f}')
        
        save_checkpoint(
            model, optimizer, scheduler,
            epoch, best_dice, config.last_model_path
        )
        
        save_training_history(history, os.path.join(config.checkpoint_dir, 'history.json'))
        
        if early_stopping(val_metrics['dice']):
            print(f'\nEarly stopping triggered. Best Dice: {best_dice:.4f}')
            break
    
    print(f'\n{"="*50}')
    print('Training completed!')
    print(f'{"="*50}')
    print(f'Best Dice: {history["best_dice"]:.4f} at epoch {history["best_epoch"]}')
    
    if len(test_loader.dataset) > 0:
        print('\nRunning final evaluation on test set...')
        best_checkpoint = torch.load(config.best_model_path, map_location=device)
        model.load_state_dict(best_checkpoint['model_state_dict'])
        
        test_metrics, _, _ = test(model, test_loader, device)
        
        print(f'\nTest Results:')
        print(f'  Dice:     {test_metrics["dice"]:.4f}')
        print(f'  IoU:      {test_metrics["iou"]:.4f}')
        print(f'  Accuracy: {test_metrics["accuracy"]:.4f}')
        print(f'  Precision:{test_metrics["precision"]:.4f}')
        print(f'  Recall:   {test_metrics["recall"]:.4f}')
        
        if config.num_classes > 1:
            print(f'\nPer-class metrics:')
            for cls in range(config.num_classes):
                print(f'  Class {cls}: Dice={test_metrics["class_dice"][cls]:.4f}, IoU={test_metrics["class_iou"][cls]:.4f}')
        
        test_results_path = os.path.join(config.result_dir, 'test_results.json')
        with open(test_results_path, 'w') as f:
            json.dump(test_metrics, f, indent=4, default=str)
        print(f'\nTest results saved: {test_results_path}')
    
    print(f'\nTraining finished at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train U-Net for lung nodule segmentation')
    parser.add_argument('--model_type', type=str, default='unet', 
                        choices=['unet', 'attention_unet'],
                        help='Model type (unet or attention_unet)')
    parser.add_argument('--loss_type', type=str, default='combined',
                        choices=['dice', 'focal', 'tversky', 'combined'],
                        help='Loss function type')
    parser.add_argument('--use_synthetic', action='store_true',
                        help='Use synthetic data for testing')
    parser.add_argument('--synthetic_train', type=int, default=500,
                        help='Number of synthetic training samples')
    parser.add_argument('--synthetic_val', type=int, default=100,
                        help='Number of synthetic validation samples')
    parser.add_argument('--synthetic_test', type=int, default=100,
                        help='Number of synthetic test samples')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from last checkpoint')
    
    args = parser.parse_args()
    main(args)
