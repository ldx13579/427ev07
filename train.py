import os
import sys
import time
import argparse
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from config import config
from dataset import get_data_loaders, create_dummy_data
from unet import get_model
from losses import get_loss_function, SegmentationMetrics


def parse_args():
    parser = argparse.ArgumentParser(description='训练U-Net用于肺结节分割')
    
    parser.add_argument('--model', type=str, default='unet', 
                        choices=['unet', 'attention_unet'],
                        help='模型类型 (unet 或 attention_unet)')
    parser.add_argument('--loss', type=str, default='dice',
                        choices=['dice', 'focal', 'tversky', 'dice_bce', 'dice_focal', 'bce', 'ce'],
                        help='损失函数类型')
    parser.add_argument('--optimizer', type=str, default='Adam',
                        choices=['Adam', 'SGD', 'AdamW'],
                        help='优化器类型')
    parser.add_argument('--scheduler', type=str, default='ReduceLROnPlateau',
                        choices=['ReduceLROnPlateau', 'CosineAnnealingLR', 'StepLR', 'None'],
                        help='学习率调度器')
    
    parser.add_argument('--epochs', type=int, default=config.EPOCHS, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE, help='批次大小')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=config.WEIGHT_DECAY, help='权重衰减')
    
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--save_dir', type=str, default=config.SAVE_DIR, help='模型保存目录')
    parser.add_argument('--log_dir', type=str, default=config.LOG_DIR, help='日志保存目录')
    
    parser.add_argument('--create_dummy', action='store_true', help='创建虚拟数据用于测试')
    parser.add_argument('--no_aug', action='store_true', help='禁用数据增强')
    
    return parser.parse_args()


class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'max':
            self.is_better = lambda score, best: score > best + min_delta
        else:
            self.is_better = lambda score, best: score < best - min_delta
    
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
    metrics = SegmentationMetrics()
    running_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f'训练 Epoch {epoch+1}')
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        metrics.update(outputs, masks)
        
        pbar.set_postfix({'损失': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_metrics = metrics.get_metrics()
    
    return epoch_loss, epoch_metrics


def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    metrics = SegmentationMetrics()
    running_loss = 0.0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'验证 Epoch {epoch+1}')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item() * images.size(0)
            metrics.update(outputs, masks)
            
            pbar.set_postfix({'损失': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_metrics = metrics.get_metrics()
    
    return epoch_loss, epoch_metrics


def save_checkpoint(model, optimizer, scheduler, epoch, best_metric, save_path, is_best=False):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_metric': best_metric,
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, save_path)
    
    if is_best:
        best_path = os.path.join(os.path.dirname(save_path), 'best_model.pth')
        torch.save(checkpoint, best_path)
        print(f'保存最佳模型到 {best_path}')
    
    print(f'保存检查点到 {save_path}')


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    print(f'从 {checkpoint_path} 加载检查点')
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_metric = checkpoint.get('best_metric', 0.0)
    
    print(f'已加载检查点，从epoch {start_epoch} 恢复训练')
    
    return start_epoch, best_metric


def main():
    args = parse_args()
    
    if args.create_dummy:
        print('创建虚拟数据...')
        create_dummy_data()
    
    if args.no_aug:
        config.AUGMENTATION = False
    
    device = config.DEVICE
    print(f'使用设备: {device}')
    
    print('加载数据...')
    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size=args.batch_size
    )
    
    if train_loader is None or val_loader is None:
        print('错误: 训练集或验证集为空，请确保数据目录结构正确')
        print('数据目录结构应为:')
        print('  data/')
        print('    train/')
        print('      images/')
        print('      masks/')
        print('    val/')
        print('      images/')
        print('      masks/')
        print('    test/')
        print('      images/')
        print('      masks/')
        print('\n可以使用 --create_dummy 参数创建虚拟数据进行测试')
        sys.exit(1)
    
    print(f'训练集样本数: {len(train_loader.dataset)}')
    print(f'验证集样本数: {len(val_loader.dataset)}')
    if test_loader:
        print(f'测试集样本数: {len(test_loader.dataset)}')
    
    print(f'\n创建模型: {args.model}')
    model = get_model(args.model, n_channels=config.NUM_CHANNELS, n_classes=config.NUM_CLASSES)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数量: {total_params:,}')
    
    print(f'\n创建优化器: {args.optimizer}')
    if args.optimizer == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, 
                               betas=config.BETAS, weight_decay=args.weight_decay)
    elif args.optimizer == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=args.lr,
                              momentum=config.MOMENTUM, weight_decay=args.weight_decay)
    elif args.optimizer == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
    
    print(f'创建学习率调度器: {args.scheduler}')
    scheduler = None
    if args.scheduler == 'ReduceLROnPlateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=config.FACTOR, patience=config.PATIENCE, verbose=True
        )
    elif args.scheduler == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    elif args.scheduler == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    
    print(f'\n创建损失函数: {args.loss}')
    criterion = get_loss_function(args.loss)
    
    start_epoch = 0
    best_dice = 0.0
    
    if args.resume:
        start_epoch, best_dice = load_checkpoint(model, optimizer, scheduler, args.resume, device)
    
    print(f'\n创建日志目录: {args.log_dir}')
    os.makedirs(args.log_dir, exist_ok=True)
    writer = SummaryWriter(args.log_dir)
    
    print(f'\n创建模型保存目录: {args.save_dir}')
    os.makedirs(args.save_dir, exist_ok=True)
    
    if config.EARLY_STOPPING:
        early_stopping = EarlyStopping(
            patience=config.EARLY_STOPPING_PATIENCE,
            min_delta=config.MIN_DELTA,
            mode='max'
        )
    
    print(f'\n开始训练，共 {args.epochs} 轮...')
    print('='*60)
    
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, epoch
        )
        
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f'\nEpoch {epoch+1}/{args.epochs} 结果:')
        print(f'  训练损失: {train_loss:.4f}')
        print(f'  验证损失: {val_loss:.4f}')
        print(f'  训练Dice: {train_metrics.get("dice", 0):.4f}')
        print(f'  验证Dice: {val_metrics.get("dice", 0):.4f}')
        print(f'  验证IoU: {val_metrics.get("iou", 0):.4f}')
        print(f'  当前学习率: {current_lr:.2e}')
        
        for name, value in train_metrics.items():
            writer.add_scalar(f'Train/{name}', value, epoch)
        for name, value in val_metrics.items():
            writer.add_scalar(f'Val/{name}', value, epoch)
        writer.add_scalar('Train/Loss', train_loss, epoch)
        writer.add_scalar('Val/Loss', val_loss, epoch)
        writer.add_scalar('Learning Rate', current_lr, epoch)
        
        current_dice = val_metrics.get('dice', 0)
        is_best = current_dice > best_dice
        if is_best:
            best_dice = current_dice
            print(f'  最佳Dice系数更新: {best_dice:.4f}')
        
        if (epoch + 1) % config.SAVE_EVERY == 0 or is_best:
            save_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint(model, optimizer, scheduler, epoch, best_dice, save_path, is_best)
        
        if scheduler is not None:
            if args.scheduler == 'ReduceLROnPlateau':
                scheduler.step(current_dice)
            else:
                scheduler.step()
        
        if config.EARLY_STOPPING:
            if early_stopping(current_dice):
                print(f'\n早停触发，在epoch {epoch+1} 停止训练')
                break
        
        print('='*60)
    
    writer.close()
    
    print(f'\n训练完成!')
    print(f'最佳验证Dice系数: {best_dice:.4f}')
    
    if test_loader:
        print('\n在测试集上评估...')
        best_model_path = os.path.join(args.save_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        test_loss, test_metrics = validate(
            model, test_loader, criterion, device, args.epochs - 1
        )
        
        print(f'\n测试集结果:')
        print(f'  损失: {test_loss:.4f}')
        for name, value in test_metrics.items():
            print(f'  {name}: {value:.4f}')


if __name__ == '__main__':
    main()
