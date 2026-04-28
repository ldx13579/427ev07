import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import config


def dice_coefficient(output, target, smooth=1.0, threshold=0.5):
    output = torch.sigmoid(output) if output.shape[1] > 1 else torch.sigmoid(output)
    
    if output.shape[1] > 1:
        output = torch.argmax(output, dim=1, keepdim=True)
    else:
        output = (output > threshold).float()
    
    output = output.view(-1)
    target = target.view(-1)
    
    intersection = (output * target).sum()
    return (2. * intersection + smooth) / (output.sum() + target.sum() + smooth)


def iou_score(output, target, smooth=1.0, threshold=0.5):
    output = torch.sigmoid(output) if output.shape[1] > 1 else torch.sigmoid(output)
    
    if output.shape[1] > 1:
        output = torch.argmax(output, dim=1, keepdim=True)
    else:
        output = (output > threshold).float()
    
    output = output.view(-1)
    target = target.view(-1)
    
    intersection = (output * target).sum()
    union = output.sum() + target.sum() - intersection
    
    return (intersection + smooth) / (union + smooth)


def accuracy(output, target, threshold=0.5):
    output = torch.sigmoid(output) if output.shape[1] > 1 else torch.sigmoid(output)
    
    if output.shape[1] > 1:
        output = torch.argmax(output, dim=1, keepdim=True)
    else:
        output = (output > threshold).float()
    
    correct = (output == target).float()
    return correct.mean()


def precision(output, target, threshold=0.5, smooth=1e-6):
    output = torch.sigmoid(output) if output.shape[1] > 1 else torch.sigmoid(output)
    
    if output.shape[1] > 1:
        output = torch.argmax(output, dim=1, keepdim=True)
    else:
        output = (output > threshold).float()
    
    output = output.view(-1)
    target = target.view(-1)
    
    true_positive = (output * target).sum()
    false_positive = (output * (1 - target)).sum()
    
    precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
    return precision


def recall(output, target, threshold=0.5, smooth=1e-6):
    output = torch.sigmoid(output) if output.shape[1] > 1 else torch.sigmoid(output)
    
    if output.shape[1] > 1:
        output = torch.argmax(output, dim=1, keepdim=True)
    else:
        output = (output > threshold).float()
    
    output = output.view(-1)
    target = target.view(-1)
    
    true_positive = (output * target).sum()
    false_negative = ((1 - output) * target).sum()
    
    recall = (true_positive + smooth) / (true_positive + false_negative + smooth)
    return recall


def f1_score(output, target, threshold=0.5, smooth=1e-6):
    prec = precision(output, target, threshold, smooth)
    rec = recall(output, target, threshold, smooth)
    return 2 * (prec * rec) / (prec + rec + smooth)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, exponent=1):
        super().__init__()
        self.smooth = smooth
        self.exponent = exponent
    
    def forward(self, output, target):
        if output.shape[1] > 1:
            output = torch.softmax(output, dim=1)
            target_one_hot = torch.zeros_like(output)
            target = target.long().squeeze(1)
            target_one_hot.scatter_(1, target.unsqueeze(1), 1)
            target = target_one_hot
        else:
            output = torch.sigmoid(output)
        
        output = output.view(output.shape[0], -1)
        target = target.view(target.shape[0], -1)
        
        intersection = (output * target).sum(dim=1)
        return 1 - (2. * intersection + self.smooth) / (
            output.pow(self.exponent).sum(dim=1) + 
            target.pow(self.exponent).sum(dim=1) + self.smooth
        )
    
    def mean(self, output, target):
        return self.forward(output, target).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, output, target):
        if output.shape[1] > 1:
            ce_loss = F.cross_entropy(output, target.long().squeeze(1), reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        else:
            target = target.view_as(output)
            logpt = F.binary_cross_entropy_with_logits(output, target, reduction='none')
            pt = torch.exp(-logpt)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * logpt
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, output, target):
        if output.shape[1] > 1:
            output = torch.softmax(output, dim=1)
            target_one_hot = torch.zeros_like(output)
            target = target.long().squeeze(1)
            target_one_hot.scatter_(1, target.unsqueeze(1), 1)
            target = target_one_hot
        else:
            output = torch.sigmoid(output)
        
        output = output.view(-1)
        target = target.view(-1)
        
        true_positive = (output * target).sum()
        false_positive = ((1 - target) * output).sum()
        false_negative = (target * (1 - output)).sum()
        
        tversky = (true_positive + self.smooth) / (
            true_positive + self.alpha * false_positive + self.beta * false_negative + self.smooth
        )
        
        return 1 - tversky


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
    
    def forward(self, output, target):
        dice_loss = self.dice_loss.mean(output, target)
        
        if output.shape[1] > 1:
            bce_loss = F.cross_entropy(output, target.long().squeeze(1))
        else:
            bce_loss = F.binary_cross_entropy_with_logits(output, target)
        
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


class DiceFocalLoss(nn.Module):
    def __init__(self, dice_weight=0.5, focal_weight=0.5, smooth=1.0, alpha=0.25, gamma=2.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
    
    def forward(self, output, target):
        dice_loss = self.dice_loss.mean(output, target)
        focal_loss = self.focal_loss(output, target)
        
        return self.dice_weight * dice_loss + self.focal_weight * focal_loss


def get_loss_function(loss_type='dice', **kwargs):
    if loss_type == 'dice':
        return DiceLoss(**kwargs)
    elif loss_type == 'focal':
        return FocalLoss(**kwargs)
    elif loss_type == 'tversky':
        return TverskyLoss(**kwargs)
    elif loss_type == 'dice_bce':
        return DiceBCELoss(**kwargs)
    elif loss_type == 'dice_focal':
        return DiceFocalLoss(**kwargs)
    elif loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    elif loss_type == 'ce':
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"未知的损失函数类型: {loss_type}")


class SegmentationMetrics:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_dice = 0.0
        self.total_iou = 0.0
        self.total_accuracy = 0.0
        self.total_precision = 0.0
        self.total_recall = 0.0
        self.total_f1 = 0.0
        self.count = 0
    
    def update(self, output, target):
        dice = dice_coefficient(output, target).item()
        iou = iou_score(output, target).item()
        acc = accuracy(output, target).item()
        prec = precision(output, target).item()
        rec = recall(output, target).item()
        f1 = f1_score(output, target).item()
        
        self.total_dice += dice
        self.total_iou += iou
        self.total_accuracy += acc
        self.total_precision += prec
        self.total_recall += rec
        self.total_f1 += f1
        self.count += 1
    
    def get_metrics(self):
        if self.count == 0:
            return {}
        
        return {
            'dice': self.total_dice / self.count,
            'iou': self.total_iou / self.count,
            'accuracy': self.total_accuracy / self.count,
            'precision': self.total_precision / self.count,
            'recall': self.total_recall / self.count,
            'f1': self.total_f1 / self.count
        }


if __name__ == '__main__':
    output = torch.randn(4, 1, 256, 256)
    target = (torch.rand(4, 1, 256, 256) > 0.5).float()
    
    print("=== 评估指标 ===")
    print(f"Dice系数: {dice_coefficient(output, target):.4f}")
    print(f"IoU: {iou_score(output, target):.4f}")
    print(f"准确率: {accuracy(output, target):.4f}")
    print(f"精确率: {precision(output, target):.4f}")
    print(f"召回率: {recall(output, target):.4f}")
    print(f"F1分数: {f1_score(output, target):.4f}")
    
    print("\n=== 损失函数 ===")
    dice_loss = DiceLoss()
    print(f"Dice损失: {dice_loss.mean(output, target):.4f}")
    
    focal_loss = FocalLoss()
    print(f"Focal损失: {focal_loss(output, target):.4f}")
    
    dice_bce_loss = DiceBCELoss()
    print(f"Dice+BCE损失: {dice_bce_loss(output, target):.4f}")
    
    dice_focal_loss = DiceFocalLoss()
    print(f"Dice+Focal损失: {dice_focal_loss(output, target):.4f}")
    
    print("\n=== 指标累积计算 ===")
    metrics = SegmentationMetrics()
    for _ in range(5):
        output = torch.randn(4, 1, 256, 256)
        target = (torch.rand(4, 1, 256, 256) > 0.5).float()
        metrics.update(output, target)
    
    final_metrics = metrics.get_metrics()
    for name, value in final_metrics.items():
        print(f"{name}: {value:.4f}")
