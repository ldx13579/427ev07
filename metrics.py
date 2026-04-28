import torch
import numpy as np
from collections import defaultdict


def _unify_target_format(targets, num_classes, prediction_dims=None):
    if num_classes == 1:
        return (targets > 0.5).long()
    else:
        if targets.dim() == 4 and targets.size(1) == 1:
            return targets.long()
        elif targets.dim() == 4 and targets.size(1) == num_classes:
            return targets.argmax(dim=1, keepdim=True).long()
        elif targets.dim() == 3:
            return targets.unsqueeze(1).long()
        elif targets.dim() == 2:
            return targets.unsqueeze(1).unsqueeze(1).long()
        else:
            return targets.long()


def _probs_to_preds(probs, num_classes, threshold=0.5):
    if num_classes == 1:
        return (probs > threshold).long()
    else:
        return torch.argmax(probs, dim=1, keepdim=True).long()


def _logits_to_probs(logits, num_classes):
    if num_classes == 1:
        return torch.sigmoid(logits)
    else:
        return torch.softmax(logits, dim=1)


class SegmentationMetrics:
    def __init__(self, num_classes=2, smooth=1e-6, threshold=0.5):
        self.num_classes = num_classes
        self.smooth = smooth
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        self.total_dice = 0.0
        self.total_iou = 0.0
        self.total_precision = 0.0
        self.total_recall = 0.0
        self.total_accuracy = 0.0
        self.total_samples = 0
        
        self.class_dice = defaultdict(float)
        self.class_iou = defaultdict(float)
        self.class_precision = defaultdict(float)
        self.class_recall = defaultdict(float)
        self.class_samples = defaultdict(int)
    
    def _compute_confusion_matrix(self, pred, target):
        pred_flat = pred.view(-1).long()
        target_flat = target.view(-1).long()
        
        num_classes = self.num_classes
        
        confusion = torch.bincount(
            target_flat * num_classes + pred_flat,
            minlength=num_classes * num_classes
        )
        confusion = confusion.view(num_classes, num_classes)
        
        return confusion
    
    def _compute_metrics_from_confusion(self, confusion):
        metrics = {}
        
        tp = torch.diag(confusion)
        fp = confusion.sum(dim=0) - tp
        fn = confusion.sum(dim=1) - tp
        tn = confusion.sum() - (tp + fp + fn)
        
        dice = (2.0 * tp + self.smooth) / (2.0 * tp + fp + fn + self.smooth)
        iou = (tp + self.smooth) / (tp + fp + fn + self.smooth)
        
        precision = (tp + self.smooth) / (tp + fp + self.smooth)
        recall = (tp + self.smooth) / (tp + fn + self.smooth)
        accuracy = (tp.sum() + self.smooth) / (confusion.sum() + self.smooth)
        
        metrics['dice'] = dice.mean().item()
        metrics['iou'] = iou.mean().item()
        metrics['precision'] = precision.mean().item()
        metrics['recall'] = recall.mean().item()
        metrics['accuracy'] = accuracy.item()
        
        metrics['class_dice'] = {i: dice[i].item() for i in range(self.num_classes)}
        metrics['class_iou'] = {i: iou[i].item() for i in range(self.num_classes)}
        metrics['class_precision'] = {i: precision[i].item() for i in range(self.num_classes)}
        metrics['class_recall'] = {i: recall[i].item() for i in range(self.num_classes)}
        
        return metrics
    
    def update(self, preds, targets, from_logits=True, probs=None):
        batch_size = preds.size(0)
        
        if probs is None:
            if from_logits:
                probs = _logits_to_probs(preds, self.num_classes)
            else:
                probs = preds
        
        pred_labels = _probs_to_preds(probs, self.num_classes, self.threshold)
        target_labels = _unify_target_format(targets, self.num_classes)
        
        for i in range(batch_size):
            pred = pred_labels[i:i+1]
            target = target_labels[i:i+1]
            
            confusion = self._compute_confusion_matrix(pred, target)
            metrics = self._compute_metrics_from_confusion(confusion)
            
            self.total_dice += metrics['dice']
            self.total_iou += metrics['iou']
            self.total_precision += metrics['precision']
            self.total_recall += metrics['recall']
            self.total_accuracy += metrics['accuracy']
            self.total_samples += 1
            
            for class_idx in range(self.num_classes):
                self.class_dice[class_idx] += metrics['class_dice'][class_idx]
                self.class_iou[class_idx] += metrics['class_iou'][class_idx]
                self.class_precision[class_idx] += metrics['class_precision'][class_idx]
                self.class_recall[class_idx] += metrics['class_recall'][class_idx]
                self.class_samples[class_idx] += 1
    
    def compute(self):
        if self.total_samples == 0:
            return {
                'dice': 0.0,
                'iou': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'accuracy': 0.0,
                'class_dice': {},
                'class_iou': {},
                'class_precision': {},
                'class_recall': {}
            }
        
        avg_dice = self.total_dice / self.total_samples
        avg_iou = self.total_iou / self.total_samples
        avg_precision = self.total_precision / self.total_samples
        avg_recall = self.total_recall / self.total_samples
        avg_accuracy = self.total_accuracy / self.total_samples
        
        class_dice = {}
        class_iou = {}
        class_precision = {}
        class_recall = {}
        
        for class_idx in range(self.num_classes):
            if self.class_samples[class_idx] > 0:
                class_dice[class_idx] = self.class_dice[class_idx] / self.class_samples[class_idx]
                class_iou[class_idx] = self.class_iou[class_idx] / self.class_samples[class_idx]
                class_precision[class_idx] = self.class_precision[class_idx] / self.class_samples[class_idx]
                class_recall[class_idx] = self.class_recall[class_idx] / self.class_samples[class_idx]
            else:
                class_dice[class_idx] = 0.0
                class_iou[class_idx] = 0.0
                class_precision[class_idx] = 0.0
                class_recall[class_idx] = 0.0
        
        return {
            'dice': avg_dice,
            'iou': avg_iou,
            'precision': avg_precision,
            'recall': avg_recall,
            'accuracy': avg_accuracy,
            'class_dice': class_dice,
            'class_iou': class_iou,
            'class_precision': class_precision,
            'class_recall': class_recall
        }


def _compute_binary_metrics_from_probs(probs, target, smooth=1e-6, threshold=0.5):
    pred_flat = (probs.view(-1) > threshold).float()
    target_flat = target.view(-1).float()
    
    tp = (pred_flat * target_flat).sum().item()
    fp = (pred_flat * (1 - target_flat)).sum().item()
    fn = ((1 - pred_flat) * target_flat).sum().item()
    tn = ((1 - pred_flat) * (1 - target_flat)).sum().item()
    
    dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    
    return {
        'dice': dice,
        'iou': iou,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall
    }


def compute_dice(pred, target, smooth=1e-6, from_logits=True, probs=None, threshold=0.5):
    if probs is None:
        if from_logits:
            probs = torch.sigmoid(pred)
        else:
            probs = pred
    
    pred_flat = (probs.view(-1) > threshold).float()
    target_flat = target.view(-1).float()
    
    intersection = (pred_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice.item()


def compute_iou(pred, target, smooth=1e-6, from_logits=True, probs=None, threshold=0.5):
    if probs is None:
        if from_logits:
            probs = torch.sigmoid(pred)
        else:
            probs = pred
    
    pred_flat = (probs.view(-1) > threshold).float()
    target_flat = target.view(-1).float()
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def compute_accuracy(pred, target, from_logits=True, probs=None, threshold=0.5):
    if probs is None:
        if from_logits:
            probs = torch.sigmoid(pred)
        else:
            probs = pred
    
    pred_flat = (probs.view(-1) > threshold).float()
    target_flat = target.view(-1).float()
    
    correct = (pred_flat == target_flat).float().sum()
    total = pred_flat.numel()
    
    return (correct / total).item()


def compute_precision_recall(pred, target, smooth=1e-6, from_logits=True, probs=None, threshold=0.5):
    if probs is None:
        if from_logits:
            probs = torch.sigmoid(pred)
        else:
            probs = pred
    
    pred_flat = (probs.view(-1) > threshold).float()
    target_flat = target.view(-1).float()
    
    tp = (pred_flat * target_flat).sum()
    fp = (pred_flat * (1 - target_flat)).sum()
    fn = ((1 - pred_flat) * target_flat).sum()
    
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    
    return precision.item(), recall.item()


def compute_all_metrics(preds, targets, from_logits=True, threshold=0.5, num_classes=1):
    if from_logits:
        if num_classes == 1:
            probs = torch.sigmoid(preds)
        else:
            probs = torch.softmax(preds, dim=1)
    else:
        probs = preds
    
    if num_classes == 1:
        m = _compute_binary_metrics_from_probs(probs, targets, threshold=threshold)
        m['f1'] = 2 * m['precision'] * m['recall'] / (m['precision'] + m['recall'] + 1e-6)
        return m
    else:
        pred_labels = _probs_to_preds(probs, num_classes)
        target_labels = _unify_target_format(targets, num_classes)
        
        metrics_calculator = SegmentationMetrics(num_classes=num_classes)
        metrics_calculator.update(pred_labels, target_labels, from_logits=False)
        result = metrics_calculator.compute()
        
        result['f1'] = 2 * result['precision'] * result['recall'] / (result['precision'] + result['recall'] + 1e-6)
        return result
