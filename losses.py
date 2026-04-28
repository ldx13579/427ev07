import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, from_logits=True, num_classes=2):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.from_logits = from_logits
        self.num_classes = num_classes
    
    def _compute_dice_scores(self, inputs, targets):
        if self.num_classes == 1:
            inputs_flat = inputs.view(-1)
            targets_flat = targets.view(-1)
            
            intersection = (inputs_flat * targets_flat).sum()
            union = inputs_flat.sum() + targets_flat.sum()
            
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            return 1 - dice
        else:
            batch_size = inputs.size(0)
            inputs_flat = inputs.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
            
            if targets.dim() == 4 and targets.size(1) == 1:
                targets_flat = targets.view(-1).long()
                targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes).float()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                targets_flat = targets.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
                targets_one_hot = targets_flat.float()
            else:
                targets_flat = targets.view(-1).long()
                targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes).float()
            
            intersection = (inputs_flat * targets_one_hot).sum(dim=0)
            union = inputs_flat.sum(dim=0) + targets_one_hot.sum(dim=0)
            
            dice_scores = (2. * intersection + self.smooth) / (union + self.smooth)
            
            return 1 - dice_scores
    
    def forward(self, inputs, targets):
        if self.from_logits:
            if self.num_classes == 1:
                inputs = torch.sigmoid(inputs)
            else:
                inputs = F.softmax(inputs, dim=1)
        
        if self.num_classes == 1:
            targets = targets.float()
            return self._compute_dice_scores(inputs, targets)
        else:
            dice_losses = self._compute_dice_scores(inputs, targets)
            return dice_losses.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, from_logits=True, num_classes=2, clamp_min=-10.0, clamp_max=10.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.num_classes = num_classes
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
    
    def forward(self, inputs, targets):
        if self.from_logits:
            inputs = torch.clamp(inputs, min=self.clamp_min, max=self.clamp_max)
            
            if self.num_classes == 1:
                targets = targets.float()
                bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
                probs = torch.sigmoid(inputs)
            else:
                if targets.dim() == 4 and targets.size(1) == 1:
                    targets = targets.squeeze(1).long()
                elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                    targets = targets.argmax(dim=1)
                else:
                    targets = targets.view_as(targets).long().squeeze(1) if targets.dim() == 4 else targets.long()
                
                bce = F.cross_entropy(inputs, targets, reduction='none')
                probs = F.softmax(inputs, dim=1)
        else:
            probs = inputs
            if self.num_classes == 1:
                targets = targets.float()
                bce = F.binary_cross_entropy(inputs, targets, reduction='none')
            else:
                targets = targets.squeeze(1).long() if targets.dim() == 4 else targets.long()
                bce = F.cross_entropy(inputs, targets, reduction='none')
        
        if self.num_classes == 1:
            targets = targets.float()
            pt = targets * probs + (1 - targets) * (1 - probs)
        else:
            batch_idx = torch.arange(targets.size(0), device=inputs.device)
            spatial_dims = probs.shape[2:]
            if spatial_dims:
                probs_flat = probs.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
                targets_flat = targets.view(-1)
                pt = probs_flat[torch.arange(len(targets_flat), device=inputs.device), targets_flat]
            else:
                pt = probs[batch_idx, targets]
        
        focal_term = (1 - pt + self.gamma * 1e-8).pow(self.gamma)
        
        focal_loss = self.alpha * focal_term * bce
        
        return focal_loss.mean()


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, smooth=1e-6, from_logits=True, num_classes=2):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.from_logits = from_logits
        self.num_classes = num_classes
    
    def forward(self, inputs, targets):
        if self.from_logits:
            if self.num_classes == 1:
                inputs = torch.sigmoid(inputs)
            else:
                inputs = F.softmax(inputs, dim=1)
        
        if self.num_classes == 1:
            inputs_flat = inputs.view(-1)
            targets_flat = targets.view(-1).float()
            
            TP = (inputs_flat * targets_flat).sum()
            FP = (inputs_flat * (1 - targets_flat)).sum()
            FN = ((1 - inputs_flat) * targets_flat).sum()
            
            tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
            
            return 1 - tversky
        else:
            batch_size = inputs.size(0)
            inputs_flat = inputs.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
            
            if targets.dim() == 4 and targets.size(1) == 1:
                targets_flat = targets.view(-1).long()
                targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes).float()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                targets_flat = targets.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
                targets_one_hot = targets_flat.float()
            else:
                targets_flat = targets.view(-1).long()
                targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes).float()
            
            TP = (inputs_flat * targets_one_hot).sum(dim=0)
            FP = (inputs_flat * (1 - targets_one_hot)).sum(dim=0)
            FN = ((1 - inputs_flat) * targets_one_hot).sum(dim=0)
            
            tversky_scores = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
            
            return (1 - tversky_scores).mean()


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5, focal_weight=0.0, 
                 smooth=1e-6, from_logits=True, num_classes=2, 
                 clamp_min=-10.0, clamp_max=10.0):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.from_logits = from_logits
        self.num_classes = num_classes
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        
        self.dice_loss = DiceLoss(smooth=smooth, from_logits=False, num_classes=num_classes)
        self.focal_loss = FocalLoss(from_logits=False, num_classes=num_classes)
    
    def forward(self, inputs, targets):
        if self.from_logits:
            inputs = torch.clamp(inputs, min=self.clamp_min, max=self.clamp_max)
            
            if self.num_classes == 1:
                probs = torch.sigmoid(inputs)
                
                targets_bce = targets.float()
                bce = F.binary_cross_entropy_with_logits(inputs, targets_bce)
            else:
                probs = F.softmax(inputs, dim=1)
                
                if targets.dim() == 4 and targets.size(1) == 1:
                    targets_bce = targets.squeeze(1).long()
                elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                    targets_bce = targets.argmax(dim=1)
                elif targets.dim() == 4:
                    targets_bce = targets.squeeze(1).long()
                else:
                    targets_bce = targets.long()
                
                log_probs = F.log_softmax(inputs, dim=1)
                bce = F.nll_loss(log_probs, targets_bce)
        else:
            probs = inputs
            if self.num_classes == 1:
                targets_bce = targets.float()
                probs_clamped = torch.clamp(probs, 1e-7, 1 - 1e-7)
                bce = F.binary_cross_entropy(probs_clamped, targets_bce)
            else:
                if targets.dim() == 4 and targets.size(1) == 1:
                    targets_bce = targets.squeeze(1).long()
                elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                    targets_bce = targets.argmax(dim=1)
                elif targets.dim() == 4:
                    targets_bce = targets.squeeze(1).long()
                else:
                    targets_bce = targets.long()
                
                probs_clamped = torch.clamp(probs, 1e-7, 1 - 1e-7)
                log_probs = torch.log(probs_clamped)
                bce = F.nll_loss(log_probs, targets_bce)
        
        dice = self.dice_loss(probs, targets)
        
        loss = self.bce_weight * bce + self.dice_weight * dice
        
        if self.focal_weight > 0:
            focal = self.focal_loss(probs, targets)
            loss = loss + self.focal_weight * focal
        
        return loss


def get_loss_function(loss_type='dice', **kwargs):
    if loss_type == 'dice':
        return DiceLoss(**kwargs)
    elif loss_type == 'focal':
        return FocalLoss(**kwargs)
    elif loss_type == 'tversky':
        return TverskyLoss(**kwargs)
    elif loss_type == 'combined':
        return CombinedLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
