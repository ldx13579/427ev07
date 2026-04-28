import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional


class SpatialMomentsCalculator:
    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon
    
    def compute_centroid(self, mask: torch.Tensor) -> torch.Tensor:
        batch_size, _, h, w = mask.shape
        device = mask.device
        
        y_coords = torch.linspace(-1, 1, h, device=device).view(1, 1, h, 1)
        x_coords = torch.linspace(-1, 1, w, device=device).view(1, 1, 1, w)
        
        mask_sum = mask.sum(dim=(2, 3), keepdim=True) + self.epsilon
        
        c_y = (mask * y_coords).sum(dim=(2, 3), keepdim=True) / mask_sum
        c_x = (mask * x_coords).sum(dim=(2, 3), keepdim=True) / mask_sum
        
        return torch.cat([c_x, c_y], dim=1)
    
    def compute_central_moments(self, mask: torch.Tensor, centroid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, h, w = mask.shape
        device = mask.device
        
        y_coords = torch.linspace(-1, 1, h, device=device).view(1, 1, h, 1)
        x_coords = torch.linspace(-1, 1, w, device=device).view(1, 1, 1, w)
        
        c_x = centroid[:, 0:1, :, :]
        c_y = centroid[:, 1:2, :, :]
        
        y_centered = y_coords - c_y
        x_centered = x_coords - c_x
        
        m20 = (mask * x_centered.pow(2)).sum(dim=(2, 3))
        m02 = (mask * y_centered.pow(2)).sum(dim=(2, 3))
        m11 = (mask * x_centered * y_centered).sum(dim=(2, 3))
        
        return m20, m02, m11
    
    def compute_shape_features(self, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, channels, h, w = mask.shape
        
        if channels > 1:
            mask = mask[:, 1:2, :, :] if channels == 2 else mask.sum(dim=1, keepdim=True)
        
        mask_sum = mask.sum(dim=(2, 3), keepdim=True) + self.epsilon
        area = mask_sum.squeeze(-1).squeeze(-1)
        
        centroid = self.compute_centroid(mask)
        m20, m02, m11 = self.compute_central_moments(mask, centroid)
        
        cov_matrix = torch.stack([
            torch.stack([m20, m11], dim=-1),
            torch.stack([m11, m02], dim=-1)
        ], dim=-1)
        
        cov_matrix = cov_matrix / (mask_sum.squeeze(-1).squeeze(-1).unsqueeze(-1).unsqueeze(-1) + self.epsilon)
        
        eigenvalues = self._compute_eigenvalues_approx(cov_matrix)
        eigenvalues = torch.abs(eigenvalues) + self.epsilon
        
        lambda1 = eigenvalues[:, 0]
        lambda2 = eigenvalues[:, 1]
        
        aspect_ratio = torch.sqrt(lambda1 / (lambda2 + self.epsilon))
        
        circularity = (4 * torch.prod(eigenvalues, dim=1) + self.epsilon) / (
            (lambda1 + lambda2).pow(2) + self.epsilon
        )
        
        bounding_box_size = self._compute_bounding_box_size(mask)
        bbox_aspect_ratio = bounding_box_size[:, 0] / (bounding_box_size[:, 1] + self.epsilon)
        
        return {
            'area': area,
            'centroid': centroid.squeeze(-1).squeeze(-1),
            'm20': m20,
            'm02': m02,
            'm11': m11,
            'eigenvalues': eigenvalues,
            'aspect_ratio': aspect_ratio,
            'circularity': circularity,
            'bbox_size': bounding_box_size,
            'bbox_aspect_ratio': bbox_aspect_ratio
        }
    
    def _compute_eigenvalues_approx(self, cov_matrix: torch.Tensor) -> torch.Tensor:
        batch_size = cov_matrix.shape[0]
        
        a = cov_matrix[:, 0, 0]
        b = cov_matrix[:, 0, 1]
        c = cov_matrix[:, 1, 1]
        
        trace = a + c
        determinant = a * c - b.pow(2)
        
        sqrt_term = torch.sqrt(trace.pow(2) / 4 - determinant + self.epsilon)
        
        lambda1 = trace / 2 + sqrt_term
        lambda2 = trace / 2 - sqrt_term
        
        return torch.stack([lambda1, lambda2], dim=-1)
    
    def _compute_bounding_box_size(self, mask: torch.Tensor) -> torch.Tensor:
        batch_size, _, h, w = mask.shape
        device = mask.device
        
        y_projection = mask.sum(dim=3) > 0
        x_projection = mask.sum(dim=2) > 0
        
        y_coords = torch.arange(h, device=device).view(1, 1, h)
        x_coords = torch.arange(w, device=device).view(1, 1, w)
        
        y_projection_float = y_projection.float()
        x_projection_float = x_projection.float()
        
        y_min = torch.argmax(y_projection_float, dim=-1)
        y_max = h - 1 - torch.argmax(torch.flip(y_projection_float, dims=[-1]), dim=-1)
        
        x_min = torch.argmax(x_projection_float, dim=-1)
        x_max = w - 1 - torch.argmax(torch.flip(x_projection_float, dims=[-1]), dim=-1)
        
        y_mask_empty = (y_projection.sum(dim=-1) == 0)
        x_mask_empty = (x_projection.sum(dim=-1) == 0)
        
        y_min[y_mask_empty.squeeze(1)] = 0
        y_max[y_mask_empty.squeeze(1)] = 0
        x_min[x_mask_empty.squeeze(1)] = 0
        x_max[x_mask_empty.squeeze(1)] = 0
        
        height = (y_max - y_min + 1).float().squeeze(1)
        width = (x_max - x_min + 1).float().squeeze(1)
        
        return torch.stack([width, height], dim=-1)


class ShapePriorLoss(nn.Module):
    def __init__(self, 
                 num_classes: int = 2,
                 aspect_ratio_weight: float = 1.0,
                 circularity_weight: float = 1.0,
                 area_weight: float = 0.1,
                 target_aspect_ratio: float = 1.0,
                 target_circularity: float = 0.8,
                 min_area_threshold: float = 10.0,
                 smooth: float = 1e-6,
                 from_logits: bool = True):
        super(ShapePriorLoss, self).__init__()
        
        self.num_classes = num_classes
        self.aspect_ratio_weight = aspect_ratio_weight
        self.circularity_weight = circularity_weight
        self.area_weight = area_weight
        self.target_aspect_ratio = target_aspect_ratio
        self.target_circularity = target_circularity
        self.min_area_threshold = min_area_threshold
        self.smooth = smooth
        self.from_logits = from_logits
        
        self.moments_calc = SpatialMomentsCalculator(epsilon=smooth)
    
    def forward(self, 
                inputs: torch.Tensor, 
                targets: torch.Tensor,
                target_shape_features: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.from_logits:
            if self.num_classes == 1:
                pred_probs = torch.sigmoid(inputs)
            else:
                pred_probs = F.softmax(inputs, dim=1)
        else:
            pred_probs = inputs
        
        if self.num_classes == 1:
            pred_mask = pred_probs
            target_mask = (targets > 0.5).float()
        else:
            pred_mask = pred_probs[:, 1:2, :, :] if self.num_classes == 2 else pred_probs.sum(dim=1, keepdim=True)
            if targets.dim() == 4 and targets.size(1) == 1:
                target_mask = (targets > 0.5).float()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                target_mask = targets[:, 1:2, :, :] if self.num_classes == 2 else targets.sum(dim=1, keepdim=True)
            else:
                target_mask = (targets.unsqueeze(1) > 0.5).float()
        
        if target_shape_features is None:
            target_shape_features = self.moments_calc.compute_shape_features(target_mask)
        
        pred_shape_features = self.moments_calc.compute_shape_features(pred_mask)
        
        pred_area = pred_shape_features['area']
        valid_mask = (pred_area > self.min_area_threshold).float()
        valid_count = valid_mask.sum() + self.smooth
        
        target_ar = target_shape_features['bbox_aspect_ratio']
        pred_ar = pred_shape_features['bbox_aspect_ratio']
        
        target_ar_adjusted = torch.where(
            target_ar < 1.0,
            1.0 / (target_ar + self.smooth),
            target_ar
        )
        pred_ar_adjusted = torch.where(
            pred_ar < 1.0,
            1.0 / (pred_ar + self.smooth),
            pred_ar
        )
        
        ar_loss = F.l1_loss(pred_ar_adjusted, target_ar_adjusted, reduction='none')
        ar_loss = (ar_loss * valid_mask).sum() / valid_count
        
        target_circ = target_shape_features['circularity']
        pred_circ = pred_shape_features['circularity']
        
        circ_loss = F.mse_loss(pred_circ, target_circ, reduction='none')
        circ_loss = (circ_loss * valid_mask).sum() / valid_count
        
        target_area = target_shape_features['area']
        area_loss = F.l1_loss(torch.log(pred_area + self.smooth), 
                               torch.log(target_area + self.smooth), 
                               reduction='none')
        area_loss = (area_loss * valid_mask).sum() / valid_count
        
        total_shape_loss = (
            self.aspect_ratio_weight * ar_loss +
            self.circularity_weight * circ_loss +
            self.area_weight * area_loss
        )
        
        loss_components = {
            'aspect_ratio_loss': ar_loss.detach(),
            'circularity_loss': circ_loss.detach(),
            'area_loss': area_loss.detach(),
            'total_shape_loss': total_shape_loss.detach()
        }
        
        return total_shape_loss, loss_components


class NoduleSizeAwareLoss(nn.Module):
    def __init__(self,
                 num_classes: int = 2,
                 dice_weight: float = 0.5,
                 bce_weight: float = 0.3,
                 shape_weight: float = 0.2,
                 small_nodule_weight: float = 2.0,
                 small_nodule_threshold_pixels: int = 50,
                 smooth: float = 1e-6,
                 from_logits: bool = True):
        super(NoduleSizeAwareLoss, self).__init__()
        
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.shape_weight = shape_weight
        self.small_nodule_weight = small_nodule_weight
        self.small_nodule_threshold = small_nodule_threshold_pixels
        self.smooth = smooth
        self.from_logits = from_logits
        
        self.moments_calc = SpatialMomentsCalculator(epsilon=smooth)
    
    def _compute_dice_loss(self, inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        if self.from_logits:
            if self.num_classes == 1:
                probs = torch.sigmoid(inputs)
            else:
                probs = F.softmax(inputs, dim=1)
        else:
            probs = inputs
        
        if self.num_classes == 1:
            probs_flat = probs.view(-1)
            targets_flat = targets.view(-1).float()
            
            if weights is not None:
                weights_flat = weights.view(-1)
                intersection = (probs_flat * targets_flat * weights_flat).sum()
                union = (probs_flat * weights_flat).sum() + (targets_flat * weights_flat).sum()
            else:
                intersection = (probs_flat * targets_flat).sum()
                union = probs_flat.sum() + targets_flat.sum()
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            return 1 - dice
        else:
            if probs.dim() == 4:
                probs_flat = probs.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
            else:
                probs_flat = probs.view(-1, self.num_classes)
            
            if targets.dim() == 4 and targets.size(1) == 1:
                targets_flat = targets.view(-1).long()
                targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes).float()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                targets_flat = targets.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
                targets_one_hot = targets_flat.float()
            else:
                targets_flat = targets.view(-1).long()
                targets_one_hot = F.one_hot(targets_flat, num_classes=self.num_classes).float()
            
            if weights is not None:
                weights_flat = weights.view(-1, 1)
                intersection = (probs_flat * targets_one_hot * weights_flat).sum(dim=0)
                union = (probs_flat * weights_flat).sum(dim=0) + (targets_one_hot * weights_flat).sum(dim=0)
            else:
                intersection = (probs_flat * targets_one_hot).sum(dim=0)
                union = probs_flat.sum(dim=0) + targets_one_hot.sum(dim=0)
            
            dice_scores = (2.0 * intersection + self.smooth) / (union + self.smooth)
            return (1 - dice_scores).mean()
    
    def _compute_weight_map(self, targets: torch.Tensor) -> torch.Tensor:
        batch_size = targets.size(0)
        device = targets.device
        
        if self.num_classes == 1:
            target_mask = (targets > 0.5).float()
        else:
            if targets.dim() == 4 and targets.size(1) == 1:
                target_mask = (targets > 0.5).float()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                target_mask = targets[:, 1:2, :, :] if self.num_classes == 2 else targets.sum(dim=1, keepdim=True)
            else:
                target_mask = (targets.unsqueeze(1) > 0.5).float()
        
        areas = target_mask.sum(dim=(2, 3)).squeeze(1)
        
        is_small_nodule = (areas > 0) & (areas < self.small_nodule_threshold)
        
        weight_map = torch.ones_like(target_mask)
        
        for i in range(batch_size):
            if is_small_nodule[i]:
                weight_map[i] = self.small_nodule_weight
        
        return weight_map, areas, is_small_nodule
    
    def forward(self, 
                inputs: torch.Tensor, 
                targets: torch.Tensor,
                return_components: bool = False) -> Tuple[torch.Tensor, Optional[Dict]]:
        weight_map, areas, is_small_nodule = self._compute_weight_map(targets)
        
        if self.from_logits:
            if self.num_classes == 1:
                bce = F.binary_cross_entropy_with_logits(
                    inputs, targets.float(), weight=weight_map, reduction='mean'
                )
            else:
                if targets.dim() == 4 and targets.size(1) == 1:
                    targets_flat = targets.squeeze(1).long()
                elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                    targets_flat = targets.argmax(dim=1).long()
                else:
                    targets_flat = targets.long()
                
                log_probs = F.log_softmax(inputs, dim=1)
                bce = F.nll_loss(log_probs, targets_flat, reduction='mean')
        else:
            if self.num_classes == 1:
                probs_clamped = torch.clamp(inputs, 1e-7, 1 - 1e-7)
                bce = F.binary_cross_entropy(
                    probs_clamped, targets.float(), weight=weight_map, reduction='mean'
                )
            else:
                if targets.dim() == 4 and targets.size(1) == 1:
                    targets_flat = targets.squeeze(1).long()
                else:
                    targets_flat = targets.long()
                
                probs_clamped = torch.clamp(inputs, 1e-7, 1 - 1e-7)
                log_probs = torch.log(probs_clamped)
                bce = F.nll_loss(log_probs, targets_flat, reduction='mean')
        
        dice_loss = self._compute_dice_loss(inputs, targets, weights=weight_map)
        
        total_loss = self.bce_weight * bce + self.dice_weight * dice_loss
        
        components = None
        if return_components:
            components = {
                'bce_loss': bce.detach(),
                'dice_loss': dice_loss.detach(),
                'small_nodule_count': is_small_nodule.sum().item(),
                'total_nodule_count': (areas > 0).sum().item(),
                'areas': areas.detach()
            }
        
        return total_loss, components


class NoduleDetectionMetrics:
    def __init__(self,
                 num_classes: int = 2,
                 small_nodule_threshold_pixels: int = 50,
                 iou_threshold: float = 0.5,
                 pixel_size_mm: float = 1.0):
        self.num_classes = num_classes
        self.small_nodule_threshold = small_nodule_threshold_pixels
        self.iou_threshold = iou_threshold
        self.pixel_size_mm = pixel_size_mm
        
        self.smooth = 1e-8
        self.reset()
    
    def reset(self):
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        
        self.small_tp = 0
        self.small_fp = 0
        self.small_fn = 0
        
        self.large_tp = 0
        self.large_fp = 0
        self.large_fn = 0
        
        self.dice_scores = []
        self.iou_scores = []
        
        self.small_dice = []
        self.large_dice = []
    
    def _compute_instance_iou(self, pred_mask: torch.Tensor, target_mask: torch.Tensor) -> float:
        intersection = (pred_mask * target_mask).sum().item()
        union = pred_mask.sum().item() + target_mask.sum().item() - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / (union + self.smooth)
    
    def _estimate_nodule_size(self, mask: torch.Tensor) -> Tuple[float, bool]:
        area = mask.sum().item()
        
        if area == 0:
            return 0.0, True
        
        equivalent_diameter_pixels = 2 * np.sqrt(area / np.pi)
        equivalent_diameter_mm = equivalent_diameter_pixels * self.pixel_size_mm
        
        is_small = area < self.small_nodule_threshold
        
        return equivalent_diameter_mm, is_small
    
    def update(self, 
               preds: torch.Tensor, 
               targets: torch.Tensor,
               from_logits: bool = True):
        batch_size = preds.size(0)
        
        if from_logits:
            if self.num_classes == 1:
                pred_probs = torch.sigmoid(preds)
                pred_masks = (pred_probs > 0.5).float()
            else:
                pred_probs = F.softmax(preds, dim=1)
                if self.num_classes == 2:
                    pred_masks = (pred_probs[:, 1:2, :, :] > 0.5).float()
                else:
                    pred_masks = (pred_probs.argmax(dim=1, keepdim=True) > 0).float()
        else:
            pred_masks = preds.float()
        
        if self.num_classes == 1:
            target_masks = (targets > 0.5).float()
        else:
            if targets.dim() == 4 and targets.size(1) == 1:
                target_masks = (targets > 0.5).float()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                if self.num_classes == 2:
                    target_masks = (targets[:, 1:2, :, :] > 0.5).float()
                else:
                    target_masks = (targets.argmax(dim=1, keepdim=True) > 0).float()
            else:
                target_masks = (targets.unsqueeze(1) > 0.5).float()
        
        for i in range(batch_size):
            pred_mask = pred_masks[i:i+1]
            target_mask = target_masks[i:i+1]
            
            pred_area = pred_mask.sum().item()
            target_area = target_mask.sum().item()
            
            _, is_small_pred = self._estimate_nodule_size(pred_mask)
            _, is_small_target = self._estimate_nodule_size(target_mask)
            
            iou = self._compute_instance_iou(pred_mask, target_mask)
            
            if target_area > 0:
                if iou >= self.iou_threshold:
                    self.total_tp += 1
                    if is_small_target:
                        self.small_tp += 1
                    else:
                        self.large_tp += 1
                else:
                    self.total_fn += 1
                    if is_small_target:
                        self.small_fn += 1
                    else:
                        self.large_fn += 1
            
            if pred_area > 0 and (iou < self.iou_threshold or target_area == 0):
                self.total_fp += 1
                if is_small_pred:
                    self.small_fp += 1
                else:
                    self.large_fp += 1
            
            if pred_area > 0 or target_area > 0:
                dice = self._compute_dice(pred_mask, target_mask)
                self.dice_scores.append(dice)
                self.iou_scores.append(iou)
                
                if is_small_target or (target_area == 0 and is_small_pred):
                    self.small_dice.append(dice)
                elif target_area > 0:
                    self.large_dice.append(dice)
    
    def _compute_dice(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum().item()
        union = pred_flat.sum().item() + target_flat.sum().item()
        
        if union == 0:
            return 1.0
        
        return (2.0 * intersection + self.smooth) / (union + self.smooth)
    
    def compute(self) -> Dict:
        def safe_div(a, b):
            return a / (b + self.smooth) if (a + b) > 0 else 0.0
        
        sensitivity = safe_div(self.total_tp, self.total_tp + self.total_fn)
        precision = safe_div(self.total_tp, self.total_tp + self.total_fp)
        f1 = safe_div(2 * sensitivity * precision, sensitivity + precision)
        
        small_sensitivity = safe_div(self.small_tp, self.small_tp + self.small_fn)
        small_precision = safe_div(self.small_tp, self.small_tp + self.small_fp)
        small_fpr = safe_div(self.small_fp, self.small_fp + (self.small_tp + self.small_fn))
        
        large_sensitivity = safe_div(self.large_tp, self.large_tp + self.large_fn)
        large_precision = safe_div(self.large_tp, self.large_tp + self.large_fp)
        large_fpr = safe_div(self.large_fp, self.large_fp + (self.large_tp + self.large_fn))
        
        avg_dice = np.mean(self.dice_scores) if self.dice_scores else 0.0
        avg_iou = np.mean(self.iou_scores) if self.iou_scores else 0.0
        
        avg_small_dice = np.mean(self.small_dice) if self.small_dice else 0.0
        avg_large_dice = np.mean(self.large_dice) if self.large_dice else 0.0
        
        return {
            'overall': {
                'sensitivity': sensitivity,
                'precision': precision,
                'f1': f1,
                'dice': avg_dice,
                'iou': avg_iou,
                'tp': self.total_tp,
                'fp': self.total_fp,
                'fn': self.total_fn
            },
            'small_nodules': {
                'sensitivity': small_sensitivity,
                'precision': small_precision,
                'fpr': small_fpr,
                'dice': avg_small_dice,
                'tp': self.small_tp,
                'fp': self.small_fp,
                'fn': self.small_fn
            },
            'large_nodules': {
                'sensitivity': large_sensitivity,
                'precision': large_precision,
                'fpr': large_fpr,
                'dice': avg_large_dice,
                'tp': self.large_tp,
                'fp': self.large_fp,
                'fn': self.large_fn
            }
        }


def get_shape_aware_loss(loss_type: str = 'size_aware', **kwargs):
    if loss_type == 'shape_prior':
        return ShapePriorLoss(**kwargs)
    elif loss_type == 'size_aware':
        return NoduleSizeAwareLoss(**kwargs)
    else:
        raise ValueError(f"Unknown shape-aware loss type: {loss_type}")
