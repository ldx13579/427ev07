import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List, Any


try:
    from scipy.ndimage import label as ndimage_label
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not installed. Connected component analysis will be disabled.")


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


def batch_compute_shape_features(
    targets: torch.Tensor,
    num_classes: int = 2,
    device: Optional[torch.device] = None
) -> Dict[str, torch.Tensor]:
    """
    在损失函数外部预计算目标形状特征。
    
    Args:
        targets: Ground truth 掩膜
        num_classes: 类别数
        device: 计算设备
    
    Returns:
        形状特征字典，可直接传入 ShapePriorLoss
    """
    if device is None:
        device = targets.device
    
    calculator = SpatialMomentsCalculator()
    
    if num_classes == 1:
        target_mask = (targets > 0.5).float()
    else:
        if targets.dim() == 4 and targets.size(1) == 1:
            target_mask = (targets > 0.5).float()
        elif targets.dim() == 4 and targets.size(1) == num_classes:
            target_mask = targets[:, 1:2, :, :] if num_classes == 2 else targets.sum(dim=1, keepdim=True)
        else:
            target_mask = (targets.unsqueeze(1) > 0.5).float()
    
    features = calculator.compute_shape_features(target_mask)
    
    return features


class ConnectedComponentAnalyzer:
    """
    连通域分析器 - 用于按每个独立区域计算匹配指标。
    注意：此操作不可微，仅用于评估阶段。
    """
    
    def __init__(self, 
                 iou_threshold: float = 0.5,
                 small_nodule_threshold_pixels: int = 50,
                 connectivity: int = 2):
        self.iou_threshold = iou_threshold
        self.small_nodule_threshold = small_nodule_threshold_pixels
        self.connectivity = connectivity
    
    def _label_connected_components(self, mask: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        使用 scipy 进行连通域标记。
        
        Args:
            mask: 二值掩膜 (H, W) 或 (B, H, W)
        
        Returns:
            labeled_mask: 标记后的掩膜，每个连通域有唯一整数ID
            num_components: 连通域数量
        """
        if not HAS_SCIPY:
            raise RuntimeError("scipy is required for connected component analysis")
        
        if mask.ndim == 2:
            mask = mask[np.newaxis, ...]
        
        batch_size = mask.shape[0]
        labeled_mask = np.zeros_like(mask, dtype=np.int32)
        total_components = 0
        
        structure = np.ones((3, 3), dtype=np.int32) if self.connectivity == 2 else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        
        for i in range(batch_size):
            labeled, num = ndimage_label(mask[i] > 0.5, structure=structure)
            labeled_mask[i] = labeled
            total_components += num
        
        return labeled_mask, total_components
    
    def _extract_instance_properties(self, 
                                     labeled_mask: np.ndarray, 
                                     num_labels: int) -> List[Dict[str, Any]]:
        """
        提取每个连通域的属性。
        """
        instances = []
        
        for label_idx in range(1, num_labels + 1):
            instance_mask = (labeled_mask == label_idx)
            area = instance_mask.sum()
            
            if area == 0:
                continue
            
            coords = np.where(instance_mask)
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            centroid_y = (y_min + y_max) / 2.0
            centroid_x = (x_min + x_max) / 2.0
            
            bbox_height = y_max - y_min + 1
            bbox_width = x_max - x_min + 1
            
            is_small = area < self.small_nodule_threshold
            
            equivalent_diameter = 2 * np.sqrt(area / np.pi)
            
            instances.append({
                'label': label_idx,
                'area': float(area),
                'centroid': (float(centroid_y), float(centroid_x)),
                'bbox': (int(y_min), int(x_min), int(y_max), int(x_max)),
                'bbox_size': (float(bbox_height), float(bbox_width)),
                'is_small': is_small,
                'equivalent_diameter': float(equivalent_diameter),
                'mask': instance_mask
            })
        
        return instances
    
    def match_instances(self, 
                        pred_instances: List[Dict], 
                        target_instances: List[Dict],
                        pred_mask: np.ndarray,
                        target_mask: np.ndarray) -> Tuple[List[Tuple], List[Dict], List[Dict]]:
        """
        按 IoU 匹配预测和目标实例。
        
        Returns:
            matched_pairs: 匹配的 (pred_idx, target_idx, iou) 列表
            unmatched_pred: 未匹配的预测实例（FP）
            unmatched_target: 未匹配的目标实例（FN）
        """
        num_pred = len(pred_instances)
        num_target = len(target_instances)
        
        iou_matrix = np.zeros((num_pred, num_target), dtype=np.float32)
        
        for i, pred_inst in enumerate(pred_instances):
            for j, target_inst in enumerate(target_instances):
                pred_inst_mask = pred_inst['mask']
                target_inst_mask = target_inst['mask']
                
                intersection = np.logical_and(pred_inst_mask, target_inst_mask).sum()
                union = np.logical_or(pred_inst_mask, target_inst_mask).sum()
                
                iou_matrix[i, j] = intersection / (union + 1e-8) if union > 0 else 0.0
        
        matched_pairs = []
        matched_pred = set()
        matched_target = set()
        
        sorted_indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]
        
        for i, j in sorted_indices:
            iou = iou_matrix[i, j]
            if iou >= self.iou_threshold and i not in matched_pred and j not in matched_target:
                matched_pairs.append((int(i), int(j), float(iou)))
                matched_pred.add(i)
                matched_target.add(j)
        
        unmatched_pred = [pred_instances[i] for i in range(num_pred) if i not in matched_pred]
        unmatched_target = [target_instances[j] for j in range(num_target) if j not in matched_target]
        
        return matched_pairs, unmatched_pred, unmatched_target
    
    def analyze_batch(self, 
                      pred_masks: torch.Tensor, 
                      target_masks: torch.Tensor,
                      from_logits: bool = True,
                      num_classes: int = 1) -> Dict[str, Any]:
        """
        分析一个 batch 的连通域匹配情况。
        
        Args:
            pred_masks: 预测掩膜或 logits
            target_masks: 目标掩膜
            from_logits: 是否从 logits 转换
            num_classes: 类别数
        
        Returns:
            包含匹配统计和实例级指标的字典
        """
        if from_logits:
            if num_classes == 1:
                pred_probs = torch.sigmoid(pred_masks)
                pred_binary = (pred_probs > 0.5).cpu().numpy()
            else:
                pred_probs = F.softmax(pred_masks, dim=1)
                if num_classes == 2:
                    pred_binary = (pred_probs[:, 1:2, :, :] > 0.5).cpu().numpy()
                else:
                    pred_binary = (pred_probs.argmax(dim=1, keepdim=True) > 0).cpu().numpy()
        else:
            pred_binary = pred_masks.cpu().numpy()
        
        if num_classes == 1:
            target_binary = (target_masks > 0.5).cpu().numpy()
        else:
            if target_masks.dim() == 4 and target_masks.size(1) == 1:
                target_binary = (target_masks > 0.5).cpu().numpy()
            elif target_masks.dim() == 4 and target_masks.size(1) == num_classes:
                if num_classes == 2:
                    target_binary = (target_masks[:, 1:2, :, :] > 0.5).cpu().numpy()
                else:
                    target_binary = (target_masks.argmax(dim=1, keepdim=True) > 0).cpu().numpy()
            else:
                target_binary = (target_masks.unsqueeze(1).cpu().numpy() > 0.5)
        
        batch_size = pred_binary.shape[0]
        
        total_matched = 0
        total_fp = 0
        total_fn = 0
        
        small_matched = 0
        small_fp = 0
        small_fn = 0
        
        large_matched = 0
        large_fp = 0
        large_fn = 0
        
        matched_ious = []
        small_matched_ious = []
        large_matched_ious = []
        
        for b in range(batch_size):
            pred_slice = pred_binary[b, 0] if pred_binary.ndim == 4 else pred_binary[b]
            target_slice = target_binary[b, 0] if target_binary.ndim == 4 else target_binary[b]
            
            labeled_pred, num_pred = self._label_connected_components(pred_slice)
            labeled_target, num_target = self._label_connected_components(target_slice)
            
            pred_instances = self._extract_instance_properties(labeled_pred, num_pred)
            target_instances = self._extract_instance_properties(labeled_target, num_target)
            
            matched_pairs, unmatched_pred, unmatched_target = self.match_instances(
                pred_instances, target_instances, pred_slice, target_slice
            )
            
            for pred_idx, target_idx, iou in matched_pairs:
                total_matched += 1
                matched_ious.append(iou)
                
                target_inst = target_instances[target_idx]
                if target_inst['is_small']:
                    small_matched += 1
                    small_matched_ious.append(iou)
                else:
                    large_matched += 1
                    large_matched_ious.append(iou)
            
            for fp_inst in unmatched_pred:
                total_fp += 1
                if fp_inst['is_small']:
                    small_fp += 1
                else:
                    large_fp += 1
            
            for fn_inst in unmatched_target:
                total_fn += 1
                if fn_inst['is_small']:
                    small_fn += 1
                else:
                    large_fn += 1
        
        def safe_div(a, b):
            return a / (b + 1e-8) if (a + b) > 0 else 0.0
        
        results = {
            'overall': {
                'tp': total_matched,
                'fp': total_fp,
                'fn': total_fn,
                'sensitivity': safe_div(total_matched, total_matched + total_fn),
                'precision': safe_div(total_matched, total_matched + total_fp),
                'f1': safe_div(2 * safe_div(total_matched, total_matched + total_fn) * safe_div(total_matched, total_matched + total_fp),
                               safe_div(total_matched, total_matched + total_fn) + safe_div(total_matched, total_matched + total_fp)),
                'mean_iou': np.mean(matched_ious) if matched_ious else 0.0,
                'matched_count': len(matched_ious)
            },
            'small_nodules': {
                'tp': small_matched,
                'fp': small_fp,
                'fn': small_fn,
                'sensitivity': safe_div(small_matched, small_matched + small_fn),
                'precision': safe_div(small_matched, small_matched + small_fp),
                'fpr': safe_div(small_fp, small_fp + (small_matched + small_fn)),
                'mean_iou': np.mean(small_matched_ious) if small_matched_ious else 0.0
            },
            'large_nodules': {
                'tp': large_matched,
                'fp': large_fp,
                'fn': large_fn,
                'sensitivity': safe_div(large_matched, large_matched + large_fn),
                'precision': safe_div(large_matched, large_matched + large_fp),
                'fpr': safe_div(large_fp, large_fp + (large_matched + large_fn)),
                'mean_iou': np.mean(large_matched_ious) if large_matched_ious else 0.0
            }
        }
        
        return results


class ShapePriorLoss(nn.Module):
    def __init__(self, 
                 num_classes: int = 2,
                 aspect_ratio_weight: float = 1.0,
                 circularity_weight: float = 1.0,
                 area_weight: float = 0.1,
                 min_area_threshold: float = 10.0,
                 smooth: float = 1e-6,
                 from_logits: bool = True):
        super(ShapePriorLoss, self).__init__()
        
        self.num_classes = num_classes
        self.aspect_ratio_weight = aspect_ratio_weight
        self.circularity_weight = circularity_weight
        self.area_weight = area_weight
        self.min_area_threshold = min_area_threshold
        self.smooth = smooth
        self.from_logits = from_logits
        
        self.moments_calc = SpatialMomentsCalculator(epsilon=smooth)
    
    def forward(self, 
                inputs: torch.Tensor, 
                targets: torch.Tensor,
                target_shape_features: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            inputs: 预测 logits 或概率
            targets: Ground truth 掩膜
            target_shape_features: 预计算的目标形状特征（从外部传入，避免重复计算）
        """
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
        target_area = target_shape_features['area']
        
        valid_mask = ((pred_area > self.min_area_threshold) | (target_area > self.min_area_threshold)).float()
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


class WeightedCrossEntropyLoss(nn.Module):
    """
    加权交叉熵损失 - 支持多分类，只在前景区域放大权重。
    
    关键特性：
    1. 多分类支持：对所有前景类别应用小目标权重
    2. 区域选择性：只在真实目标区域内放大权重，背景保持为1
    3. 类权重支持：额外支持 class_weights
    """
    
    def __init__(self,
                 num_classes: int = 2,
                 small_target_weight: float = 2.0,
                 small_target_threshold_pixels: int = 50,
                 class_weights: Optional[torch.Tensor] = None,
                 from_logits: bool = True,
                 smooth: float = 1e-6):
        super(WeightedCrossEntropyLoss, self).__init__()
        
        self.num_classes = num_classes
        self.small_target_weight = small_target_weight
        self.small_target_threshold = small_target_threshold_pixels
        self.class_weights = class_weights
        self.from_logits = from_logits
        self.smooth = smooth
    
    def _compute_foreground_weight_map(self, targets: torch.Tensor) -> torch.Tensor:
        """
        只在真实目标区域计算权重放大，背景保持为1。
        
        权重计算逻辑：
        - 背景区域（所有类别=0 的位置）：权重 = 1
        - 前景区域（目标类别 > 0 的位置）：
          - 如果是小目标（面积 < 阈值）：权重 = small_target_weight
          - 如果是大目标：权重 = 1
        
        多分类时：所有前景类别都应用此规则
        """
        batch_size = targets.size(0)
        device = targets.device
        
        if self.num_classes == 1:
            target_mask = (targets > 0.5).float()
            areas = target_mask.sum(dim=(2, 3)).squeeze(1) if target_mask.dim() == 4 else target_mask.sum()
            
            is_small = (areas > 0) & (areas < self.small_target_threshold)
            
            weight_map = torch.ones_like(target_mask)
            
            for i in range(batch_size):
                if is_small[i] if batch_size > 1 else is_small:
                    weight_map[i] = self.small_target_weight
            
            return weight_map
        
        else:
            if targets.dim() == 4 and targets.size(1) == 1:
                target_indices = targets.squeeze(1).long()
            elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                target_indices = targets.argmax(dim=1).long()
            else:
                target_indices = targets.long()
            
            weight_map = torch.ones(
                (batch_size, 1) + target_indices.shape[1:],
                device=device,
                dtype=torch.float32
            )
            
            for i in range(batch_size):
                sample_target = target_indices[i]
                
                for cls in range(1, self.num_classes):
                    cls_mask = (sample_target == cls)
                    cls_area = cls_mask.sum().item()
                    
                    if cls_area > 0 and cls_area < self.small_target_threshold:
                        weight_map[i, 0, cls_mask] = self.small_target_weight
            
            return weight_map
    
    def forward(self,
                inputs: torch.Tensor,
                targets: torch.Tensor,
                return_components: bool = False) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Args:
            inputs: 预测 logits (B, C, H, W) 或 (B, 1, H, W) 二分类
            targets: 目标掩膜或类别索引
            return_components: 是否返回损失组件
        """
        batch_size = inputs.size(0)
        
        weight_map = self._compute_foreground_weight_map(targets)
        
        if self.from_logits:
            if self.num_classes == 1:
                targets_flat = targets.float()
                
                weight_flat = weight_map.view(-1)
                
                bce_loss = F.binary_cross_entropy_with_logits(
                    inputs, targets_flat,
                    weight=weight_map,
                    reduction='none'
                )
                
                weighted_loss = (bce_loss * weight_map).sum() / (weight_map.sum() + self.smooth)
                
            else:
                if targets.dim() == 4 and targets.size(1) == 1:
                    target_indices = targets.squeeze(1).long()
                elif targets.dim() == 4 and targets.size(1) == self.num_classes:
                    target_indices = targets.argmax(dim=1).long()
                else:
                    target_indices = targets.long()
                
                log_probs = F.log_softmax(inputs, dim=1)
                
                weight_map_expanded = weight_map.expand_as(inputs[:, :1, :, :])
                
                nll_loss = F.nll_loss(
                    log_probs, target_indices,
                    weight=self.class_weights,
                    reduction='none'
                )
                
                weight_flat = weight_map_expanded.squeeze(1).view_as(nll_loss)
                
                weighted_loss = (nll_loss * weight_flat).sum() / (weight_flat.sum() + self.smooth)
        else:
            if self.num_classes == 1:
                probs_clamped = torch.clamp(inputs, 1e-7, 1 - 1e-7)
                targets_flat = targets.float()
                
                bce_loss = F.binary_cross_entropy(
                    probs_clamped, targets_flat,
                    weight=weight_map,
                    reduction='none'
                )
                
                weighted_loss = (bce_loss * weight_map).sum() / (weight_map.sum() + self.smooth)
            else:
                if targets.dim() == 4 and targets.size(1) == 1:
                    target_indices = targets.squeeze(1).long()
                else:
                    target_indices = targets.long()
                
                probs_clamped = torch.clamp(inputs, 1e-7, 1 - 1e-7)
                log_probs = torch.log(probs_clamped)
                
                weight_map_expanded = weight_map.expand_as(inputs[:, :1, :, :])
                
                nll_loss = F.nll_loss(
                    log_probs, target_indices,
                    weight=self.class_weights,
                    reduction='none'
                )
                
                weight_flat = weight_map_expanded.squeeze(1).view_as(nll_loss)
                
                weighted_loss = (nll_loss * weight_flat).sum() / (weight_flat.sum() + self.smooth)
        
        components = None
        if return_components:
            foreground_mask = (weight_map > 1.0).float()
            components = {
                'weighted_loss': weighted_loss.detach(),
                'small_target_weight': self.small_target_weight,
                'foreground_weighted_pixels': foreground_mask.sum().item(),
                'total_pixels': weight_map.numel()
            }
        
        return weighted_loss, components


class NoduleSizeAwareLossV2(nn.Module):
    """
    改进版本的小结节感知损失：
    1. 使用 WeightedCrossEntropyLoss 替代简单 BCE
    2. 只在前景区域放大权重，背景保持为1
    3. 支持多分类场景
    4. 支持外部传入预计算的形状特征
    """
    
    def __init__(self,
                 num_classes: int = 2,
                 dice_weight: float = 0.5,
                 ce_weight: float = 0.3,
                 shape_weight: float = 0.2,
                 small_target_weight: float = 2.0,
                 small_target_threshold_pixels: int = 50,
                 class_weights: Optional[torch.Tensor] = None,
                 aspect_ratio_weight: float = 1.0,
                 circularity_weight: float = 1.0,
                 area_weight: float = 0.1,
                 smooth: float = 1e-6,
                 from_logits: bool = True):
        super(NoduleSizeAwareLossV2, self).__init__()
        
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.shape_weight = shape_weight
        self.small_target_weight = small_target_weight
        self.small_target_threshold = small_target_threshold_pixels
        self.smooth = smooth
        self.from_logits = from_logits
        
        self.ce_loss = WeightedCrossEntropyLoss(
            num_classes=num_classes,
            small_target_weight=small_target_weight,
            small_target_threshold_pixels=small_target_threshold_pixels,
            class_weights=class_weights,
            from_logits=from_logits,
            smooth=smooth
        )
        
        if shape_weight > 0:
            self.shape_loss = ShapePriorLoss(
                num_classes=num_classes,
                aspect_ratio_weight=aspect_ratio_weight,
                circularity_weight=circularity_weight,
                area_weight=area_weight,
                min_area_threshold=small_target_threshold_pixels / 5.0,
                smooth=smooth,
                from_logits=False
            )
        else:
            self.shape_loss = None
    
    def _compute_dice_loss(self, 
                            probs: torch.Tensor, 
                            targets: torch.Tensor, 
                            weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算 Dice 损失，支持可选的权重。
        """
        if self.num_classes == 1:
            probs_flat = probs.view(-1)
            
            if targets.dim() == 4 and targets.size(1) == 1:
                targets_flat = targets.view(-1).float()
            else:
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
            probs_flat = probs.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
            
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
    
    def forward(self,
                inputs: torch.Tensor,
                targets: torch.Tensor,
                target_shape_features: Optional[Dict[str, torch.Tensor]] = None,
                return_components: bool = False) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Args:
            inputs: 预测 logits 或概率
            targets: Ground truth 掩膜
            target_shape_features: 预计算的形状特征（从外部传入，避免重复计算）
            return_components: 是否返回损失组件
        """
        if self.from_logits:
            if self.num_classes == 1:
                probs = torch.sigmoid(inputs)
            else:
                probs = F.softmax(inputs, dim=1)
        else:
            probs = inputs
        
        ce_loss, ce_components = self.ce_loss(inputs if self.from_logits else probs, targets, return_components=True)
        
        weight_map = self.ce_loss._compute_foreground_weight_map(targets)
        
        dice_loss = self._compute_dice_loss(probs, targets, weights=weight_map)
        
        total_loss = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        
        shape_loss_val = 0.0
        if self.shape_weight > 0 and self.shape_loss is not None:
            shape_loss_val, shape_components = self.shape_loss(
                probs, targets,
                target_shape_features=target_shape_features
            )
            total_loss = total_loss + self.shape_weight * shape_loss_val
        
        components = None
        if return_components:
            components = {
                'ce_loss': ce_loss.detach(),
                'dice_loss': dice_loss.detach(),
                'total_loss': total_loss.detach(),
                'small_target_weight': self.small_target_weight,
            }
            
            if ce_components:
                components.update(ce_components)
            
            if self.shape_weight > 0:
                components['shape_loss'] = shape_loss_val.detach() if isinstance(shape_loss_val, torch.Tensor) else shape_loss_val
        
        return total_loss, components


class InstanceLevelMetrics:
    """
    实例级别的评估指标 - 使用连通域分析。
    按每个独立区域计算匹配，适合多结节场景。
    """
    
    def __init__(self,
                 num_classes: int = 2,
                 small_nodule_threshold_pixels: int = 50,
                 iou_threshold: float = 0.5,
                 connectivity: int = 2):
        self.num_classes = num_classes
        self.small_nodule_threshold = small_nodule_threshold_pixels
        self.iou_threshold = iou_threshold
        
        self.analyzer = ConnectedComponentAnalyzer(
            iou_threshold=iou_threshold,
            small_nodule_threshold_pixels=small_nodule_threshold_pixels,
            connectivity=connectivity
        )
        
        self.reset()
    
    def reset(self):
        self.total_stats = {
            'tp': 0, 'fp': 0, 'fn': 0,
            'ious': []
        }
        self.small_stats = {
            'tp': 0, 'fp': 0, 'fn': 0,
            'ious': []
        }
        self.large_stats = {
            'tp': 0, 'fp': 0, 'fn': 0,
            'ious': []
        }
    
    def update(self,
               preds: torch.Tensor,
               targets: torch.Tensor,
               from_logits: bool = True):
        """
        更新统计。
        """
        if not HAS_SCIPY:
            print("Warning: scipy not installed. Skipping connected component analysis.")
            return
        
        results = self.analyzer.analyze_batch(
            preds, targets,
            from_logits=from_logits,
            num_classes=self.num_classes
        )
        
        self.total_stats['tp'] += results['overall']['tp']
        self.total_stats['fp'] += results['overall']['fp']
        self.total_stats['fn'] += results['overall']['fn']
        if results['overall']['mean_iou'] > 0:
            self.total_stats['ious'].append(results['overall']['mean_iou'])
        
        self.small_stats['tp'] += results['small_nodules']['tp']
        self.small_stats['fp'] += results['small_nodules']['fp']
        self.small_stats['fn'] += results['small_nodules']['fn']
        if results['small_nodules']['mean_iou'] > 0:
            self.small_stats['ious'].append(results['small_nodules']['mean_iou'])
        
        self.large_stats['tp'] += results['large_nodules']['tp']
        self.large_stats['fp'] += results['large_nodules']['fp']
        self.large_stats['fn'] += results['large_nodules']['fn']
        if results['large_nodules']['mean_iou'] > 0:
            self.large_stats['ious'].append(results['large_nodules']['mean_iou'])
    
    def compute(self) -> Dict:
        """
        计算最终指标。
        """
        def safe_div(a, b):
            return a / (b + 1e-8) if (a + b) > 0 else 0.0
        
        def compute_stats(stats):
            sensitivity = safe_div(stats['tp'], stats['tp'] + stats['fn'])
            precision = safe_div(stats['tp'], stats['tp'] + stats['fp'])
            f1 = safe_div(2 * sensitivity * precision, sensitivity + precision)
            fpr = safe_div(stats['fp'], stats['fp'] + (stats['tp'] + stats['fn']))
            mean_iou = np.mean(stats['ious']) if stats['ious'] else 0.0
            
            return {
                'sensitivity': sensitivity,
                'precision': precision,
                'f1': f1,
                'fpr': fpr,
                'mean_iou': mean_iou,
                'tp': stats['tp'],
                'fp': stats['fp'],
                'fn': stats['fn']
            }
        
        return {
            'overall': compute_stats(self.total_stats),
            'small_nodules': compute_stats(self.small_stats),
            'large_nodules': compute_stats(self.large_stats)
        }


def get_advanced_loss(loss_type: str = 'size_aware_v2', **kwargs):
    if loss_type == 'shape_prior':
        return ShapePriorLoss(**kwargs)
    elif loss_type == 'weighted_ce':
        return WeightedCrossEntropyLoss(**kwargs)
    elif loss_type == 'size_aware_v2':
        return NoduleSizeAwareLossV2(**kwargs)
    else:
        raise ValueError(f"Unknown advanced loss type: {loss_type}")
