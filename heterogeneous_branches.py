import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Dict

try:
    from scipy.ndimage import map_coordinates, gaussian_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from config import config
from unet import DoubleConv, Down, Up, OutConv


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, padding=padding, stride=stride,
            groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class LightweightDoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LightweightDoubleConv, self).__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class LightweightDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LightweightDown, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            LightweightDoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class LightweightUp(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LightweightUp, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = LightweightDoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class LightweightUNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=2, dropout_rate=0.0):
        super(LightweightUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.dropout_rate = dropout_rate
        
        self.inc = LightweightDoubleConv(n_channels, 16)
        self.down1 = LightweightDown(16, 32)
        self.down2 = LightweightDown(32, 64)
        self.down3 = LightweightDown(64, 128)
        self.down4 = LightweightDown(128, 256)
        
        self.up1 = LightweightUp(256, 128)
        self.up2 = LightweightUp(128, 64)
        self.up3 = LightweightUp(64, 32)
        self.up4 = LightweightUp(32, 16)
        
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        self.outc = OutConv(16, n_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, enable_dropout=False):
        if enable_dropout and self.dropout_rate > 0:
            self._apply_dropout_in_training()
        
        x1 = self.inc(x)
        x1 = self.dropout(x1)
        
        x2 = self.down1(x1)
        x2 = self.dropout(x2)
        
        x3 = self.down2(x2)
        x3 = self.dropout(x3)
        
        x4 = self.down3(x3)
        x4 = self.dropout(x4)
        
        x5 = self.down4(x4)
        x5 = self.dropout(x5)
        
        x = self.up1(x5, x4)
        x = self.dropout(x)
        
        x = self.up2(x, x3)
        x = self.dropout(x)
        
        x = self.up3(x, x2)
        x = self.dropout(x)
        
        x = self.up4(x, x1)
        x = self.dropout(x)
        
        logits = self.outc(x)
        return logits
    
    def _apply_dropout_in_training(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout2d) or isinstance(m, nn.Dropout):
                m.train()
    
    def predict(self, x):
        logits = self.forward(x)
        if self.n_classes == 1:
            return torch.sigmoid(logits)
        else:
            return F.softmax(logits, dim=1)


class DropoutUNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=2, dropout_rate=0.3):
        super(DropoutUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.dropout_rate = dropout_rate
        
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        
        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)
        
        self.dropout = nn.Dropout2d(dropout_rate)
        self.outc = OutConv(64, n_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, enable_dropout=False):
        original_mode = self.training
        
        if enable_dropout:
            self.train()
        
        x1 = self.inc(x)
        x1 = self.dropout(x1)
        
        x2 = self.down1(x1)
        x2 = self.dropout(x2)
        
        x3 = self.down2(x2)
        x3 = self.dropout(x3)
        
        x4 = self.down3(x3)
        x4 = self.dropout(x4)
        
        x5 = self.down4(x4)
        x5 = self.dropout(x5)
        
        x = self.up1(x5, x4)
        x = self.dropout(x)
        
        x = self.up2(x, x3)
        x = self.dropout(x)
        
        x = self.up3(x, x2)
        x = self.dropout(x)
        
        x = self.up4(x, x1)
        x = self.dropout(x)
        
        logits = self.outc(x)
        
        if enable_dropout and not original_mode:
            self.eval()
        
        return logits
    
    def predict(self, x):
        logits = self.forward(x)
        if self.n_classes == 1:
            return torch.sigmoid(logits)
        else:
            return F.softmax(logits, dim=1)


class HeterogeneousBranches(nn.Module):
    def __init__(self, n_channels=1, n_classes=2, dropout_rate=0.2):
        super(HeterogeneousBranches, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        self.standard_branch = DropoutUNet(
            n_channels=n_channels, 
            n_classes=n_classes, 
            dropout_rate=dropout_rate
        )
        
        self.lightweight_branch = LightweightUNet(
            n_channels=n_channels, 
            n_classes=n_classes,
            dropout_rate=dropout_rate
        )
    
    def forward(self, x, return_both=True, enable_dropout=False):
        standard_out = self.standard_branch(x, enable_dropout=enable_dropout)
        lightweight_out = self.lightweight_branch(x, enable_dropout=enable_dropout)
        
        if return_both:
            return standard_out, lightweight_out
        else:
            return standard_out
    
    def predict_standard(self, x):
        return self.standard_branch.predict(x)
    
    def predict_lightweight(self, x):
        return self.lightweight_branch.predict(x)


class KLConsistencyLoss(nn.Module):
    def __init__(self, temperature=1.0, reduction='mean', from_logits=True):
        super(KLConsistencyLoss, self).__init__()
        self.temperature = temperature
        self.reduction = reduction
        self.from_logits = from_logits
    
    def forward(self, logits_student, logits_teacher, target_mask=None):
        if self.from_logits:
            if logits_student.size(1) == 1:
                probs_student = torch.sigmoid(logits_student / self.temperature)
                probs_teacher = torch.sigmoid(logits_teacher / self.temperature)
                
                eps = 1e-7
                probs_student = torch.clamp(probs_student, eps, 1 - eps)
                probs_teacher = torch.clamp(probs_teacher, eps, 1 - eps)
                
                kl_div = (
                    probs_teacher * (torch.log(probs_teacher) - torch.log(probs_student)) +
                    (1 - probs_teacher) * (torch.log(1 - probs_teacher) - torch.log(1 - probs_student))
                )
            else:
                log_probs_student = F.log_softmax(logits_student / self.temperature, dim=1)
                probs_teacher = F.softmax(logits_teacher / self.temperature, dim=1)
                
                kl_div = F.kl_div(
                    log_probs_student, 
                    probs_teacher, 
                    reduction='none'
                ).sum(dim=1, keepdim=True)
        else:
            if logits_student.size(1) == 1:
                eps = 1e-7
                probs_student = torch.clamp(logits_student, eps, 1 - eps)
                probs_teacher = torch.clamp(logits_teacher, eps, 1 - eps)
                
                kl_div = (
                    probs_teacher * (torch.log(probs_teacher) - torch.log(probs_student)) +
                    (1 - probs_teacher) * (torch.log(1 - probs_teacher) - torch.log(1 - probs_student))
                )
            else:
                kl_div = F.kl_div(
                    torch.log(torch.clamp(logits_student, 1e-7, 1 - 1e-7)),
                    logits_teacher,
                    reduction='none'
                ).sum(dim=1, keepdim=True)
        
        kl_div = kl_div * (self.temperature ** 2)
        
        if target_mask is not None:
            kl_div = kl_div * target_mask.float()
            num_valid = target_mask.sum().clamp(min=1)
            kl_div = kl_div.sum() / num_valid
        else:
            if self.reduction == 'mean':
                kl_div = kl_div.mean()
            elif self.reduction == 'sum':
                kl_div = kl_div.sum()
        
        return kl_div


class BoundarySmoothLoss(nn.Module):
    def __init__(self, from_logits=True, num_classes=2, edge_weight=2.0):
        super(BoundarySmoothLoss, self).__init__()
        self.from_logits = from_logits
        self.num_classes = num_classes
        self.edge_weight = edge_weight
        
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        if num_classes == 2:
            self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
            self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
        else:
            self.register_buffer('sobel_x', sobel_x.unsqueeze(0).unsqueeze(0).repeat(num_classes, 1, 1, 1))
            self.register_buffer('sobel_y', sobel_y.unsqueeze(0).unsqueeze(0).repeat(num_classes, 1, 1, 1))
    
    def _get_edges(self, tensor):
        if tensor.size(1) == 1:
            edge_x = F.conv2d(tensor, self.sobel_x, padding=1)
            edge_y = F.conv2d(tensor, self.sobel_y, padding=1)
            edge_mag = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-8)
        else:
            edge_maps = []
            for c in range(tensor.size(1)):
                channel_map = tensor[:, c:c+1, :, :]
                edge_x = F.conv2d(channel_map, self.sobel_x, padding=1)
                edge_y = F.conv2d(channel_map, self.sobel_y, padding=1)
                edge_mag = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-8)
                edge_maps.append(edge_mag)
            edge_mag = torch.cat(edge_maps, dim=1)
        
        return edge_mag
    
    def forward(self, inputs, targets):
        if self.from_logits:
            if inputs.size(1) == 1:
                probs = torch.sigmoid(inputs)
            else:
                probs = F.softmax(inputs, dim=1)
        else:
            probs = inputs
        
        if targets.dim() == 4 and targets.size(1) == 1 and self.num_classes > 1:
            targets_onehot = torch.zeros(
                targets.size(0), self.num_classes, targets.size(2), targets.size(3),
                device=targets.device
            )
            targets_onehot.scatter_(1, targets.long(), 1)
            targets_probs = targets_onehot
        elif targets.dim() == 4 and targets.size(1) == self.num_classes:
            targets_probs = targets
        else:
            targets_probs = targets.float()
        
        pred_edges = self._get_edges(probs)
        target_edges = self._get_edges(targets_probs)
        
        edge_diff = torch.abs(pred_edges - target_edges)
        
        boundary_mask = (target_edges > 0.1).float()
        
        weighted_diff = edge_diff * (1 + (self.edge_weight - 1) * boundary_mask)
        
        return weighted_diff.mean()


class DiceWithBoundaryLoss(nn.Module):
    def __init__(
        self, 
        smooth=1e-6, 
        from_logits=True, 
        num_classes=2,
        boundary_weight=0.3,
        edge_weight=2.0
    ):
        super(DiceWithBoundaryLoss, self).__init__()
        self.smooth = smooth
        self.from_logits = from_logits
        self.num_classes = num_classes
        self.boundary_weight = boundary_weight
        
        self.boundary_loss = BoundarySmoothLoss(
            from_logits=False, 
            num_classes=num_classes,
            edge_weight=edge_weight
        )
    
    def _compute_dice_loss(self, probs, targets):
        if self.num_classes == 2 and probs.size(1) == 1:
            targets_f = targets.view(-1)
            probs_f = probs.view(-1)
            
            intersection = (targets_f * probs_f).sum()
            dice = (2. * intersection + self.smooth) / (
                targets_f.sum() + probs_f.sum() + self.smooth
            )
            return 1 - dice
        else:
            if targets.dim() == 4 and targets.size(1) == 1:
                targets = targets.squeeze(1).long()
            
            if targets.dim() == 3:
                batch_size = targets.size(0)
                target_flat = targets.view(-1)
                probs_flat = probs.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
                
                target_onehot = torch.zeros_like(probs_flat)
                target_onehot.scatter_(1, target_flat.unsqueeze(1), 1)
                
                intersection = (target_onehot * probs_flat).sum(dim=0)
                union = target_onehot.sum(dim=0) + probs_flat.sum(dim=0)
                
                dice = (2. * intersection + self.smooth) / (union + self.smooth)
                return 1 - dice.mean()
            else:
                intersection = (targets * probs).sum(dim=(2, 3))
                union = targets.sum(dim=(2, 3)) + probs.sum(dim=(2, 3))
                dice = (2. * intersection + self.smooth) / (union + self.smooth)
                return 1 - dice.mean()
    
    def forward(self, inputs, targets, return_components=False):
        if self.from_logits:
            if inputs.size(1) == 1:
                probs = torch.sigmoid(inputs)
            else:
                probs = F.softmax(inputs, dim=1)
        else:
            probs = inputs
        
        dice_loss = self._compute_dice_loss(probs, targets)
        
        if targets.dim() == 4 and targets.size(1) == 1 and self.num_classes > 1:
            targets_onehot = torch.zeros(
                targets.size(0), self.num_classes, targets.size(2), targets.size(3),
                device=targets.device
            )
            targets_onehot.scatter_(1, targets.long(), 1)
            targets_for_boundary = targets_onehot
        else:
            targets_for_boundary = targets
        
        boundary_loss_val = self.boundary_loss(probs, targets_for_boundary)
        
        total_loss = (1 - self.boundary_weight) * dice_loss + self.boundary_weight * boundary_loss_val
        
        if return_components:
            return total_loss, {
                'total_loss': total_loss.item(),
                'dice_loss': dice_loss.item(),
                'boundary_loss': boundary_loss_val.item()
            }
        
        return total_loss


class ElasticDeformation:
    def __init__(
        self, 
        alpha=1000, 
        sigma=30, 
        p=0.5,
        min_scale=0.8,
        max_scale=1.2
    ):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p
        self.min_scale = min_scale
        self.max_scale = max_scale
    
    def __call__(self, image, mask=None):
        if np.random.random() > self.p:
            if mask is not None:
                return image, mask
            return image
        
        use_scale = np.random.random() > 0.5
        
        if use_scale:
            image, mask = self._apply_scale(image, mask)
        
        if HAS_SCIPY:
            image, mask = self._apply_elastic_deformation(image, mask)
        
        if mask is not None:
            return image, mask
        return image
    
    def _apply_scale(self, image, mask=None):
        scale = np.random.uniform(self.min_scale, self.max_scale)
        
        if torch.is_tensor(image):
            h, w = image.shape[-2:]
            new_h, new_w = int(h * scale), int(w * scale)
            
            mode = 'bilinear' if image.dim() == 3 or image.dim() == 4 else 'nearest'
            resized = F.interpolate(
                image.unsqueeze(0) if image.dim() == 3 else image,
                size=(new_h, new_w),
                mode=mode,
                align_corners=False
            )
            
            if new_h > h or new_w > w:
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                image = resized[..., start_h:start_h+h, start_w:start_w+w]
            else:
                pad_h = h - new_h
                pad_w = w - new_w
                image = F.pad(
                    resized, 
                    (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2),
                    mode='constant', value=0
                )
            
            if image.dim() == 4 and image.size(0) == 1:
                image = image.squeeze(0)
            
            if mask is not None:
                resized_mask = F.interpolate(
                    mask.unsqueeze(0) if mask.dim() == 3 else mask,
                    size=(new_h, new_w),
                    mode='nearest'
                )
                
                if new_h > h or new_w > w:
                    start_h = (new_h - h) // 2
                    start_w = (new_w - w) // 2
                    mask = resized_mask[..., start_h:start_h+h, start_w:start_w+w]
                else:
                    pad_h = h - new_h
                    pad_w = w - new_w
                    mask = F.pad(
                        resized_mask,
                        (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2),
                        mode='constant', value=0
                    )
                
                if mask.dim() == 4 and mask.size(0) == 1:
                    mask = mask.squeeze(0)
        
        else:
            from scipy.ndimage import zoom
            
            image = image.squeeze()
            zoomed = zoom(image, scale, order=1)
            
            if scale > 1:
                start = (zoomed.shape[0] - image.shape[0]) // 2
                image = zoomed[start:start+image.shape[0], start:start+image.shape[1]]
            else:
                pad = (image.shape[0] - zoomed.shape[0]) // 2
                image = np.pad(zoomed, pad, mode='constant')
            
            image = image[np.newaxis, ...]
            
            if mask is not None:
                mask = mask.squeeze()
                zoomed_mask = zoom(mask, scale, order=0)
                
                if scale > 1:
                    start = (zoomed_mask.shape[0] - mask.shape[0]) // 2
                    mask = zoomed_mask[start:start+mask.shape[0], start:start+mask.shape[1]]
                else:
                    pad = (mask.shape[0] - zoomed_mask.shape[0]) // 2
                    mask = np.pad(zoomed_mask, pad, mode='constant')
                
                mask = mask[np.newaxis, ...]
        
        return image, mask
    
    def _apply_elastic_deformation(self, image, mask=None):
        is_tensor = torch.is_tensor(image)
        if is_tensor:
            device = image.device
            image_np = image.cpu().numpy()
            if mask is not None:
                mask_np = mask.cpu().numpy()
        else:
            image_np = image
            mask_np = mask
        
        if image_np.ndim == 3:
            image_np = image_np[0]
        
        shape = image_np.shape
        
        dx = gaussian_filter(
            (np.random.rand(*shape) * 2 - 1), 
            self.sigma, 
            mode="constant", 
            cval=0
        ) * self.alpha
        
        dy = gaussian_filter(
            (np.random.rand(*shape) * 2 - 1), 
            self.sigma, 
            mode="constant", 
            cval=0
        ) * self.alpha
        
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
        
        distorted_image = map_coordinates(image_np, indices, order=1, mode='reflect')
        distorted_image = distorted_image.reshape(shape)
        distorted_image = distorted_image[np.newaxis, ...]
        
        distorted_mask = None
        if mask_np is not None:
            if mask_np.ndim == 3:
                mask_np = mask_np[0]
            distorted_mask = map_coordinates(mask_np, indices, order=0, mode='reflect')
            distorted_mask = distorted_mask.reshape(shape)
            distorted_mask = distorted_mask[np.newaxis, ...]
            distorted_mask = (distorted_mask > 0.5).astype(np.float32)
        
        if is_tensor:
            distorted_image = torch.from_numpy(distorted_image).float().to(device)
            if distorted_mask is not None:
                distorted_mask = torch.from_numpy(distorted_mask).float().to(device)
        
        if distorted_mask is not None:
            return distorted_image, distorted_mask
        return distorted_image


class StrongAugmentor:
    def __init__(
        self,
        alpha_range=(500, 1500),
        sigma_range=(10, 50),
        scale_range=(0.8, 1.2),
        p_elastic=0.5,
        p_scale=0.5,
        p_flip=0.5,
        p_rotate=0.5,
        rotate_range=(-15, 15)
    ):
        self.alpha_range = alpha_range
        self.sigma_range = sigma_range
        self.scale_range = scale_range
        self.p_elastic = p_elastic
        self.p_scale = p_scale
        self.p_flip = p_flip
        self.p_rotate = p_rotate
        self.rotate_range = rotate_range
    
    def __call__(self, image, mask=None):
        if torch.is_tensor(image):
            device = image.device
            
            if np.random.random() < self.p_flip:
                image = torch.flip(image, [-1])
                if mask is not None:
                    mask = torch.flip(mask, [-1])
            
            if np.random.random() < self.p_flip:
                image = torch.flip(image, [-2])
                if mask is not None:
                    mask = torch.flip(mask, [-2])
            
            if np.random.random() < self.p_rotate:
                angle = np.random.uniform(*self.rotate_range)
                from torchvision.transforms.functional import rotate
                image = rotate(image.unsqueeze(0), angle).squeeze(0)
                if mask is not None:
                    mask = rotate(mask.unsqueeze(0), angle, interpolation=0).squeeze(0)
            
            if np.random.random() < self.p_scale:
                image, mask = self._random_scale_tensor(image, mask)
            
            if HAS_SCIPY and np.random.random() < self.p_elastic:
                alpha = np.random.uniform(*self.alpha_range)
                sigma = np.random.uniform(*self.sigma_range)
                
                elastic = ElasticDeformation(alpha=alpha, sigma=sigma, p=1.0)
                image, mask = elastic(image, mask)
        else:
            if np.random.random() < self.p_flip:
                image = np.flip(image, -1)
                if mask is not None:
                    mask = np.flip(mask, -1)
            
            if np.random.random() < self.p_rotate and HAS_SCIPY:
                from scipy.ndimage import rotate
                angle = np.random.uniform(*self.rotate_range)
                image = rotate(image, angle, reshape=False, order=1)
                if mask is not None:
                    mask = rotate(mask, angle, reshape=False, order=0)
        
        if mask is not None:
            return image, mask
        return image
    
    def _random_scale_tensor(self, image, mask=None):
        scale = np.random.uniform(*self.scale_range)
        h, w = image.shape[-2:]
        new_h, new_w = int(h * scale), int(w * scale)
        
        resized = F.interpolate(
            image.unsqueeze(0) if image.dim() == 3 else image,
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        )
        
        if scale > 1:
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            image = resized[..., start_h:start_h+h, start_w:start_w+w]
        else:
            pad_h = h - new_h
            pad_w = w - new_w
            image = F.pad(
                resized,
                (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2),
                mode='constant', value=0
            )
        
        if image.dim() == 4 and image.size(0) == 1:
            image = image.squeeze(0)
        
        if mask is not None:
            resized_mask = F.interpolate(
                mask.unsqueeze(0) if mask.dim() == 3 else mask,
                size=(new_h, new_w),
                mode='nearest'
            )
            
            if scale > 1:
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                mask = resized_mask[..., start_h:start_h+h, start_w:start_w+w]
            else:
                pad_h = h - new_h
                pad_w = w - new_w
                mask = F.pad(
                    resized_mask,
                    (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2),
                    mode='constant', value=0
                )
            
            if mask.dim() == 4 and mask.size(0) == 1:
                mask = mask.squeeze(0)
        
        return image, mask


class MonteCarloUncertaintyEstimator:
    def __init__(self, model, num_classes=2, num_mc_samples=10):
        self.model = model
        self.num_classes = num_classes
        self.num_mc_samples = num_mc_samples
    
    def estimate(self, image_tensor, return_all_probs=False):
        original_mode = self.model.training
        self.model.train()
        
        all_probs = []
        
        with torch.no_grad():
            for _ in range(self.num_mc_samples):
                outputs = self.model(image_tensor, enable_dropout=True)
                
                if self.num_classes == 2 and outputs.size(1) == 1:
                    probs = torch.sigmoid(outputs)
                else:
                    probs = F.softmax(outputs, dim=1)
                
                all_probs.append(probs)
        
        all_probs_tensor = torch.stack(all_probs, dim=0)
        
        mean_probs = all_probs_tensor.mean(dim=0)
        
        if self.num_classes == 2 and mean_probs.size(1) == 1:
            eps = 1e-7
            p = torch.clamp(mean_probs, eps, 1 - eps)
            entropy = - (p * torch.log(p) + (1 - p) * torch.log(1 - p))
        else:
            eps = 1e-7
            p = torch.clamp(mean_probs, eps, 1 - eps)
            entropy = - (p * torch.log(p)).sum(dim=1, keepdim=True)
        
        if self.num_classes == 2 and all_probs_tensor.size(2) == 1:
            var_probs = all_probs_tensor.var(dim=0)
        else:
            var_probs = all_probs_tensor.var(dim=0).sum(dim=1, keepdim=True)
        
        if not original_mode:
            self.model.eval()
        
        if return_all_probs:
            return mean_probs, entropy, var_probs, all_probs_tensor
        
        return mean_probs, entropy, var_probs
    
    def select_high_uncertainty_regions(
        self, 
        entropy, 
        mean_probs, 
        threshold_percentile=80,
        min_region_size=10
    ):
        if self.num_classes == 2 and mean_probs.size(1) == 1:
            foreground_mask = (mean_probs > 0.5).float()
        else:
            foreground_mask = (mean_probs.argmax(dim=1, keepdim=True) > 0).float()
        
        nodule_entropy = entropy * foreground_mask
        
        batch_size = nodule_entropy.size(0)
        selected_masks = []
        
        for i in range(batch_size):
            sample_entropy = nodule_entropy[i]
            
            valid_entropy = sample_entropy[sample_entropy > 0]
            
            if valid_entropy.numel() == 0:
                selected_masks.append(torch.zeros_like(sample_entropy))
                continue
            
            threshold = torch.quantile(valid_entropy, threshold_percentile / 100.0)
            
            high_uncertainty_mask = (sample_entropy >= threshold).float()
            selected_masks.append(high_uncertainty_mask)
        
        return torch.stack(selected_masks)
    
    def select_top_k_samples(self, entropy, mean_probs, k=20):
        if self.num_classes == 2 and mean_probs.size(1) == 1:
            foreground_mask = (mean_probs > 0.5).float()
        else:
            foreground_mask = (mean_probs.argmax(dim=1, keepdim=True) > 0).float()
        
        nodule_entropy = entropy * foreground_mask
        
        batch_size = nodule_entropy.size(0)
        sample_scores = []
        
        for i in range(batch_size):
            sample_entropy = nodule_entropy[i]
            valid_entropy = sample_entropy[sample_entropy > 0]
            
            if valid_entropy.numel() > 0:
                avg_entropy = valid_entropy.mean().item()
                max_entropy = valid_entropy.max().item()
                score = 0.7 * avg_entropy + 0.3 * max_entropy
            else:
                score = 0.0
            
            sample_scores.append((i, score))
        
        sample_scores.sort(key=lambda x: x[1], reverse=True)
        
        top_indices = [idx for idx, score in sample_scores[:k]]
        
        return top_indices, sample_scores


def get_heterogeneous_model(n_channels=1, n_classes=2, dropout_rate=0.2):
    return HeterogeneousBranches(
        n_channels=n_channels,
        n_classes=n_classes,
        dropout_rate=dropout_rate
    )


def get_lightweight_model(n_channels=1, n_classes=2, dropout_rate=0.0):
    return LightweightUNet(
        n_channels=n_channels,
        n_classes=n_classes,
        dropout_rate=dropout_rate
    )


def get_dropout_model(n_channels=1, n_classes=2, dropout_rate=0.3):
    return DropoutUNet(
        n_channels=n_channels,
        n_classes=n_classes,
        dropout_rate=dropout_rate
    )
