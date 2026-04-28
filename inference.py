import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import config
from dataset import LungNoduleDataset, get_val_transform, get_data_loaders
from unet import get_model
from losses import SegmentationMetrics, dice_coefficient, iou_score


def parse_args():
    parser = argparse.ArgumentParser(description='U-Net模型推理和评估')
    
    parser.add_argument('--model', type=str, default='unet', 
                        choices=['unet', 'attention_unet'],
                        help='模型类型')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='训练好的模型检查点路径')
    parser.add_argument('--mode', type=str, default='evaluate',
                        choices=['evaluate', 'predict', 'predict_single'],
                        help='运行模式: evaluate(评估数据集), predict(预测数据集并保存), predict_single(预测单张图像)')
    
    parser.add_argument('--image_path', type=str, default=None,
                        help='单张图像路径 (用于predict_single模式)')
    parser.add_argument('--mask_path', type=str, default=None,
                        help='单张掩码路径 (可选, 用于计算指标)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录')
    
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='二值化阈值')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                        help='批次大小')
    parser.add_argument('--visualize', action='store_true',
                        help='可视化结果')
    parser.add_argument('--save_overlay', action='store_true',
                        help='保存叠加图像')
    
    return parser.parse_args()


def load_model(checkpoint_path, model_type='unet', device=None):
    if device is None:
        device = config.DEVICE
    
    print(f'加载模型检查点: {checkpoint_path}')
    
    model = get_model(model_type, n_channels=config.NUM_CHANNELS, n_classes=config.NUM_CLASSES)
    model = model.to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    
    print(f'模型加载完成，训练epoch: {checkpoint.get("epoch", "未知")}')
    print(f'最佳验证Dice: {checkpoint.get("best_metric", "未知")}')
    
    return model


def preprocess_image(image_path, transform=None):
    image = np.array(Image.open(image_path).convert('L'))
    
    if transform is None:
        transform = get_val_transform()
    
    augmented = transform(image=image)
    image_tensor = augmented['image']
    
    if len(image_tensor.shape) == 2:
        image_tensor = np.expand_dims(image_tensor, axis=0)
        image_tensor = torch.FloatTensor(image_tensor)
    else:
        image_tensor = image_tensor.float()
    
    return image_tensor.unsqueeze(0), image


def predict_single(model, image_path, mask_path=None, threshold=0.5, device=None, visualize=False):
    if device is None:
        device = config.DEVICE
    
    transform = get_val_transform()
    
    image_tensor, original_image = preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        
        if output.shape[1] > 1:
            probs = F.softmax(output, dim=1)
            pred_mask = torch.argmax(probs, dim=1, keepdim=True).float()
        else:
            probs = torch.sigmoid(output)
            pred_mask = (probs > threshold).float()
    
    pred_mask_np = pred_mask.squeeze().cpu().numpy()
    probs_np = probs.squeeze().cpu().numpy()
    
    if output.shape[1] > 1:
        probs_np = probs_np[1] if probs_np.ndim == 3 else probs_np
    
    result = {
        'original_image': original_image,
        'prediction': pred_mask_np,
        'probability': probs_np
    }
    
    if mask_path:
        mask = np.array(Image.open(mask_path).convert('L'))
        mask = (mask > 127).astype(np.float32)
        
        result['ground_truth'] = mask
        
        pred_tensor = pred_mask.to(device)
        target_tensor = torch.FloatTensor(mask).unsqueeze(0).unsqueeze(0).to(device)
        
        dice = dice_coefficient(pred_tensor, target_tensor, threshold=threshold).item()
        iou = iou_score(pred_tensor, target_tensor, threshold=threshold).item()
        
        result['dice'] = dice
        result['iou'] = iou
        
        print(f'Dice系数: {dice:.4f}')
        print(f'IoU: {iou:.4f}')
    
    if visualize:
        visualize_result(result, image_path)
    
    return result


def visualize_result(result, image_name='image'):
    fig, axes = plt.subplots(1, 3 if 'ground_truth' in result else 2, figsize=(15, 5))
    
    ax_idx = 0
    
    axes[ax_idx].imshow(result['original_image'], cmap='gray')
    axes[ax_idx].set_title('原始图像')
    axes[ax_idx].axis('off')
    ax_idx += 1
    
    if 'ground_truth' in result:
        axes[ax_idx].imshow(result['ground_truth'], cmap='gray')
        axes[ax_idx].set_title('真实掩码')
        axes[ax_idx].axis('off')
        ax_idx += 1
    
    axes[ax_idx].imshow(result['prediction'], cmap='gray')
    title = '预测掩码'
    if 'dice' in result:
        title += f'\nDice: {result["dice"]:.4f}, IoU: {result["iou"]:.4f}'
    axes[ax_idx].set_title(title)
    axes[ax_idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{image_name}_result.png', dpi=150, bbox_inches='tight')
    print(f'可视化结果已保存到: {image_name}_result.png')
    plt.close()
    
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    
    overlay_gt = np.stack([result['original_image']] * 3, axis=-1).astype(np.float32) / 255.0
    if 'ground_truth' in result:
        gt_mask = result['ground_truth'] > 0.5
        overlay_gt[gt_mask, 0] = 1.0
        overlay_gt[gt_mask, 2] = 0.0
    
    axes2[0].imshow(overlay_gt)
    axes2[0].set_title('真实掩码叠加 (红色)')
    axes2[0].axis('off')
    
    overlay_pred = np.stack([result['original_image']] * 3, axis=-1).astype(np.float32) / 255.0
    pred_mask = result['prediction'] > 0.5
    overlay_pred[pred_mask, 1] = 1.0
    overlay_pred[pred_mask, 2] = 0.0
    
    axes2[1].imshow(overlay_pred)
    axes2[1].set_title('预测掩码叠加 (绿色)')
    axes2[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{image_name}_overlay.png', dpi=150, bbox_inches='tight')
    print(f'叠加图像已保存到: {image_name}_overlay.png')
    plt.close()


def predict_dataset(model, data_loader, output_dir, threshold=0.5, device=None, save_overlay=False):
    if device is None:
        device = config.DEVICE
    
    os.makedirs(output_dir, exist_ok=True)
    
    pred_dir = os.path.join(output_dir, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    
    if save_overlay:
        overlay_dir = os.path.join(output_dir, 'overlays')
        os.makedirs(overlay_dir, exist_ok=True)
    
    print(f'开始预测数据集，结果将保存到: {output_dir}')
    
    model.eval()
    metrics = SegmentationMetrics()
    
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(tqdm(data_loader, desc='预测中')):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            
            metrics.update(outputs, masks)
            
            if outputs.shape[1] > 1:
                probs = F.softmax(outputs, dim=1)
                pred_masks = torch.argmax(probs, dim=1, keepdim=True).float()
            else:
                probs = torch.sigmoid(outputs)
                pred_masks = (probs > threshold).float()
            
            for i in range(pred_masks.shape[0]):
                global_idx = batch_idx * data_loader.batch_size + i
                
                pred_np = pred_masks[i].squeeze().cpu().numpy().astype(np.uint8) * 255
                pred_img = Image.fromarray(pred_np)
                pred_img.save(os.path.join(pred_dir, f'pred_{global_idx:04d}.png'))
                
                if save_overlay:
                    orig_np = images[i].squeeze().cpu().numpy()
                    orig_np = ((orig_np * 0.5 + 0.5) * 255).astype(np.uint8)
                    
                    overlay = np.stack([orig_np] * 3, axis=-1)
                    pred_binary = pred_np > 127
                    overlay[pred_binary, 1] = 255
                    overlay[pred_binary, 2] = 0
                    
                    overlay_img = Image.fromarray(overlay)
                    overlay_img.save(os.path.join(overlay_dir, f'overlay_{global_idx:04d}.png'))
    
    final_metrics = metrics.get_metrics()
    print('\n预测完成!')
    print('评估指标:')
    for name, value in final_metrics.items():
        print(f'  {name}: {value:.4f}')
    
    metrics_file = os.path.join(output_dir, 'metrics.txt')
    with open(metrics_file, 'w') as f:
        for name, value in final_metrics.items():
            f.write(f'{name}: {value:.4f}\n')
    print(f'指标已保存到: {metrics_file}')
    
    return final_metrics


def evaluate_dataset(model, data_loader, threshold=0.5, device=None):
    if device is None:
        device = config.DEVICE
    
    print('开始评估数据集...')
    
    model.eval()
    metrics = SegmentationMetrics()
    
    with torch.no_grad():
        for images, masks in tqdm(data_loader, desc='评估中'):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            metrics.update(outputs, masks)
    
    final_metrics = metrics.get_metrics()
    
    print('\n评估完成!')
    print('='*40)
    for name, value in final_metrics.items():
        print(f'{name}: {value:.4f}')
    print('='*40)
    
    return final_metrics


def main():
    args = parse_args()
    
    device = config.DEVICE
    print(f'使用设备: {device}')
    
    model = load_model(args.checkpoint, args.model, device)
    
    if args.mode == 'predict_single':
        if args.image_path is None:
            print('错误: predict_single模式需要提供--image_path参数')
            sys.exit(1)
        
        print(f'预测单张图像: {args.image_path}')
        result = predict_single(
            model, 
            args.image_path, 
            args.mask_path,
            args.threshold,
            device,
            args.visualize
        )
        
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            
            pred_img = Image.fromarray((result['prediction'] * 255).astype(np.uint8))
            pred_img.save(os.path.join(args.output_dir, 'prediction.png'))
            
            prob_img = Image.fromarray((result['probability'] * 255).astype(np.uint8))
            prob_img.save(os.path.join(args.output_dir, 'probability.png'))
            
            print(f'预测结果已保存到: {args.output_dir}')
    
    elif args.mode == 'predict' or args.mode == 'evaluate':
        _, _, test_loader = get_data_loaders(args.batch_size)
        
        if test_loader is None:
            print('警告: 测试集为空，尝试使用验证集...')
            _, val_loader, _ = get_data_loaders(args.batch_size)
            test_loader = val_loader
        
        if test_loader is None:
            print('错误: 没有可用的数据集进行评估')
            sys.exit(1)
        
        print(f'数据集样本数: {len(test_loader.dataset)}')
        
        if args.mode == 'predict':
            output_dir = args.output_dir or os.path.join(config.ROOT_DIR, 'predictions')
            predict_dataset(
                model, 
                test_loader, 
                output_dir, 
                args.threshold, 
                device,
                args.save_overlay
            )
        else:
            evaluate_dataset(model, test_loader, args.threshold, device)


if __name__ == '__main__':
    main()
