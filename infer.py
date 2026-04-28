import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
from config import config
from unet import get_model
from metrics import compute_all_metrics


def load_model(model_path, model_type='unet', device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = get_model(
        model_type=model_type,
        n_channels=config.input_channels,
        n_classes=config.num_classes
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f'Model loaded from: {model_path}')
    print(f'Epoch: {checkpoint["epoch"]}, Best Dice: {checkpoint["best_dice"]:.4f}')
    
    return model, device


def preprocess_image(image_path):
    image = Image.open(image_path).convert('L')
    original_size = image.size
    
    image = TF.resize(image, config.image_size, interpolation=TF.InterpolationMode.BILINEAR)
    image_tensor = TF.to_tensor(image)
    image_tensor = TF.normalize(image_tensor, mean=[0.5], std=[0.5])
    image_tensor = image_tensor.unsqueeze(0)
    
    return image_tensor, original_size, image


def preprocess_mask(mask_path):
    mask = Image.open(mask_path).convert('L')
    mask = TF.resize(mask, config.image_size, interpolation=TF.InterpolationMode.NEAREST)
    mask_tensor = TF.to_tensor(mask)
    mask_tensor = (mask_tensor > 0.5).float()
    mask_tensor = mask_tensor.unsqueeze(0)
    
    return mask_tensor, mask


def predict(model, image_tensor, device, threshold=0.5):
    model.eval()
    
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        
        if config.num_classes == 1:
            probs = torch.sigmoid(outputs)
            preds = (probs > threshold).float()
        else:
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1, keepdim=True).float()
    
    return preds, probs


def tensor_to_numpy(tensor):
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    if tensor.dim() == 3 and tensor.size(0) == 1:
        tensor = tensor.squeeze(0)
    
    return tensor.cpu().numpy()


def visualize_results(image, mask, pred, probs=None, save_path=None, show=False):
    image_np = np.array(image)
    mask_np = np.array(mask)
    pred_np = (tensor_to_numpy(pred) * 255).astype(np.uint8)
    
    if probs is not None:
        prob_np = (tensor_to_numpy(probs) * 255).astype(np.uint8)
    else:
        prob_np = None
    
    num_plots = 3 if prob_np is None else 4
    
    fig, axes = plt.subplots(1, num_plots, figsize=(4 * num_plots, 4))
    
    axes[0].imshow(image_np, cmap='gray')
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    axes[1].imshow(mask_np, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    if prob_np is not None:
        axes[2].imshow(prob_np, cmap='jet')
        axes[2].set_title('Probability Map')
        axes[2].axis('off')
        
        axes[3].imshow(pred_np, cmap='gray')
        axes[3].set_title('Prediction')
        axes[3].axis('off')
    else:
        axes[2].imshow(pred_np, cmap='gray')
        axes[2].set_title('Prediction')
        axes[2].axis('off')
    
    overlay = np.zeros((*image_np.shape, 3), dtype=np.uint8)
    overlay[:, :, 0] = image_np
    overlay[:, :, 1] = image_np
    overlay[:, :, 2] = image_np
    
    if config.num_classes == 1:
        pred_mask = (pred_np > 128)
        overlay[pred_mask, 0] = 255
        overlay[pred_mask, 1] = 0
        overlay[pred_mask, 2] = 0
    else:
        colors = [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
        ]
        for cls in range(1, config.num_classes):
            pred_mask = (pred_np == cls)
            color = colors[cls % len(colors)]
            overlay[pred_mask, 0] = color[0]
            overlay[pred_mask, 1] = color[1]
            overlay[pred_mask, 2] = color[2]
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Visualization saved: {save_path}')
    
    if show:
        plt.show()
    
    plt.close()
    
    return overlay


def save_prediction(pred, original_size, save_path):
    pred_np = (tensor_to_numpy(pred) * 255).astype(np.uint8)
    pred_img = Image.fromarray(pred_np)
    
    pred_img = pred_img.resize(original_size, Image.Resampling.NEAREST)
    pred_img.save(save_path)
    print(f'Prediction saved: {save_path}')
    
    return pred_img


def infer_single_image(model, device, image_path, mask_path=None, output_dir=None, 
                       threshold=0.5, visualize=True, show=False):
    image_tensor, original_size, image = preprocess_image(image_path)
    
    mask_tensor = None
    mask = None
    if mask_path and os.path.exists(mask_path):
        mask_tensor, mask = preprocess_mask(mask_path)
    else:
        mask = Image.new('L', config.image_size, 0)
        mask_tensor = torch.zeros(1, 1, *config.image_size)
    
    preds, probs = predict(model, image_tensor, device, threshold)
    
    metrics = None
    if mask_tensor is not None:
        metrics = compute_all_metrics(preds, mask_tensor, from_logits=False)
        print(f'\nMetrics:')
        print(f'  Dice:     {metrics["dice"]:.4f}')
        print(f'  IoU:      {metrics["iou"]:.4f}')
        print(f'  Accuracy: {metrics["accuracy"]:.4f}')
    
    image_name = os.path.basename(image_path)
    name_without_ext = os.path.splitext(image_name)[0]
    
    if output_dir is None:
        output_dir = config.result_dir
    os.makedirs(output_dir, exist_ok=True)
    
    pred_save_path = os.path.join(output_dir, f'{name_without_ext}_pred.png')
    save_prediction(preds, original_size, pred_save_path)
    
    if visualize:
        vis_save_path = os.path.join(output_dir, f'{name_without_ext}_vis.png')
        prob_vis = probs[:, 1:2, ...] if config.num_classes > 1 else probs
        visualize_results(image, mask, preds, prob_vis, vis_save_path, show)
    
    return preds, metrics


def infer_directory(model, device, image_dir, mask_dir=None, output_dir=None, 
                    threshold=0.5, visualize=True):
    image_files = sorted([f for f in os.listdir(image_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    print(f'Found {len(image_files)} images in {image_dir}')
    
    all_metrics = []
    
    for image_name in image_files:
        print(f'\nProcessing: {image_name}')
        
        image_path = os.path.join(image_dir, image_name)
        
        mask_path = None
        if mask_dir:
            mask_path = os.path.join(mask_dir, image_name)
        
        preds, metrics = infer_single_image(
            model, device, image_path, mask_path, output_dir, threshold, visualize
        )
        
        if metrics:
            all_metrics.append(metrics)
    
    if all_metrics:
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        print(f'\n{"="*50}')
        print('Average Metrics:')
        print(f'{"="*50}')
        print(f'  Dice:     {avg_metrics["dice"]:.4f}')
        print(f'  IoU:      {avg_metrics["iou"]:.4f}')
        print(f'  Accuracy: {avg_metrics["accuracy"]:.4f}')
        print(f'  Precision:{avg_metrics["precision"]:.4f}')
        print(f'  Recall:   {avg_metrics["recall"]:.4f}')
        
        import json
        with open(os.path.join(output_dir, 'average_metrics.json'), 'w') as f:
            json.dump(avg_metrics, f, indent=4)
    
    return all_metrics


def main(args):
    config.create_dirs()
    
    model_path = args.model_path
    if model_path is None:
        model_path = config.best_model_path
        if not os.path.exists(model_path):
            model_path = config.last_model_path
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'No model found. Please train first or specify --model_path')
    
    model, device = load_model(model_path, args.model_type)
    
    if args.image:
        infer_single_image(
            model, device,
            image_path=args.image,
            mask_path=args.mask,
            output_dir=args.output_dir,
            threshold=args.threshold,
            visualize=args.visualize,
            show=args.show
        )
    elif args.image_dir:
        infer_directory(
            model, device,
            image_dir=args.image_dir,
            mask_dir=args.mask_dir,
            output_dir=args.output_dir,
            threshold=args.threshold,
            visualize=args.visualize
        )
    else:
        print('Please specify either --image or --image_dir')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference U-Net for lung nodule segmentation')
    parser.add_argument('--model_type', type=str, default='unet',
                        choices=['unet', 'attention_unet'],
                        help='Model type')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single input image')
    parser.add_argument('--mask', type=str, default=None,
                        help='Path to ground truth mask (for metrics)')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Directory of input images')
    parser.add_argument('--mask_dir', type=str, default=None,
                        help='Directory of ground truth masks')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for results')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary prediction')
    parser.add_argument('--visualize', action='store_true', default=True,
                        help='Generate visualization')
    parser.add_argument('--show', action='store_true',
                        help='Show visualization (requires GUI)')
    
    args = parser.parse_args()
    main(args)
