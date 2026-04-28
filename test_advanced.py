import torch
import torch.nn.functional as F
import numpy as np

from advanced_modules import (
    UNetBidirectionalGated,
    GatedFusionModule,
    BidirectionalGatedFusion,
    get_advanced_model
)
from shape_prior import (
    SpatialMomentsCalculator,
    ShapePriorLoss,
    NoduleSizeAwareLoss,
    NoduleDetectionMetrics,
    get_shape_aware_loss
)


def test_gated_fusion_module():
    print('=' * 60)
    print('Test 1: GatedFusionModule')
    print('=' * 60)
    
    batch_size = 2
    enc_channels = 64
    dec_channels = 64
    h, w = 32, 32
    
    enc_feat = torch.randn(batch_size, enc_channels, h, w)
    dec_feat = torch.randn(batch_size, dec_channels, h, w)
    
    fusion = GatedFusionModule(enc_channels, dec_channels, inter_channels=32)
    output, (gate_enc, gate_dec) = fusion(enc_feat, dec_feat)
    
    print(f'Encoder feature shape: {enc_feat.shape}')
    print(f'Decoder feature shape: {dec_feat.shape}')
    print(f'Fusion output shape: {output.shape}')
    print(f'Encoder gate shape: {gate_enc.shape}')
    print(f'Decoder gate shape: {gate_dec.shape}')
    
    print(f'Gate value range: [{gate_enc.min().item():.4f}, {gate_enc.max().item():.4f}]')
    print('GatedFusionModule: OK')
    return True


def test_bidirectional_gated_fusion():
    print()
    print('=' * 60)
    print('Test 2: BidirectionalGatedFusion')
    print('=' * 60)
    
    batch_size = 2
    enc_channels = 64
    dec_channels = 64
    h, w = 32, 32
    
    enc_feat = torch.randn(batch_size, enc_channels, h, w)
    dec_feat = torch.randn(batch_size, dec_channels, h // 2, w // 2)
    
    fusion = BidirectionalGatedFusion(enc_channels, dec_channels, inter_channels=32)
    dec_output, refined_enc, gates = fusion(enc_feat, dec_feat)
    
    print(f'Encoder feature shape: {enc_feat.shape}')
    print(f'Decoder feature shape (lower res): {dec_feat.shape}')
    print(f'To-decoder output shape: {dec_output.shape}')
    print(f'Refined encoder shape: {refined_enc.shape}')
    
    if gates[0] is not None:
        print(f'Gates provided: gate_enc, gate_dec, sem_gate')
    
    print('BidirectionalGatedFusion: OK')
    return True


def test_unet_bidirectional():
    print()
    print('=' * 60)
    print('Test 3: UNetBidirectionalGated (Full Network)')
    print('=' * 60)
    
    batch_size = 2
    channels = 1
    h, w = 128, 128
    num_classes = 2
    
    x = torch.randn(batch_size, channels, h, w)
    
    model = UNetBidirectionalGated(n_channels=channels, n_classes=num_classes)
    output, gates_dict = model(x)
    
    print(f'Input shape: {x.shape}')
    print(f'Output logits shape: {output.shape}')
    print(f'Number of gate sets: {len(gates_dict)}')
    
    for level_name, gates in gates_dict.items():
        if gates:
            print(f'  {level_name}: gate_enc={gates[0].shape}, gate_dec={gates[1].shape}, sem_gate={gates[2].shape}')
    
    output.sum().backward()
    print('Forward + Backward pass: OK')
    
    with torch.no_grad():
        pred_mask, pred_probs = model.predict(x, threshold=0.5)
        print(f'Prediction mask shape: {pred_mask.shape}')
        print(f'Prediction probs shape: {pred_probs.shape}')
    
    print('UNetBidirectionalGated: OK')
    return True


def test_spatial_moments():
    print()
    print('=' * 60)
    print('Test 4: SpatialMomentsCalculator (Shape Features)')
    print('=' * 60)
    
    calc = SpatialMomentsCalculator()
    
    batch_size = 4
    h, w = 64, 64
    
    masks = torch.zeros(batch_size, 1, h, w)
    
    y, x = torch.meshgrid(torch.linspace(0, h-1, h), torch.linspace(0, w-1, w), indexing='ij')
    
    circle_mask1 = ((x - 32)**2 + (y - 32)**2 < 10**2).float()
    masks[0, 0] = circle_mask1
    
    ellipse_mask = ((x - 32)**2 / 400 + (y - 32)**2 / 100 < 1).float()
    masks[1, 0] = ellipse_mask
    
    circle_mask2 = ((x - 32)**2 + (y - 32)**2 < 5**2).float()
    masks[2, 0] = circle_mask2
    
    features = calc.compute_shape_features(masks)
    
    print(f'Input masks shape: {masks.shape}')
    print()
    
    for i in range(3):
        print(f'Sample {i + 1}:')
        print(f'  Area: {features["area"][i].item():.2f}')
        print(f'  Aspect Ratio: {features["aspect_ratio"][i].item():.4f}')
        print(f'  Circularity: {features["circularity"][i].item():.4f}')
        print(f'  BBox Aspect Ratio: {features["bbox_aspect_ratio"][i].item():.4f}')
        print(f'  Centroid: ({features["centroid"][i, 0].item():.3f}, {features["centroid"][i, 1].item():.3f})')
        
        if i == 0:
            assert features["circularity"][i].item() > 0.7, "Circle should have high circularity"
            print('  -> Circle: High circularity verified ✓')
        elif i == 1:
            assert features["aspect_ratio"][i].item() > 1.5, "Ellipse should have high aspect ratio"
            print('  -> Ellipse: High aspect ratio verified ✓')
        elif i == 2:
            assert features["area"][i].item() < features["area"][0].item(), "Small circle should have smaller area"
            print('  -> Small circle: Smaller area verified ✓')
        print()
    
    print('SpatialMomentsCalculator: OK')
    return True


def test_shape_prior_loss():
    print()
    print('=' * 60)
    print('Test 5: ShapePriorLoss')
    print('=' * 60)
    
    shape_loss = ShapePriorLoss(
        num_classes=1,
        aspect_ratio_weight=1.0,
        circularity_weight=1.0,
        area_weight=0.1,
        target_aspect_ratio=1.0,
        target_circularity=0.8,
        min_area_threshold=10.0
    )
    
    batch_size = 2
    h, w = 64, 64
    
    y, x = torch.meshgrid(torch.linspace(0, h-1, h), torch.linspace(0, w-1, w), indexing='ij')
    circle_mask = ((x - 32)**2 + (y - 32)**2 < 10**2).float()
    ellipse_mask = ((x - 32)**2 / 400 + (y - 32)**2 / 100 < 1).float()
    
    targets = torch.zeros(batch_size, 1, h, w)
    targets[0, 0] = circle_mask
    targets[1, 0] = circle_mask
    
    pred_perfect_logits = torch.zeros(batch_size, 1, h, w)
    pred_perfect_logits[0, 0] = circle_mask * 10.0 - 5.0
    pred_perfect_logits[1, 0] = ellipse_mask * 10.0 - 5.0
    
    loss_perfect, components_perfect = shape_loss(pred_perfect_logits, targets, from_logits=True)
    
    print(f'Target shape: Circle')
    print(f'Prediction 1: Same circle (should have low loss)')
    print(f'Prediction 2: Ellipse (should have higher loss due to shape mismatch)')
    print()
    print(f'Total Shape Loss: {loss_perfect.item():.6f}')
    print(f'  Aspect Ratio Loss: {components_perfect["aspect_ratio_loss"].item():.6f}')
    print(f'  Circularity Loss: {components_perfect["circularity_loss"].item():.6f}')
    print(f'  Area Loss: {components_perfect["area_loss"].item():.6f}')
    
    loss_perfect.backward()
    print('Gradients computed: OK')
    
    print('ShapePriorLoss: OK')
    return True


def test_size_aware_loss():
    print()
    print('=' * 60)
    print('Test 6: NoduleSizeAwareLoss (Small Nodule Emphasis)')
    print('=' * 60)
    
    size_loss = NoduleSizeAwareLoss(
        num_classes=1,
        dice_weight=0.5,
        bce_weight=0.3,
        shape_weight=0.2,
        small_nodule_weight=3.0,
        small_nodule_threshold_pixels=100
    )
    
    batch_size = 2
    h, w = 64, 64
    
    y, x = torch.meshgrid(torch.linspace(0, h-1, h), torch.linspace(0, w-1, w), indexing='ij')
    
    large_nodule = ((x - 32)**2 + (y - 32)**2 < 15**2).float()
    small_nodule = ((x - 32)**2 + (y - 32)**2 < 5**2).float()
    
    print(f'Large nodule area: {large_nodule.sum().item():.0f} pixels')
    print(f'Small nodule area: {small_nodule.sum().item():.0f} pixels')
    print()
    
    targets = torch.zeros(batch_size, 1, h, w)
    targets[0, 0] = large_nodule
    targets[1, 0] = small_nodule
    
    good_pred_logits = torch.zeros(batch_size, 1, h, w)
    good_pred_logits[0, 0] = large_nodule * 10.0 - 5.0
    good_pred_logits[1, 0] = small_nodule * 10.0 - 5.0
    
    bad_pred_logits = torch.zeros(batch_size, 1, h, w)
    
    loss_good, comp_good = size_loss(good_pred_logits, targets, from_logits=True, return_components=True)
    loss_bad, comp_bad = size_loss(bad_pred_logits, targets, from_logits=True, return_components=True)
    
    print(f'Good prediction (correct segmentation):')
    print(f'  Total Loss: {loss_good.item():.6f}')
    print(f'  BCE: {comp_good["bce_loss"].item():.6f}, Dice: {comp_good["dice_loss"].item():.6f}')
    print(f'  Small nodules in batch: {comp_good["small_nodule_count"]}/{comp_good["total_nodule_count"]}')
    print()
    
    print(f'Bad prediction (all background):')
    print(f'  Total Loss: {loss_bad.item():.6f}')
    print(f'  BCE: {comp_bad["bce_loss"].item():.6f}, Dice: {comp_bad["dice_loss"].item():.6f}')
    print()
    
    assert loss_bad.item() > loss_good.item(), "Bad prediction should have higher loss"
    print('Bad prediction has higher loss: ✓')
    
    loss_good.backward()
    print('Gradients computed: OK')
    
    print('NoduleSizeAwareLoss: OK')
    return True


def test_nodule_detection_metrics():
    print()
    print('=' * 60)
    print('Test 7: NoduleDetectionMetrics (Sensitivity, FPR by Size)')
    print('=' * 60)
    
    metrics = NoduleDetectionMetrics(
        num_classes=1,
        small_nodule_threshold_pixels=100,
        iou_threshold=0.5,
        pixel_size_mm=1.0
    )
    
    h, w = 64, 64
    y, x = torch.meshgrid(torch.linspace(0, h-1, h), torch.linspace(0, w-1, w), indexing='ij')
    
    large_gt = ((x - 32)**2 + (y - 32)**2 < 15**2).float()
    small_gt = ((x - 32)**2 + (y - 32)**2 < 5**2).float()
    
    print(f'Large GT area: {large_gt.sum().item():.0f}')
    print(f'Small GT area: {small_gt.sum().item():.0f}')
    print()
    
    batch_size = 4
    pred_logits = torch.zeros(batch_size, 1, h, w)
    targets = torch.zeros(batch_size, 1, h, w)
    
    targets[0, 0] = large_gt
    pred_logits[0, 0] = large_gt * 10.0 - 5.0
    
    targets[1, 0] = small_gt
    pred_logits[1, 0] = small_gt * 10.0 - 5.0
    
    targets[2, 0] = small_gt
    pred_logits[2, 0] = 0.0
    
    targets[3, 0] = 0.0
    pred_logits[3, 0] = small_gt * 10.0 - 5.0
    
    print('Test cases:')
    print('  Sample 1: Large nodule, detected correctly -> TP')
    print('  Sample 2: Small nodule, detected correctly -> TP (small)')
    print('  Sample 3: Small nodule, NOT detected -> FN (small)')
    print('  Sample 4: No nodule, but detected -> FP')
    print()
    
    metrics.update(pred_logits, targets, from_logits=True)
    results = metrics.compute()
    
    print('=' * 60)
    print('Overall Results:')
    print('=' * 60)
    print(f"  Sensitivity (Recall): {results['overall']['sensitivity']:.4f}")
    print(f"  Precision:            {results['overall']['precision']:.4f}")
    print(f"  F1 Score:             {results['overall']['f1']:.4f}")
    print(f"  Dice:                 {results['overall']['dice']:.4f}")
    print(f"  IoU:                  {results['overall']['iou']:.4f}")
    print(f"  TP/FP/FN:             {results['overall']['tp']}/{results['overall']['fp']}/{results['overall']['fn']}")
    print()
    
    print('=' * 60)
    print('Small Nodules (< threshold) Results:')
    print('=' * 60)
    print(f"  Sensitivity:          {results['small_nodules']['sensitivity']:.4f}")
    print(f"  Precision:            {results['small_nodules']['precision']:.4f}")
    print(f"  **FPR (False Positive Rate): {results['small_nodules']['fpr']:.4f}")
    print(f"  Dice:                 {results['small_nodules']['dice']:.4f}")
    print(f"  TP/FP/FN:             {results['small_nodules']['tp']}/{results['small_nodules']['fp']}/{results['small_nodules']['fn']}")
    
    assert results['small_nodules']['sensitivity'] == 0.5, "Expected 50% sensitivity for small nodules (1/2 detected)"
    print()
    print('Small nodule sensitivity = 0.5 (1/2 correctly detected): ✓')
    print('NoduleDetectionMetrics: OK')
    
    return True


def main():
    print()
    print('=' * 60)
    print('Advanced Modules Test Suite')
    print('=' * 60)
    print()
    
    all_passed = True
    
    all_passed = test_gated_fusion_module() and all_passed
    all_passed = test_bidirectional_gated_fusion() and all_passed
    all_passed = test_unet_bidirectional() and all_passed
    all_passed = test_spatial_moments() and all_passed
    all_passed = test_shape_prior_loss() and all_passed
    all_passed = test_size_aware_loss() and all_passed
    all_passed = test_nodule_detection_metrics() and all_passed
    
    print()
    print('=' * 60)
    if all_passed:
        print('ALL TESTS PASSED! ✓')
    else:
        print('SOME TESTS FAILED! ✗')
    print('=' * 60)


if __name__ == '__main__':
    main()
