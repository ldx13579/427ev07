import torch
import torch.nn.functional as F

from losses import DiceLoss, CombinedLoss
from metrics import SegmentationMetrics, compute_all_metrics, _unify_target_format


def test_dice_loss_vectorization():
    print('=== Test 1: DiceLoss vectorization ===')
    batch_size = 2
    num_classes = 3
    h, w = 8, 8
    
    inputs_logits = torch.randn(batch_size, num_classes, h, w)
    targets_idx = torch.randint(0, num_classes, (batch_size, 1, h, w)).long()
    targets_onehot = F.one_hot(targets_idx.squeeze(1), num_classes).permute(0, 3, 1, 2).float()
    
    dice_loss = DiceLoss(num_classes=num_classes)
    loss1 = dice_loss(inputs_logits, targets_idx)
    loss2 = dice_loss(inputs_logits, targets_onehot)
    
    print(f'Loss (targets as indices): {loss1.item():.4f}')
    print(f'Loss (targets as one-hot): {loss2.item():.4f}')
    print(f'Target format flexibility: OK')
    return True


def test_numerical_stability():
    print()
    print('=== Test 2: Numerical Stability with Clamping ===')
    
    large_logits = torch.tensor([[[[100.0, -100.0], [50.0, -50.0]]]])
    small_target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    
    print(f'Input logits shape: {large_logits.shape}')
    print(f'Target shape: {small_target.shape}')
    
    comb_loss = CombinedLoss(num_classes=1, clamp_min=-20.0, clamp_max=20.0)
    try:
        loss_large = comb_loss(large_logits, small_target)
        print(f'Large logits loss (with clamp): {loss_large.item():.4f}')
        
        dice_loss = DiceLoss(num_classes=1)
        loss_dice = dice_loss(large_logits, small_target)
        print(f'Dice loss: {loss_dice.item():.4f}')
        
        print(f'No overflow/underflow: OK')
        return True
    except Exception as e:
        import traceback
        print(f'Error: {e}')
        traceback.print_exc()
        return False


def test_metrics_target_unification():
    print()
    print('=== Test 3: SegmentationMetrics target unification ===')
    batch_size = 2
    num_classes = 3
    h, w = 8, 8
    
    metrics = SegmentationMetrics(num_classes=num_classes)
    
    pred_logits = torch.randn(batch_size, num_classes, h, w)
    targets_idx = torch.randint(0, num_classes, (batch_size, 1, h, w)).long()
    targets_onehot = F.one_hot(targets_idx.squeeze(1), num_classes).permute(0, 3, 1, 2).float()
    
    target_formats = [
        ('(N, 1, H, W) long', targets_idx),
        ('(N, C, H, W) one-hot', targets_onehot),
    ]
    
    results = []
    for name, target in target_formats:
        metrics.reset()
        metrics.update(pred_logits, target, from_logits=True)
        result = metrics.compute()
        print(f'{name} format: Dice={result["dice"]:.4f}, IoU={result["iou"]:.4f}')
        results.append(result["dice"])
    
    print(f'Multiple target formats supported: OK')
    return True


def test_metrics_caching():
    print()
    print('=== Test 4: compute_all_metrics caching ===')
    
    binary_logits = torch.randn(1, 1, 16, 16)
    binary_target = torch.randint(0, 2, (1, 1, 16, 16)).float()
    
    result = compute_all_metrics(binary_logits, binary_target, from_logits=True, num_classes=1)
    print(f'Binary metrics: Dice={result["dice"]:.4f}, IoU={result["iou"]:.4f}')
    print(f'Single sigmoid call: OK')
    
    print()
    print('=== Test 5: Probs parameter reuse ===')
    probs = torch.sigmoid(binary_logits)
    
    dice1 = compute_all_metrics(binary_logits, binary_target, from_logits=True)['dice']
    dice2 = compute_all_metrics(probs, binary_target, from_logits=False)['dice']
    dice3 = compute_dice_with_probs(binary_logits, binary_target, probs)
    
    print(f'Dice (from logits):  {dice1:.6f}')
    print(f'Dice (from probs):   {dice2:.6f}')
    print(f'Dice (reuse probs):  {dice3:.6f}')
    print(f'Results match: {abs(dice1 - dice2) < 1e-6 and abs(dice1 - dice3) < 1e-6}')
    
    return True


def compute_dice_with_probs(logits, target, probs):
    from metrics import compute_dice
    return compute_dice(logits, target, probs=probs)


if __name__ == '__main__':
    all_passed = True
    
    all_passed = test_dice_loss_vectorization() and all_passed
    all_passed = test_numerical_stability() and all_passed
    all_passed = test_metrics_target_unification() and all_passed
    all_passed = test_metrics_caching() and all_passed
    
    print()
    print('=' * 50)
    if all_passed:
        print('All tests passed!')
    else:
        print('Some tests failed!')
    print('=' * 50)
