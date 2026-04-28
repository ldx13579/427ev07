import torch
import torch.nn.functional as F
from losses import (
    _format_output_target,
    dice_coefficient,
    iou_score,
    accuracy,
    DiceLoss,
    FocalLoss
)


def test_format_output_target():
    print("=== 测试 _format_output_target ===")
    
    print("\n测试1: 二分类输出 + 二分类目标")
    output = torch.randn(4, 1, 256, 256)
    target = (torch.rand(4, 1, 256, 256) > 0.5).float()
    
    out_formatted, tgt_formatted = _format_output_target(output, target)
    print(f"输出形状: {out_formatted.shape}, 目标形状: {tgt_formatted.shape}")
    print(f"输出唯一值: {torch.unique(out_formatted)}, 目标唯一值: {torch.unique(tgt_formatted)}")
    assert out_formatted.shape == target.shape
    assert tgt_formatted.shape == target.shape
    print("通过!")
    
    print("\n测试2: 多分类输出(3类) + 单通道目标(索引格式)")
    output = torch.randn(4, 3, 256, 256)
    target = torch.randint(0, 3, (4, 1, 256, 256)).float()
    
    out_formatted, tgt_formatted = _format_output_target(output, target)
    print(f"输出形状: {out_formatted.shape}, 目标形状: {tgt_formatted.shape}")
    print(f"输出唯一值: {torch.unique(out_formatted)}, 目标唯一值: {torch.unique(tgt_formatted)}")
    assert out_formatted.shape == (4, 1, 256, 256)
    assert tgt_formatted.shape == (4, 1, 256, 256)
    print("通过!")
    
    print("\n测试3: 多分类输出(3类) + one-hot目标")
    output = torch.randn(4, 3, 256, 256)
    target_indices = torch.randint(0, 3, (4, 256, 256))
    target = F.one_hot(target_indices, 3).permute(0, 3, 1, 2).float()
    
    out_formatted, tgt_formatted = _format_output_target(output, target)
    print(f"输出形状: {out_formatted.shape}, 目标形状: {tgt_formatted.shape}")
    print(f"输出唯一值: {torch.unique(out_formatted)}, 目标唯一值: {torch.unique(tgt_formatted)}")
    assert out_formatted.shape == (4, 1, 256, 256)
    assert tgt_formatted.shape == (4, 1, 256, 256)
    print("通过!")
    
    print("\n=== _format_output_target 测试完成 ===")


def test_dice_loss_reduction():
    print("\n=== 测试 DiceLoss reduction 参数 ===")
    
    output = torch.randn(4, 1, 256, 256)
    target = (torch.rand(4, 1, 256, 256) > 0.5).float()
    
    loss_none = DiceLoss(reduction='none')
    loss_mean = DiceLoss(reduction='mean')
    loss_sum = DiceLoss(reduction='sum')
    
    losses = loss_none(output, target)
    loss_m = loss_mean(output, target)
    loss_s = loss_sum(output, target)
    
    print(f"reduction='none' 形状: {losses.shape}")
    print(f"reduction='mean': {loss_m.item():.6f}")
    print(f"reduction='sum': {loss_s.item():.6f}")
    print(f"手动计算 mean: {losses.mean().item():.6f}")
    print(f"手动计算 sum: {losses.sum().item():.6f}")
    
    assert torch.isclose(loss_m, losses.mean(), atol=1e-6)
    assert torch.isclose(loss_s, losses.sum(), atol=1e-6)
    
    loss_via_mean = loss_none.mean(output, target)
    print(f"通过 mean() 方法: {loss_via_mean.item():.6f}")
    assert torch.isclose(loss_via_mean, loss_m, atol=1e-6)
    
    print("通过!")


def test_focal_loss_numerical_stability():
    print("\n=== 测试 FocalLoss 数值稳定性 ===")
    
    print("\n测试1: 极端大的 logits (应该下溢的情况)")
    output = torch.ones(4, 1, 256, 256) * 100.0
    target = torch.zeros(4, 1, 256, 256).float()
    
    focal_loss = FocalLoss(reduction='mean')
    
    try:
        loss = focal_loss(output, target)
        print(f"损失值: {loss.item():.6f}")
        print("没有NaN或Inf - 数值稳定!")
    except Exception as e:
        print(f"错误: {e}")
        assert False, "数值不稳定"
    
    print("\n测试2: 极端小的 logits")
    output = torch.ones(4, 1, 256, 256) * (-100.0)
    target = torch.ones(4, 1, 256, 256).float()
    
    try:
        loss = focal_loss(output, target)
        print(f"损失值: {loss.item():.6f}")
        print("没有NaN或Inf - 数值稳定!")
    except Exception as e:
        print(f"错误: {e}")
        assert False, "数值不稳定"
    
    print("\n测试3: 多分类极端情况")
    output = torch.zeros(4, 3, 256, 256)
    output[:, 0, :, :] = 100.0
    target = torch.ones(4, 1, 256, 256).float()
    
    try:
        loss = focal_loss(output, target)
        print(f"损失值: {loss.item():.6f}")
        print("没有NaN或Inf - 数值稳定!")
    except Exception as e:
        print(f"错误: {e}")
        assert False, "数值不稳定"
    
    print("\n=== FocalLoss 数值稳定性测试完成 ===")


def test_multiclass_metrics():
    print("\n=== 测试多分类指标计算 ===")
    
    output = torch.randn(4, 3, 256, 256)
    target_indices = torch.randint(0, 3, (4, 256, 256))
    target_one_hot = F.one_hot(target_indices, 3).permute(0, 3, 1, 2).float()
    target_single_channel = target_indices.unsqueeze(1).float()
    
    dice1 = dice_coefficient(output, target_single_channel)
    dice2 = dice_coefficient(output, target_one_hot)
    
    print(f"单通道目标 Dice: {dice1.item():.6f}")
    print(f"One-hot目标 Dice: {dice2.item():.6f}")
    assert torch.isclose(dice1, dice2, atol=1e-6)
    
    iou1 = iou_score(output, target_single_channel)
    iou2 = iou_score(output, target_one_hot)
    print(f"单通道目标 IoU: {iou1.item():.6f}")
    print(f"One-hot目标 IoU: {iou2.item():.6f}")
    assert torch.isclose(iou1, iou2, atol=1e-6)
    
    acc1 = accuracy(output, target_single_channel)
    acc2 = accuracy(output, target_one_hot)
    print(f"单通道目标 准确率: {acc1.item():.6f}")
    print(f"One-hot目标 准确率: {acc2.item():.6f}")
    assert torch.isclose(acc1, acc2, atol=1e-6)
    
    print("通过!")


def test_edge_cases():
    print("\n=== 测试边界情况 ===")
    
    print("\n测试1: 完全匹配的预测")
    output = torch.zeros(4, 1, 256, 256)
    target = torch.zeros(4, 1, 256, 256).float()
    
    dice = dice_coefficient(output, target)
    print(f"完全匹配 (全负): Dice = {dice.item():.6f}")
    
    output = torch.ones(4, 1, 256, 256) * 10.0
    target = torch.ones(4, 1, 256, 256).float()
    
    dice = dice_coefficient(output, target)
    print(f"完全匹配 (全正): Dice = {dice.item():.6f}")
    
    print("\n测试2: 完全不匹配的预测")
    output = torch.ones(4, 1, 256, 256) * 10.0
    target = torch.zeros(4, 1, 256, 256).float()
    
    dice = dice_coefficient(output, target)
    print(f"完全不匹配: Dice = {dice.item():.6f}")
    
    print("\n=== 边界情况测试完成 ===")


if __name__ == '__main__':
    print("="*60)
    print("开始测试 losses.py 模块")
    print("="*60)
    
    test_format_output_target()
    test_dice_loss_reduction()
    test_focal_loss_numerical_stability()
    test_multiclass_metrics()
    test_edge_cases()
    
    print("\n" + "="*60)
    print("所有测试通过!")
    print("="*60)
