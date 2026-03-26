"""
测试Bug: 学习率调度器的步进频率与总步数计算方式矛盾

Bug位置: src/train.py 第162-163行和第55行

Bug描述:
    1. total_steps = len(train_loader) * epochs 计算的是总batch数
    2. 但scheduler.step()只在梯度累积完成时才调用
    3. 当grad_accum_steps=2时，实际更新次数是total_steps/2
    4. 这导致T_max设置过大，余弦曲线只走了一半

测试方法:
    模拟训练过程，验证学习率调度是否正确。
"""

import pytest
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import math


def simulate_training_buggy(
    num_batches, 
    epochs, 
    grad_accum_steps, 
    initial_lr
):
    """
    模拟当前代码的学习率调度行为 (有Bug)。
    
    Bug: T_max设置为num_batches * epochs，但scheduler.step()只在
         梯度累积完成时调用，导致实际步数不足。
    """
    # 创建一个简单的模型
    model = nn.Linear(10, 5)
    optimizer = AdamW(model.parameters(), lr=initial_lr)
    
    # Bug: T_max设置为总batch数，没有考虑梯度累积
    total_steps = num_batches * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    
    lr_history = []
    step_count = 0
    
    for epoch in range(epochs):
        for step in range(num_batches):
            # 模拟前向和反向
            x = torch.randn(2, 10)
            loss = model(x).sum()
            loss.backward()
            
            # 只在梯度累积完成时更新
            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step_count += 1
            
            lr_history.append(scheduler.get_last_lr()[0])
    
    return lr_history, step_count, total_steps


def simulate_training_fixed(
    num_batches, 
    epochs, 
    grad_accum_steps, 
    initial_lr
):
    """
    模拟修复后的学习率调度行为。
    
    修复: T_max应该设置为实际的参数更新次数。
    """
    model = nn.Linear(10, 5)
    optimizer = AdamW(model.parameters(), lr=initial_lr)
    
    # 修复: 计算实际的更新次数
    updates_per_epoch = (num_batches + grad_accum_steps - 1) // grad_accum_steps
    total_updates = updates_per_epoch * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_updates)
    
    lr_history = []
    step_count = 0
    
    for epoch in range(epochs):
        for step in range(num_batches):
            x = torch.randn(2, 10)
            loss = model(x).sum()
            loss.backward()
            
            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step_count += 1
            
            lr_history.append(scheduler.get_last_lr()[0])
    
    return lr_history, step_count, total_updates


def test_lr_scheduler_mismatch():
    """
    验证学习率调度器的T_max与实际步数不匹配。
    
    场景: 10个batch, 2个epoch, grad_accum_steps=2
    - 总batch数: 20
    - 实际更新次数: 10 (每2个batch更新一次)
    - Bug: T_max=20，但实际只step了10次
    - 结果: 余弦曲线只走了一半
    """
    num_batches = 10
    epochs = 2
    grad_accum_steps = 2
    initial_lr = 2e-5
    
    # Bug版本
    lr_buggy, steps_buggy, tmax_buggy = simulate_training_buggy(
        num_batches, epochs, grad_accum_steps, initial_lr
    )
    
    # 修复版本
    lr_fixed, steps_fixed, tmax_fixed = simulate_training_fixed(
        num_batches, epochs, grad_accum_steps, initial_lr
    )
    
    print(f"\n训练配置: {num_batches} batches, {epochs} epochs, grad_accum={grad_accum_steps}")
    print(f"Bug版本: T_max={tmax_buggy}, 实际step次数={steps_buggy}")
    print(f"修复版本: T_max={tmax_fixed}, 实际step次数={steps_fixed}")
    
    # Bug: T_max > 实际step次数
    assert tmax_buggy > steps_buggy, \
        f"Bug验证: T_max({tmax_buggy})应该大于实际step次数({steps_buggy})"
    
    # 修复后: T_max == 实际step次数
    assert tmax_fixed == steps_fixed, \
        f"修复验证: T_max({tmax_fixed})应该等于实际step次数({steps_fixed})"
    
    # 验证学习率变化
    print(f"\n学习率变化 (Bug版本最后5个值):")
    for i, lr in enumerate(lr_buggy[-5:]):
        print(f"  Step {len(lr_buggy)-5+i}: {lr:.2e}")
    
    print(f"\n学习率变化 (修复版本最后5个值):")
    for i, lr in enumerate(lr_fixed[-5:]):
        print(f"  Step {len(lr_fixed)-5+i}: {lr:.2e}")
    
    # Bug版本的学习率在结束时应该还很高 (曲线只走了一半)
    # 修复版本的学习率应该接近0 (曲线走完了)
    print(f"\nBug版本最终学习率: {lr_buggy[-1]:.2e}")
    print(f"修复版本最终学习率: {lr_fixed[-1]:.2e}")
    
    # 修复版本的最后学习率应该接近0 (CosineAnnealingLR会降到eta_min=0)
    assert lr_fixed[-1] < lr_buggy[-1], \
        "修复版本的学习率应该降得更低"


def test_cosine_curve_completeness():
    """
    验证余弦退火曲线是否完整走完。
    
    CosineAnnealingLR的公式:
    lr = eta_min + (initial_lr - eta_min) * (1 + cos(pi * epoch / T_max)) / 2
    
    当epoch == T_max时，cos(pi) = -1，lr应该降到eta_min (默认0)。
    """
    initial_lr = 2e-5
    
    # 场景: 100个batch, grad_accum=2
    # Bug: T_max=100, 实际step=50
    # 修复: T_max=50, 实际step=50
    
    lr_buggy, steps_buggy, tmax_buggy = simulate_training_buggy(
        num_batches=100, epochs=1, grad_accum_steps=2, initial_lr=initial_lr
    )
    
    lr_fixed, steps_fixed, tmax_fixed = simulate_training_fixed(
        num_batches=100, epochs=1, grad_accum_steps=2, initial_lr=initial_lr
    )
    
    # 计算理论上的最小学习率 (当T_max与实际步数匹配时，应该接近0)
    # 由于CosineAnnealingLR默认eta_min=0，当step == T_max时lr应该接近0
    
    print(f"\n余弦曲线完整性测试:")
    print(f"Bug版本: T_max={tmax_buggy}, 实际steps={steps_buggy}")
    print(f"  最后学习率: {lr_buggy[-1]:.6e} (应该接近0但没有)")
    
    print(f"修复版本: T_max={tmax_fixed}, 实际steps={steps_fixed}")
    print(f"  最后学习率: {lr_fixed[-1]:.6e} (应该接近0)")
    
    # 修复版本的最后学习率应该非常接近0
    assert lr_fixed[-1] < 1e-10, \
        f"修复版本的最后学习率应该接近0，实际是{lr_fixed[-1]}"
    
    # Bug版本的最后学习率应该还比较高 (余弦曲线只走了一半，在pi/2处)
    # cos(pi/2) = 0, 所以lr = initial_lr / 2
    expected_buggy_lr = initial_lr / 2
    assert abs(lr_buggy[-1] - expected_buggy_lr) < 1e-6, \
        f"Bug版本学习率应该约等于{expected_buggy_lr:.2e}，实际是{lr_buggy[-1]:.2e}"
    
    print(f"\n结论: Bug导致余弦曲线只走了一半，学习率没有降到预期值")


def test_lr_warmup_behavior():
    """
    验证学习率在训练初期的行为。
    
    由于T_max设置过大，学习率衰减会非常缓慢。
    """
    initial_lr = 2e-5
    
    lr_buggy, _, _ = simulate_training_buggy(
        num_batches=100, epochs=5, grad_accum_steps=2, initial_lr=initial_lr
    )
    
    lr_fixed, _, _ = simulate_training_fixed(
        num_batches=100, epochs=5, grad_accum_steps=2, initial_lr=initial_lr
    )
    
    # 检查训练中途的学习率
    mid_point = len(lr_buggy) // 2
    
    print(f"\n训练中途学习率对比 (第{mid_point}步):")
    print(f"  Bug版本: {lr_buggy[mid_point]:.2e}")
    print(f"  修复版本: {lr_fixed[mid_point]:.2e}")
    
    # Bug版本的学习率衰减更慢
    assert lr_buggy[mid_point] > lr_fixed[mid_point], \
        "Bug版本的学习率衰减应该更慢"
    
    print("\n影响: 学习率调度错乱导致模型无法按预期收敛")


if __name__ == "__main__":
    test_lr_scheduler_mismatch()
    test_cosine_curve_completeness()
    test_lr_warmup_behavior()
    print("\n所有测试通过！Bug已被验证。")
