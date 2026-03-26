"""测试 Bug 4: 学习率调度器步进频率与总步数计算矛盾

Bug 描述:
    问题 1: total_steps = len(train_loader) * args.epochs
            但 scheduler.step() 只在每 grad_accum_steps 个 batch 后调用
            
    问题 2: 当 grad_accum_steps 不能整除 len(train_loader) 时，
            最后一个不完整的累积周期不会触发 scheduler.step()
            
    这两个问题结合导致余弦退火曲线的实际执行步数与预期严重不符。

验证方法:
    模拟不同场景下的训练过程，统计实际的 scheduler.step() 调用次数。
"""

import sys
import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 2)
    
    def forward(self, x):
        return self.linear(x)


def simulate_training(num_batches, epochs, grad_accum_steps, t_max):
    """模拟训练过程，返回 scheduler.step() 的实际调用次数和学习率变化"""
    model = SimpleModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=t_max)
    
    scheduler_steps = 0
    lr_history = [scheduler.get_last_lr()[0]]
    
    for epoch in range(epochs):
        for step in range(num_batches):
            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                scheduler_steps += 1
                lr_history.append(scheduler.get_last_lr()[0])
                optimizer.zero_grad()
    
    return scheduler_steps, lr_history


class TestBug4SchedulerStepMismatch:
    """测试 Bug 4: 学习率调度器步进频率与总步数计算矛盾"""
    
    def test_scheduler_steps_with_exact_division(self):
        """当 grad_accum_steps 能整除 num_batches 时的情况"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 4
        
        t_max_bug = num_batches * epochs
        t_max_fixed = (num_batches * epochs) // grad_accum_steps
        
        steps_bug, lr_bug = simulate_training(num_batches, epochs, grad_accum_steps, t_max_bug)
        steps_fixed, lr_fixed = simulate_training(num_batches, epochs, grad_accum_steps, t_max_fixed)
        
        expected_steps = (num_batches // grad_accum_steps) * epochs
        
        print(f"\n[完美整除情况]")
        print(f"  num_batches: {num_batches}")
        print(f"  grad_accum_steps: {grad_accum_steps}")
        print(f"  预期 scheduler.step() 调用次数: {expected_steps}")
        print(f"  Bug 版本 T_max: {t_max_bug}")
        print(f"  Bug 版本实际调用次数: {steps_bug}")
        print(f"  修复版本 T_max: {t_max_fixed}")
        print(f"  修复版本实际调用次数: {steps_fixed}")
        
        assert steps_bug == expected_steps
        assert steps_fixed == expected_steps
    
    def test_scheduler_steps_with_remainder(self):
        """当 grad_accum_steps 不能整除 num_batches 时的情况"""
        num_batches = 21
        epochs = 3
        grad_accum_steps = 4
        
        t_max_bug = num_batches * epochs
        t_max_fixed = (num_batches * epochs) // grad_accum_steps
        
        steps_bug, _ = simulate_training(num_batches, epochs, grad_accum_steps, t_max_bug)
        steps_fixed, _ = simulate_training(num_batches, epochs, grad_accum_steps, t_max_fixed)
        
        full_accum_cycles = num_batches // grad_accum_steps
        expected_steps_per_epoch = full_accum_cycles
        expected_steps = expected_steps_per_epoch * epochs
        
        print(f"\n[有余数情况]")
        print(f"  num_batches: {num_batches}")
        print(f"  grad_accum_steps: {grad_accum_steps}")
        print(f"  每个 epoch 完整累积周期数: {full_accum_cycles}")
        print(f"  每个 epoch 剩余 batch 数: {num_batches % grad_accum_steps}")
        print(f"  预期 scheduler.step() 调用次数: {expected_steps}")
        print(f"  Bug 版本 T_max: {t_max_bug}")
        print(f"  Bug 版本实际调用次数: {steps_bug}")
        print(f"  修复版本 T_max: {t_max_fixed}")
        print(f"  修复版本实际调用次数: {steps_fixed}")
        
        assert steps_bug == expected_steps
        assert steps_fixed == expected_steps
    
    def test_bug_causes_incomplete_cosine_curve(self):
        """验证 bug 导致余弦曲线不完整"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 2
        
        t_max_bug = num_batches * epochs
        
        steps, lr_history = simulate_training(num_batches, epochs, grad_accum_steps, t_max_bug)
        
        initial_lr = lr_history[0]
        final_lr = lr_history[-1]
        
        expected_min_lr = initial_lr * (1 + torch.cos(torch.tensor(torch.pi))) / 2
        
        print(f"\n[Bug 导致曲线不完整]")
        print(f"  T_max 设置: {t_max_bug}")
        print(f"  实际步数: {steps}")
        print(f"  初始学习率: {initial_lr:.6f}")
        print(f"  最终学习率: {final_lr:.6f}")
        print(f"  理论最小值: {expected_min_lr:.6f}")
        print(f"  曲线完成度: {steps / t_max_bug * 100:.1f}%")
        
        assert steps < t_max_bug, "实际步数应该小于 T_max"
        assert abs(final_lr - expected_min_lr) > 1e-6, "最终学习率不应该是最小值"
    
    def test_fixed_version_completes_curve(self):
        """验证修复后余弦曲线完整执行"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 2
        
        t_max_fixed = (num_batches * epochs) // grad_accum_steps
        
        steps, lr_history = simulate_training(num_batches, epochs, grad_accum_steps, t_max_fixed)
        
        initial_lr = lr_history[0]
        final_lr = lr_history[-1]
        
        expected_min_lr = initial_lr * (1 + torch.cos(torch.tensor(torch.pi))) / 2
        
        print(f"\n[修复后曲线完整]")
        print(f"  T_max 设置: {t_max_fixed}")
        print(f"  实际步数: {steps}")
        print(f"  初始学习率: {initial_lr:.6f}")
        print(f"  最终学习率: {final_lr:.6f}")
        print(f"  理论最小值: {expected_min_lr:.6f}")
        
        assert steps == t_max_fixed, "实际步数应该等于 T_max"
        assert abs(final_lr - expected_min_lr) < 1e-5, "最终学习率应该接近最小值"
    
    def test_mathematical_contradiction(self):
        """验证数学矛盾: T_max 与实际步数的关系"""
        test_cases = [
            (20, 3, 2),
            (21, 3, 4),
            (100, 5, 3),
            (50, 10, 7),
        ]
        
        print(f"\n[数学矛盾验证]")
        print(f"  {'batches':>8} {'epochs':>6} {'accum':>6} {'T_max(bug)':>12} {'实际步数':>10} {'差异':>8}")
        print(f"  {'-'*8} {'-'*6} {'-'*6} {'-'*12} {'-'*10} {'-'*8}")
        
        for num_batches, epochs, grad_accum_steps in test_cases:
            t_max_bug = num_batches * epochs
            actual_steps = (num_batches // grad_accum_steps) * epochs
            difference = t_max_bug - actual_steps
            
            print(f"  {num_batches:>8} {epochs:>6} {grad_accum_steps:>6} {t_max_bug:>12} {actual_steps:>10} {difference:>8}")
            
            assert actual_steps != t_max_bug, \
                f"T_max ({t_max_bug}) 与实际步数 ({actual_steps}) 不应该相等"
    
    def test_real_world_scenario(self):
        """测试真实场景: 40样本, batch_size=16, grad_accum=2"""
        total_samples = 40
        test_size = 0.2
        train_samples = int(total_samples * (1 - test_size))
        batch_size = 16
        grad_accum_steps = 2
        epochs = 5
        
        num_batches = train_samples // batch_size
        
        t_max_bug = num_batches * epochs
        actual_steps = (num_batches // grad_accum_steps) * epochs
        t_max_fixed = actual_steps
        
        print(f"\n[真实场景模拟]")
        print(f"  总样本数: {total_samples}")
        print(f"  训练样本数: {train_samples}")
        print(f"  batch_size: {batch_size}")
        print(f"  num_batches: {num_batches}")
        print(f"  grad_accum_steps: {grad_accum_steps}")
        print(f"  epochs: {epochs}")
        print(f"  ---")
        print(f"  Bug 版本 T_max: {t_max_bug}")
        print(f"  实际 scheduler.step() 调用次数: {actual_steps}")
        print(f"  修复版本 T_max: {t_max_fixed}")
        print(f"  Bug 导致曲线完成度: {actual_steps / t_max_bug * 100:.1f}%")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
