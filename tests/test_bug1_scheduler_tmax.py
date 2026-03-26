"""测试 Bug 1: 学习率调度器的 T_max 计算未考虑梯度累积

Bug 描述:
    total_steps = len(train_loader) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    
    T_max 应该是 scheduler.step() 的总调用次数，但代码中：
    - total_steps 计算的是总 batch 数
    - scheduler.step() 只在每 grad_accum_steps 个 batch 后调用一次
    - 导致余弦退火曲线只走了一半

验证方法:
    模拟训练过程，统计 scheduler.step() 的实际调用次数，
    与 T_max 比较，验证是否匹配。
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


def simulate_training_with_bug(num_batches, epochs, grad_accum_steps):
    """模拟有 bug 的训练过程，返回 scheduler.step() 的调用次数"""
    model = SimpleModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    total_steps_with_bug = num_batches * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps_with_bug)
    
    scheduler_step_count = 0
    initial_lr = optimizer.param_groups[0]['lr']
    
    for epoch in range(epochs):
        for step in range(num_batches):
            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                scheduler_step_count += 1
                optimizer.zero_grad()
    
    final_lr = scheduler.get_last_lr()[0]
    return scheduler_step_count, total_steps_with_bug, initial_lr, final_lr


def simulate_training_fixed(num_batches, epochs, grad_accum_steps):
    """模拟修复后的训练过程"""
    model = SimpleModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    total_steps_fixed = (num_batches * epochs) // grad_accum_steps
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps_fixed)
    
    scheduler_step_count = 0
    initial_lr = optimizer.param_groups[0]['lr']
    
    for epoch in range(epochs):
        for step in range(num_batches):
            if (step + 1) % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                scheduler_step_count += 1
                optimizer.zero_grad()
    
    final_lr = scheduler.get_last_lr()[0]
    return scheduler_step_count, total_steps_fixed, initial_lr, final_lr


class TestBug1SchedulerTMax:
    """测试 Bug 1: 学习率调度器 T_max 计算错误"""
    
    def test_scheduler_step_count_matches_tmax_with_bug(self):
        """验证 bug 情况: scheduler.step() 调用次数与 T_max 不匹配"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 2
        
        step_count, t_max, _, _ = simulate_training_with_bug(
            num_batches, epochs, grad_accum_steps
        )
        
        expected_step_count = (num_batches * epochs) // grad_accum_steps
        
        assert step_count == expected_step_count, \
            f"实际调用次数 {step_count} 应该等于 {expected_step_count}"
        
        assert step_count != t_max, \
            f"Bug 验证: step_count ({step_count}) != T_max ({t_max})"
        
        print(f"\n[Bug 验证]")
        print(f"  T_max 设置值: {t_max}")
        print(f"  scheduler.step() 实际调用次数: {step_count}")
        print(f"  差异: {t_max - step_count} 步")
    
    def test_scheduler_cosine_curve_incomplete_with_bug(self):
        """验证 bug 导致余弦曲线只走了一半"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 2
        
        _, t_max, initial_lr, final_lr = simulate_training_with_bug(
            num_batches, epochs, grad_accum_steps
        )
        
        expected_final_lr = initial_lr * (1 + torch.cos(torch.tensor(3.14159))) / 2
        expected_final_lr = expected_final_lr.item()
        
        assert abs(final_lr - expected_final_lr) > 1e-6, \
            f"Bug 验证: 最终学习率 {final_lr:.6f} 不应该接近理论最小值 {expected_final_lr:.6f}"
        
        print(f"\n[Bug 影响]")
        print(f"  初始学习率: {initial_lr:.6f}")
        print(f"  最终学习率: {final_lr:.6f}")
        print(f"  理论最小值: {expected_final_lr:.6f}")
        print(f"  学习率未充分衰减!")
    
    def test_scheduler_fixed_matches_tmax(self):
        """验证修复后: scheduler.step() 调用次数与 T_max 匹配"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 2
        
        step_count, t_max, _, _ = simulate_training_fixed(
            num_batches, epochs, grad_accum_steps
        )
        
        assert step_count == t_max, \
            f"修复后: step_count ({step_count}) 应该等于 T_max ({t_max})"
        
        print(f"\n[修复验证]")
        print(f"  T_max 设置值: {t_max}")
        print(f"  scheduler.step() 实际调用次数: {step_count}")
        print(f"  ✓ 匹配!")
    
    def test_scheduler_fixed_cosine_curve_complete(self):
        """验证修复后: 余弦曲线完整执行"""
        num_batches = 20
        epochs = 3
        grad_accum_steps = 2
        
        _, t_max, initial_lr, final_lr = simulate_training_fixed(
            num_batches, epochs, grad_accum_steps
        )
        
        expected_final_lr = initial_lr * (1 + torch.cos(torch.tensor(3.14159))) / 2
        expected_final_lr = expected_final_lr.item()
        
        assert abs(final_lr - expected_final_lr) < 1e-5, \
            f"修复后: 最终学习率 {final_lr:.6f} 应该接近理论最小值 {expected_final_lr:.6f}"
        
        print(f"\n[修复效果]")
        print(f"  初始学习率: {initial_lr:.6f}")
        print(f"  最终学习率: {final_lr:.6f}")
        print(f"  理论最小值: {expected_final_lr:.6f}")
        print(f"  ✓ 学习率正确衰减到最小值!")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
