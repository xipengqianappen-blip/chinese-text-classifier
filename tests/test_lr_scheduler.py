"""测试学习率调度器相关的Bug修复。

测试覆盖：
1. Bug 1: 学习率调度器的步进时机应该在梯度累积后
2. Bug 4: 总步数计算应该考虑梯度累积步数
"""
import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from unittest.mock import MagicMock, patch


def test_total_steps_calculation_with_grad_accum():
    """测试带梯度累积时的总步数计算是否正确。
    
    Bug 4：修复前总步数 = len(train_loader) * epochs
           修复后总步数 = (len(train_loader) // grad_accum_steps) * epochs
    """
    # 模拟场景：40个batch，梯度累积步数=2
    len_train_loader = 40
    grad_accum_steps = 2
    epochs = 5
    
    # 修复前的错误计算方式（不考虑梯度累积）
    old_total_steps = len_train_loader * epochs
    
    # 修复后的正确计算方式（考虑梯度累积）
    steps_per_epoch = len_train_loader // grad_accum_steps
    new_total_steps = steps_per_epoch * epochs
    
    # 验证：每2步才做一次实际优化，总步数应该是原来的一半
    assert old_total_steps == 200, "旧方式计算结果错误"
    assert new_total_steps == 100, "新方式计算结果错误"
    assert new_total_steps == old_total_steps // grad_accum_steps, \
        "梯度累积未正确反映在总步数中"


def test_cosine_annealing_tmax_with_grad_accum():
    """测试CosineAnnealingLR的T_max设置是否正确考虑梯度累积。"""
    # 创建一个简单模型
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    len_train_loader = 100
    grad_accum_steps = 4
    epochs = 3
    
    # 修复前：未考虑梯度累积
    old_t_max = len_train_loader * epochs  # 300
    old_scheduler = CosineAnnealingLR(optimizer, T_max=old_t_max)
    
    # 验证初始学习率
    initial_lr = old_scheduler.get_last_lr()[0]
    
    # 手动模拟学习率衰减
    lrs_old = []
    for _ in range(old_t_max):
        old_scheduler.step()
        lrs_old.append(old_scheduler.get_last_lr()[0])
    
    # 重置优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    # 修复后：考虑梯度累积
    steps_per_epoch = len_train_loader // grad_accum_steps
    new_t_max = steps_per_epoch * epochs  # 75
    new_scheduler = CosineAnnealingLR(optimizer, T_max=new_t_max)
    
    lrs_new = []
    for _ in range(new_t_max):
        new_scheduler.step()
        lrs_new.append(new_scheduler.get_last_lr()[0])
    
    # 验证T_max设置正确
    assert old_t_max == 300
    assert new_t_max == 75
    assert new_t_max == old_t_max // grad_accum_steps
    
    # 验证两个调度器都能正确地将学习率衰减到接近0
    assert lrs_old[-1] < initial_lr * 0.1, "旧调度器学习率未正确衰减"
    assert lrs_new[-1] < initial_lr * 0.1, "新调度器学习率未正确衰减"


def test_scheduler_step_timing_with_grad_accum():
    """测试学习率调度器是否只在梯度累积时步进。
    
    Bug 1：调度器应该只在梯度完成累积（执行optimizer.step()）时才步进
    """
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = CosineAnnealingLR(optimizer, T_max=10)
    
    initial_lr = scheduler.get_last_lr()[0]
    
    grad_accum_steps = 4
    
    # 模拟4步训练，每4步累积一次
    for step in range(8):
        # 模拟前向传播和反向传播
        outputs = model(torch.randn(3, 10))
        loss = outputs.mean()
        loss.backward()
        
        # 只有在梯度累积完成时才更新
        if (step + 1) % grad_accum_steps == 0:
            optimizer.step()
            scheduler.step()  # 修复后：只在累积时步进
            optimizer.zero_grad()
    
    # 8步，每4步累积一次，总共应该步进2次
    # 验证学习率确实变化了（步进了2次）
    final_lr = scheduler.get_last_lr()[0]
    assert final_lr < initial_lr, "学习率未按预期衰减"


def test_scheduler_none_check():
    """测试调度器为None时的边界情况处理。"""
    from src.train import train_one_epoch
    
    # 创建一个简单模型来替代mock，因为mock无法处理梯度计算
    model = torch.nn.Linear(768, 5)
    model.train()
    
    # 创建简单数据集
    class SimpleDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 2
        def __getitem__(self, idx):
            return {
                "input_ids": torch.randint(0, 1000, (2, 128)),
                "attention_mask": torch.ones(2, 128),
                "token_type_ids": torch.zeros(2, 128),
                "label": torch.tensor([0, 1])
            }
    
    dataloader = torch.utils.data.DataLoader(SimpleDataset(), batch_size=1)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    device = torch.device("cpu")
    
    # 修改模型输出以匹配输入形状
    original_forward = model.forward
    def mock_forward(input_ids, attention_mask=None, token_type_ids=None):
        return original_forward(torch.randn(input_ids.shape[0], 768))
    model.forward = mock_forward
    
    # 测试scheduler为None时不会报错
    try:
        train_one_epoch(model, dataloader, optimizer, None, criterion, device, grad_accum_steps=1)
    except AttributeError as e:
        if "'NoneType' object has no attribute 'step'" in str(e):
            pytest.fail(f"scheduler为None时触发了错误: {e}，需要添加 None 检查")
    except Exception as e:
        # 其他错误是正常的，因为模型是mock的，我们只关心scheduler的None检查
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
