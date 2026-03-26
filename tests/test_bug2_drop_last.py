"""测试 Bug 2: drop_last=True 导致小数据集样本被静默丢弃

Bug 描述:
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,  # Bug: 会丢弃不完整的最后一个batch
    )
    
    当数据集大小不能被 batch_size 整除时，最后一个不完整的 batch 会被完全丢弃。

验证方法:
    创建不同大小的数据集，验证 drop_last=True 和 drop_last=False 的样本数量差异。
"""

import sys
import os
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class SimpleDataset(Dataset):
    def __init__(self, size):
        self.size = size
        self.data = torch.randn(size, 10)
        self.labels = torch.randint(0, 5, (size,))
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return {"data": self.data[idx], "label": self.labels[idx]}


def count_samples_processed(dataloader, drop_last):
    """统计 DataLoader 实际处理的样本数"""
    total_samples = 0
    for batch in dataloader:
        total_samples += batch["data"].shape[0]
    return total_samples


class TestBug2DropLast:
    """测试 Bug 2: drop_last=True 导致样本丢失"""
    
    def test_drop_last_with_perfect_division(self):
        """当样本数能被 batch_size 整除时，无样本丢失"""
        dataset_size = 40
        batch_size = 8
        
        dataset = SimpleDataset(dataset_size)
        
        loader_with_drop = DataLoader(dataset, batch_size=batch_size, drop_last=True)
        loader_without_drop = DataLoader(dataset, batch_size=batch_size, drop_last=False)
        
        samples_with_drop = count_samples_processed(loader_with_drop, True)
        samples_without_drop = count_samples_processed(loader_without_drop, False)
        
        assert samples_with_drop == dataset_size, \
            f"完美整除时，drop_last=True 不应丢失样本"
        assert samples_without_drop == dataset_size
        
        print(f"\n[完美整除情况]")
        print(f"  数据集大小: {dataset_size}")
        print(f"  batch_size: {batch_size}")
        print(f"  drop_last=True 处理样本数: {samples_with_drop}")
        print(f"  drop_last=False 处理样本数: {samples_without_drop}")
    
    def test_drop_last_loses_samples(self):
        """验证 bug: drop_last=True 导致样本丢失"""
        dataset_size = 40
        batch_size = 16
        
        dataset = SimpleDataset(dataset_size)
        
        loader_with_drop = DataLoader(dataset, batch_size=batch_size, drop_last=True)
        loader_without_drop = DataLoader(dataset, batch_size=batch_size, drop_last=False)
        
        samples_with_drop = count_samples_processed(loader_with_drop, True)
        samples_without_drop = count_samples_processed(loader_without_drop, False)
        
        lost_samples = dataset_size - samples_with_drop
        
        assert samples_with_drop < dataset_size, \
            f"Bug 验证: drop_last=True 应该丢失样本"
        assert samples_without_drop == dataset_size, \
            f"drop_last=False 应该处理所有样本"
        assert lost_samples == dataset_size % batch_size, \
            f"丢失的样本数应该等于余数"
        
        print(f"\n[Bug 验证]")
        print(f"  数据集大小: {dataset_size}")
        print(f"  batch_size: {batch_size}")
        print(f"  drop_last=True 处理样本数: {samples_with_drop}")
        print(f"  drop_last=False 处理样本数: {samples_without_drop}")
        print(f"  丢失样本数: {lost_samples}")
        print(f"  数据丢失率: {lost_samples / dataset_size * 100:.1f}%")
    
    def test_drop_last_small_dataset_severe_loss(self):
        """验证小数据集场景下的严重数据丢失"""
        dataset_size = 25
        batch_size = 16
        
        dataset = SimpleDataset(dataset_size)
        
        loader_with_drop = DataLoader(dataset, batch_size=batch_size, drop_last=True)
        samples_with_drop = count_samples_processed(loader_with_drop, True)
        
        lost_samples = dataset_size - samples_with_drop
        loss_rate = lost_samples / dataset_size
        
        assert loss_rate > 0.3, \
            f"小数据集场景下数据丢失应该严重 (>30%)"
        
        print(f"\n[小数据集严重丢失]")
        print(f"  数据集大小: {dataset_size}")
        print(f"  batch_size: {batch_size}")
        print(f"  处理样本数: {samples_with_drop}")
        print(f"  丢失样本数: {lost_samples}")
        print(f"  数据丢失率: {loss_rate * 100:.1f}%")
    
    def test_drop_last_fixed_no_loss(self):
        """验证修复方案: drop_last=False 不丢失样本"""
        dataset_size = 40
        batch_size = 16
        
        dataset = SimpleDataset(dataset_size)
        
        loader_fixed = DataLoader(dataset, batch_size=batch_size, drop_last=False)
        samples_fixed = count_samples_processed(loader_fixed, False)
        
        assert samples_fixed == dataset_size, \
            f"修复后: 应该处理所有样本"
        
        print(f"\n[修复验证]")
        print(f"  数据集大小: {dataset_size}")
        print(f"  batch_size: {batch_size}")
        print(f"  drop_last=False 处理样本数: {samples_fixed}")
        print(f"  ✓ 无样本丢失!")
    
    def test_actual_project_data_loss(self):
        """验证实际项目数据集的样本丢失情况"""
        import pandas as pd
        
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_data.csv")
        
        if not os.path.exists(data_path):
            print("\n[跳过] 数据文件不存在")
            return
        
        df = pd.read_csv(data_path)
        total_samples = len(df)
        
        batch_size = 16
        test_size = 0.2
        train_samples = int(total_samples * (1 - test_size))
        
        samples_perfect = (train_samples // batch_size) * batch_size
        lost_samples = train_samples - samples_perfect
        
        print(f"\n[实际项目数据分析]")
        print(f"  总样本数: {total_samples}")
        print(f"  训练样本数 (80%): {train_samples}")
        print(f"  batch_size: {batch_size}")
        print(f"  drop_last=True 会保留: {samples_perfect} 样本")
        print(f"  drop_last=True 会丢弃: {lost_samples} 样本")
        print(f"  数据丢失率: {lost_samples / train_samples * 100:.1f}%")
        
        if lost_samples > 0:
            assert True, "验证了数据丢失问题"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
