"""测试DataLoader的drop_last参数问题。

测试覆盖：
1. Bug 2: 小数据集场景下训练样本被静默丢弃的问题
"""
import pytest
import torch
from torch.utils.data import Dataset, DataLoader


class DummyDataset(Dataset):
    """用于测试的虚拟数据集"""
    def __init__(self, size):
        self.size = size
        
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor([idx] * 10),
            "label": torch.tensor(idx % 5),
        }


def test_drop_last_true_vs_false():
    """测试drop_last参数对样本数量的影响。
    
    Bug 2：当drop_last=True时，如果数据集大小不能被batch_size整除，
           最后一个不完整的batch会被丢弃，导致样本永远不参与训练。
    """
    dataset_size = 33  # 不能被8整除的数
    batch_size = 8
    
    dataset = DummyDataset(dataset_size)
    
    # drop_last=True: 会丢弃最后不完整的batch
    loader_drop = DataLoader(dataset, batch_size=batch_size, drop_last=True)
    batches_drop = list(loader_drop)
    total_samples_drop = sum(batch["input_ids"].shape[0] for batch in batches_drop)
    
    # drop_last=False: 保留所有样本
    loader_keep = DataLoader(dataset, batch_size=batch_size, drop_last=False)
    batches_keep = list(loader_keep)
    total_samples_keep = sum(batch["input_ids"].shape[0] for batch in batches_keep)
    
    # 验证：drop_last=True会丢失样本
    assert total_samples_drop == 32, f"预期32个样本，实际{total_samples_drop}个"
    assert total_samples_keep == 33, f"预期33个样本，实际{total_samples_keep}个"
    assert total_samples_drop < total_samples_keep, "drop_last=True应该丢失样本"
    assert total_samples_keep == dataset_size, "drop_last=False应该保留所有样本"


def test_small_dataset_drop_last_problem():
    """测试小数据集场景下drop_last=True的严重问题。
    
    在小数据集（如只有10个样本）的情况下，如果batch_size=16，
    drop_last=True会导致所有样本都被丢弃！
    """
    dataset_size = 10  # 很小的数据集
    batch_size = 16    # batch_size大于数据集大小
    
    dataset = DummyDataset(dataset_size)
    
    # drop_last=True: 因为只有10个样本 < batch_size=16，所以所有样本都被丢弃
    loader_drop = DataLoader(dataset, batch_size=batch_size, drop_last=True)
    batches_drop = list(loader_drop)
    total_samples_drop = sum(batch["input_ids"].shape[0] for batch in batches_drop) if batches_drop else 0
    
    # drop_last=False: 保留所有样本在一个batch中
    loader_keep = DataLoader(dataset, batch_size=batch_size, drop_last=False)
    batches_keep = list(loader_keep)
    total_samples_keep = sum(batch["input_ids"].shape[0] for batch in batches_keep)
    
    # 关键验证：小数据集+大batch_size时，drop_last=True会丢失所有样本
    assert total_samples_drop == 0, f"drop_last=True在小数据集上应丢失所有样本，实际得到{total_samples_drop}"
    assert total_samples_keep == 10, f"drop_last=False应保留所有样本，实际得到{total_samples_keep}"


def test_dataloader_batch_count():
    """测试不同drop_last设置下的batch数量。"""
    dataset_size = 25
    batch_size = 10
    
    dataset = DummyDataset(dataset_size)
    
    loader_drop = DataLoader(dataset, batch_size=batch_size, drop_last=True)
    loader_keep = DataLoader(dataset, batch_size=batch_size, drop_last=False)
    
    # drop_last=True: 2 batches (20 samples)
    # drop_last=False: 3 batches (25 samples)
    assert len(list(loader_drop)) == 2, "drop_last=True应该只有2个batch"
    assert len(list(loader_keep)) == 3, "drop_last=False应该有3个batch"


def test_dataset_module_drop_last_setting():
    """验证dataset.py模块中create_dataloaders的drop_last设置是否正确。
    
    验证修复后：drop_last=False
    """
    from src.dataset import create_dataloaders
    
    # 创建小数据集
    train_dataset = DummyDataset(33)
    val_dataset = DummyDataset(10)
    
    train_loader, val_loader = create_dataloaders(
        train_dataset, val_dataset, batch_size=8
    )
    
    # 验证train_loader的drop_last设置
    # 通过生成数据来检查是否保留所有样本
    train_batches = list(train_loader)
    total_train_samples = sum(batch["input_ids"].shape[0] for batch in train_batches)
    
    assert total_train_samples == 33, f"训练集应该有33个样本，但实际只有{total_train_samples}个"
    assert len(train_batches) == 5, f"训练集应该有5个batch，但实际有{len(train_batches)}个"  # 8*4 + 1 = 33


def test_training_samples_complete_coverage():
    """测试训练样本是否能被完整访问（无丢失）。"""
    dataset_size = 100
    batch_size = 7  # 不能整除的batch_size
    
    dataset = DummyDataset(dataset_size)
    loader = DataLoader(dataset, batch_size=batch_size, drop_last=False, shuffle=False)
    
    # 收集所有看到的样本ID
    seen_ids = []
    for batch in loader:
        seen_ids.extend(batch["input_ids"][:, 0].tolist())
    
    # 验证样本数量完整
    assert len(seen_ids) == dataset_size, f"样本数量不完整，预期{dataset_size}，实际{len(seen_ids)}"
    
    # 验证所有样本都是唯一的且覆盖完整
    seen_ids_set = set(seen_ids)
    assert len(seen_ids_set) == dataset_size, "存在重复或丢失的样本"
    assert seen_ids_set == set(range(dataset_size)), "未覆盖所有样本ID"


def test_drop_last_effect_on_training():
    """模拟训练过程，验证drop_last对样本利用率的影响。"""
    from collections import Counter
    
    dataset_size = 47
    batch_size = 10
    epochs = 3
    
    dataset = DummyDataset(dataset_size)
    
    # 使用drop_last=False（修复后）
    loader = DataLoader(dataset, batch_size=batch_size, drop_last=False, shuffle=True)
    
    sample_counter = Counter()
    
    for epoch in range(epochs):
        for batch in loader:
            ids = batch["input_ids"][:, 0].tolist()
            sample_counter.update(ids)
    
    # 每个样本应该至少出现几次（shuffle=True）
    # 在drop_last=False情况下，所有样本都有机会被看到
    all_samples_seen = set(sample_counter.keys())
    assert len(all_samples_seen) == dataset_size, \
        f"drop_last=False下应该所有样本都被看到，但实际只看到{len(all_samples_seen)}/{dataset_size}"
    
    # 每个样本出现的频率应该大致相等
    min_count = min(sample_counter.values())
    max_count = max(sample_counter.values())
    assert max_count - min_count <= 1, \
        f"样本出现频率差异过大: {min_count} - {max_count}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
