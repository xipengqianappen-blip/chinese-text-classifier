"""
测试Bug: 小数据集场景下训练样本被静默丢弃

Bug位置: src/dataset.py 第110行 drop_last=True

Bug描述:
    DataLoader的drop_last=True会导致最后一个不完整的批次被丢弃。
    在小数据集场景下，这会导致部分样本永远参与不了训练。

测试方法:
    创建一个小的数据集，使用DataLoader加载，验证所有样本是否都被使用。
"""

import pytest
import torch
from torch.utils.data import Dataset, DataLoader


class DummyDataset(Dataset):
    """模拟数据集，用于测试。"""
    
    def __init__(self, size):
        self.size = size
        self.data = list(range(size))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {"id": torch.tensor(self.data[idx]), "label": torch.tensor(0)}


def test_drop_last_causes_data_loss():
    """
    验证drop_last=True会导致数据丢失。
    
    场景: 100条样本，batch_size=16
    - 预期批次: 7个批次 (前6个完整，最后1个只有4条)
    - 当drop_last=True时，最后4条会被丢弃
    - 当drop_last=False时，所有100条都会被使用
    """
    dataset = DummyDataset(size=100)
    batch_size = 16
    
    # 模拟当前代码的行为 (drop_last=True)
    loader_with_drop = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,  # Bug所在
    )
    
    # 计算实际使用的样本数
    used_samples_with_drop = 0
    for batch in loader_with_drop:
        used_samples_with_drop += len(batch["id"])
    
    # 模拟修复后的行为 (drop_last=False)
    loader_without_drop = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,  # 修复后
    )
    
    used_samples_without_drop = 0
    for batch in loader_without_drop:
        used_samples_without_drop += len(batch["id"])
    
    # 验证Bug存在: drop_last=True会导致样本丢失
    print(f"总样本数: {len(dataset)}")
    print(f"drop_last=True时使用的样本数: {used_samples_with_drop}")
    print(f"drop_last=False时使用的样本数: {used_samples_without_drop}")
    
    # 断言: Bug存在时应该丢失样本
    assert used_samples_with_drop < len(dataset), \
        "Bug验证失败: drop_last=True应该导致样本丢失"
    
    # 断言: 修复后应该使用所有样本
    assert used_samples_without_drop == len(dataset), \
        "修复验证失败: drop_last=False应该使用所有样本"
    
    # 计算丢失的样本数
    lost_samples = len(dataset) - used_samples_with_drop
    print(f"\nBug影响: 每轮训练丢失 {lost_samples} 条样本 ({lost_samples/len(dataset)*100:.1f}%)")
    
    # 在小数据集场景下，这个比例可能很高
    assert lost_samples > 0, "应该检测到样本丢失"


def test_small_dataset_data_loss_percentage():
    """
    验证在小数据集场景下，数据丢失比例可能很高。
    
    例如: 20条样本，batch_size=16
    - 只有16条参与训练，4条(20%)被丢弃
    """
    dataset = DummyDataset(size=20)
    batch_size = 16
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    
    used = sum(len(batch["id"]) for batch in loader)
    lost_percentage = (len(dataset) - used) / len(dataset) * 100
    
    print(f"\n小数据集场景 (20条样本, batch_size=16):")
    print(f"使用样本: {used}, 丢失比例: {lost_percentage:.1f}%")
    
    assert lost_percentage == 20.0, f"预期丢失20%数据，实际丢失{lost_percentage}%"


if __name__ == "__main__":
    test_drop_last_causes_data_loss()
    test_small_dataset_data_loss_percentage()
    print("\n所有测试通过！Bug已被验证。")
