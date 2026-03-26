"""测试 create_dataloaders 函数处理 None 输入的功能。

对应 Bug: evaluate.py 中调用 create_dataloaders(None, val_dataset) 时可能出错，
因为原函数假设 train_dataset 不为 None。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch
from dataset import create_dataloaders, ChineseTextDataset, get_tokenizer


class TestDataLoadersNoneSafe:
    """测试 create_dataloaders 函数处理 None 输入的安全性。"""
    
    def setup_method(self):
        """初始化测试数据。"""
        self.tokenizer = get_tokenizer()
        self.texts = ["你好世界", "测试文本", "另一个例子"]
        self.labels = [0, 1, 2]
    
    def test_create_dataloaders_with_none_train_dataset(self):
        """测试 train_dataset 为 None 时返回 (None, val_loader)。"""
        val_dataset = ChineseTextDataset(self.texts, self.labels, self.tokenizer, max_length=32)
        
        # 原代码这里会出错，因为 train_dataset=None 时 DataLoader 无法创建
        train_loader, val_loader = create_dataloaders(None, val_dataset, batch_size=2)
        
        # 当 train_dataset 为 None 时，train_loader 应该也是 None
        assert train_loader is None, "train_dataset 为 None 时，train_loader 应该返回 None"
        
        # val_loader 应该正常创建
        assert val_loader is not None, "val_loader 不应该为 None"
        
        # 验证 val_loader 可以正常迭代
        batch = next(iter(val_loader))
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "label" in batch
    
    def test_create_dataloaders_with_both_datasets(self):
        """测试两个数据集都提供时正常工作。"""
        train_dataset = ChineseTextDataset(self.texts, self.labels, self.tokenizer, max_length=32)
        val_dataset = ChineseTextDataset(self.texts, self.labels, self.tokenizer, max_length=32)
        
        train_loader, val_loader = create_dataloaders(train_dataset, val_dataset, batch_size=2)
        
        assert train_loader is not None, "train_loader 不应该为 None"
        assert val_loader is not None, "val_loader 不应该为 None"
        
        # 验证 train_loader 可以正常迭代
        batch = next(iter(train_loader))
        assert "input_ids" in batch
    
    def test_create_dataloaders_batch_size_works(self):
        """测试不同批次大小正常工作。"""
        val_dataset = ChineseTextDataset(self.texts, self.labels, self.tokenizer, max_length=32)
        
        _, val_loader = create_dataloaders(None, val_dataset, batch_size=3)
        
        # 验证批次大小
        batch = next(iter(val_loader))
        assert batch["input_ids"].shape[0] == 3, "批次大小应该为 3"
    
    def test_evaluate_script_workflow(self):
        """模拟 evaluate.py 中的工作流。"""
        # 模拟 evaluate.py 中的调用方式
        val_dataset = ChineseTextDataset(self.texts, self.labels, self.tokenizer, max_length=32)
        
        # 这是 evaluate.py 中的调用方式
        _, val_loader = create_dataloaders(None, val_dataset, batch_size=2)
        
        # 验证可以正常迭代
        total_batches = 0
        for batch in val_loader:
            total_batches += 1
            assert "input_ids" in batch
            assert batch["input_ids"].shape[1] == 32  # max_length
        
        assert total_batches > 0, "应该能迭代出数据"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
