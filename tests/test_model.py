"""单元测试：测试模型和数据集的基本功能。"""

import sys
import os
import torch
import pytest

# 将 src 加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from model import ChineseTextClassifier, build_model
from dataset import ChineseTextDataset, get_tokenizer
from utils import LABEL_LIST, LABEL2ID, ID2LABEL


class TestChineseTextClassifier:
    """模型相关测试。"""
    
    def test_output_shape(self):
        """测试模型输出维度是否正确。"""
        model = ChineseTextClassifier(num_classes=5)
        model.eval()
        
        tokenizer = get_tokenizer()
        encoding = tokenizer(
            "这是一条测试文本",
            return_tensors="pt",
            padding="max_length",
            max_length=32,
            truncation=True,
        )
        
        with torch.no_grad():
            output = model(
                encoding["input_ids"],
                encoding["attention_mask"],
                encoding["token_type_ids"],
            )
        
        assert output.shape == (1, 5), f"期望 (1, 5), 实际 {output.shape}"
    
    def test_different_num_classes(self):
        """测试不同类别数。"""
        for n in [2, 5, 10]:
            model = ChineseTextClassifier(num_classes=n)
            model.eval()
            
            dummy_ids = torch.randint(0, 1000, (4, 16))
            dummy_mask = torch.ones(4, 16, dtype=torch.long)
            dummy_type = torch.zeros(4, 16, dtype=torch.long)
            
            with torch.no_grad():
                output = model(dummy_ids, dummy_mask, dummy_type)
            
            assert output.shape == (4, n)
    
    def test_freeze_layers_positive(self):
        """测试 freeze_layers > 0 时层冻结功能。"""
        model = ChineseTextClassifier(freeze_layers=6)
        
        # 检查 embedding 被冻结
        for param in model.bert.embeddings.parameters():
            assert not param.requires_grad, "Embedding 层应该被冻结"
        
        # 检查前 6 层被冻结
        for i in range(6):
            for param in model.bert.encoder.layer[i].parameters():
                assert not param.requires_grad, f"第 {i} 层应该被冻结"
        
        # 检查分类头可训练
        for param in model.classifier.parameters():
            assert param.requires_grad, "分类头应该可训练"
    
    def test_freeze_layers_zero(self):
        """测试 freeze_layers=0 时所有层都可训练。"""
        model = ChineseTextClassifier(freeze_layers=0)
        
        # 检查 embedding 层应该可训练
        for param in model.bert.embeddings.parameters():
            assert param.requires_grad, "freeze_layers=0 时 Embedding 层应该可训练"
        
        # 检查 encoder 层应该可训练（随机抽查几层）
        for i in [0, 5, 11]:  # 检查第0、5、11层
            if i < len(model.bert.encoder.layer):
                for param in model.bert.encoder.layer[i].parameters():
                    assert param.requires_grad, f"freeze_layers=0 时第 {i} 层应该可训练"
        
        # 检查分类头可训练
        for param in model.classifier.parameters():
            assert param.requires_grad, "分类头应该可训练"
    
    def test_freeze_layers_negative_raises_error(self):
        """测试 freeze_layers 为负值时抛出 ValueError。"""
        with pytest.raises(ValueError, match="freeze_layers 必须是非负整数"):
            ChineseTextClassifier(freeze_layers=-1)
    
    def test_dataset_length(self):
        """测试数据集长度。"""
        tokenizer = get_tokenizer()
        texts = ["你好", "世界", "测试"]
        labels = [0, 1, 2]
        
        dataset = ChineseTextDataset(texts, labels, tokenizer)
        assert len(dataset) == 3
    
    def test_dataset_item(self):
        """测试数据集单条数据。"""
        tokenizer = get_tokenizer()
        texts = ["你好世界"]
        labels = [0]
        
        dataset = ChineseTextDataset(texts, labels, tokenizer, max_length=32)
        item = dataset[0]
        
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "token_type_ids" in item
        assert "label" in item
        assert item["input_ids"].shape == (32,)
        assert item["label"].dtype == torch.long
    
    def test_label_mapping(self):
        """测试标签映射一致性。"""
        assert len(LABEL_LIST) == 5
        
        for label in LABEL_LIST:
            idx = LABEL2ID[label]
            assert ID2LABEL[idx] == label


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
