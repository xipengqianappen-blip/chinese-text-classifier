"""测试 freeze_layers 参数验证功能。

对应 Bug: model.py 中 freeze_layers 参数验证缺失，负值未抛出异常。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from model import ChineseTextClassifier


class TestFreezeLayersValidation:
    """测试 freeze_layers 参数的验证逻辑。"""
    
    def test_freeze_layers_negative_raises_error(self):
        """测试 freeze_layers 为负值时抛出 ValueError。"""
        with pytest.raises(ValueError, match="freeze_layers 必须是非负整数"):
            ChineseTextClassifier(freeze_layers=-1)
        
        with pytest.raises(ValueError, match="freeze_layers 必须是非负整数"):
            ChineseTextClassifier(freeze_layers=-100)
    
    def test_freeze_layers_zero_works(self):
        """测试 freeze_layers=0 正常工作。"""
        model = ChineseTextClassifier(freeze_layers=0)
        # 验证 embedding 层可训练
        for param in model.bert.embeddings.parameters():
            assert param.requires_grad, "freeze_layers=0 时 Embedding 应该可训练"
    
    def test_freeze_layers_positive_works(self):
        """测试 freeze_layers>0 正常工作。"""
        model = ChineseTextClassifier(freeze_layers=6)
        # 验证 embedding 层被冻结
        for param in model.bert.embeddings.parameters():
            assert not param.requires_grad, "freeze_layers>0 时 Embedding 应该被冻结"
    
    def test_freeze_layers_exceeds_max_layers(self):
        """测试 freeze_layers 超过实际层数时正常工作（自动截断）。"""
        # BERT-base 有12层，测试用20层应该正常工作
        model = ChineseTextClassifier(freeze_layers=20)
        # embedding 层应该被冻结
        for param in model.bert.embeddings.parameters():
            assert not param.requires_grad
        
        # 分类头应该可训练
        for param in model.classifier.parameters():
            assert param.requires_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
