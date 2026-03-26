"""测试 predict 函数输入验证功能。

对应 Bug: predict.py 中缺少输入验证，空字符串或 None 输入未抛出异常。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch
from predict import predict, predict_batch


class MockModel:
    """Mock 模型用于测试输入验证。"""
    def eval(self):
        pass
    
    def to(self, device):
        return self
    
    def __call__(self, input_ids, attention_mask, token_type_ids=None):
        batch_size = input_ids.shape[0]
        # 返回模拟的 logits (5个类别)
        return torch.randn(batch_size, 5)


class MockTokenizer:
    """Mock 分词器用于测试输入验证。"""
    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            batch_size = 1
        else:
            batch_size = len(text)
        
        max_len = kwargs.get('max_length', 128)
        return {
            'input_ids': torch.randint(0, 1000, (batch_size, max_len)),
            'attention_mask': torch.ones(batch_size, max_len),
            'token_type_ids': torch.zeros(batch_size, max_len),
        }


class TestPredictInputValidation:
    """测试 predict 和 predict_batch 函数的输入验证。"""
    
    def setup_method(self):
        """初始化测试用的 mock 对象。"""
        self.model = MockModel()
        self.tokenizer = MockTokenizer()
        self.id2label = {0: "体育", 1: "财经", 2: "科技", 3: "娱乐", 4: "教育"}
        self.device = torch.device("cpu")
    
    def test_predict_none_input_raises_error(self):
        """测试 None 输入抛出 ValueError。"""
        with pytest.raises(ValueError, match="输入文本不能为 None"):
            predict(None, self.model, self.tokenizer, self.id2label, self.device)
    
    def test_predict_empty_string_raises_error(self):
        """测试空字符串输入抛出 ValueError。"""
        with pytest.raises(ValueError, match="输入文本不能为空或仅包含空白字符"):
            predict("", self.model, self.tokenizer, self.id2label, self.device)
    
    def test_predict_whitespace_only_raises_error(self):
        """测试仅包含空白字符的输入抛出 ValueError。"""
        with pytest.raises(ValueError, match="输入文本不能为空或仅包含空白字符"):
            predict("   ", self.model, self.tokenizer, self.id2label, self.device)
        
        with pytest.raises(ValueError, match="输入文本不能为空或仅包含空白字符"):
            predict("\n\t", self.model, self.tokenizer, self.id2label, self.device)
    
    def test_predict_non_string_input_raises_error(self):
        """测试非字符串输入抛出 ValueError。"""
        with pytest.raises(ValueError, match="输入文本必须是字符串类型"):
            predict(123, self.model, self.tokenizer, self.id2label, self.device)
        
        with pytest.raises(ValueError, match="输入文本必须是字符串类型"):
            predict(["列表"], self.model, self.tokenizer, self.id2label, self.device)
    
    def test_predict_valid_input_works(self):
        """测试有效输入正常工作。"""
        # 这应该不会抛出异常
        label, confidence, probs = predict(
            "这是一条测试文本", 
            self.model, self.tokenizer, self.id2label, self.device,
            max_length=32
        )
        assert label in self.id2label.values()
        assert isinstance(confidence, float)
        assert isinstance(probs, dict)
    
    def test_predict_batch_none_input_raises_error(self):
        """测试 predict_batch None 输入抛出 ValueError。"""
        with pytest.raises(ValueError, match="输入文本列表不能为 None"):
            predict_batch(None, self.model, self.tokenizer, self.id2label, self.device)
    
    def test_predict_batch_empty_list_raises_error(self):
        """测试 predict_batch 空列表输入抛出 ValueError。"""
        with pytest.raises(ValueError, match="输入文本列表不能为空"):
            predict_batch([], self.model, self.tokenizer, self.id2label, self.device)
    
    def test_predict_batch_contains_none_raises_error(self):
        """测试 predict_batch 输入包含 None 抛出 ValueError。"""
        with pytest.raises(ValueError, match="第 1 个文本不能为 None"):
            predict_batch(
                ["正常文本", None, "另一条"], 
                self.model, self.tokenizer, self.id2label, self.device
            )
    
    def test_predict_batch_contains_empty_string_raises_error(self):
        """测试 predict_batch 输入包含空字符串抛出 ValueError。"""
        with pytest.raises(ValueError, match="第 1 个文本不能为空或仅包含空白字符"):
            predict_batch(
                ["正常文本", "", "另一条"], 
                self.model, self.tokenizer, self.id2label, self.device
            )
    
    def test_predict_batch_valid_input_works(self):
        """测试 predict_batch 有效输入正常工作。"""
        results = predict_batch(
            ["文本一", "文本二", "文本三"], 
            self.model, self.tokenizer, self.id2label, self.device,
            max_length=32
        )
        assert len(results) == 3
        for result in results:
            assert "text" in result
            assert "label" in result
            assert "confidence" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
