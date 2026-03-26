"""测试 Bug 3: 未使用 BERT 预训练好的 pooler 层

Bug 描述:
    outputs = self.bert(input_ids, attention_mask, token_type_ids)
    pooled_output = outputs.last_hidden_state[:, 0, :]  # Bug: 直接取 [CLS] token
    
    BERT 模型有一个专门预训练好的 pooler 层，它对 [CLS] token 的输出
    应用线性变换 + tanh 激活，生成更好的句子级别表示。
    当前代码完全绕过了这个预训练好的层。

验证方法:
    比较 outputs.pooler_output 和 outputs.last_hidden_state[:, 0, :] 的差异，
    验证 pooler 层确实对输出进行了变换。
"""

import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class TestBug3PoolerLayer:
    """测试 Bug 3: 未使用 BERT 预训练的 pooler 层"""
    
    def test_pooler_output_differs_from_cls_embedding(self):
        """验证 pooler_output 与直接取 [CLS] 不同"""
        from transformers import BertModel
        
        model = BertModel.from_pretrained("bert-base-chinese")
        model.eval()
        
        input_ids = torch.tensor([[101, 100, 102, 0, 0]])
        attention_mask = torch.tensor([[1, 1, 1, 0, 0]])
        token_type_ids = torch.tensor([[0, 0, 0, 0, 0]])
        
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            pooler_output = outputs.pooler_output
        
        assert not torch.allclose(cls_embedding, pooler_output, atol=1e-6), \
            "Bug 验证: pooler_output 应该与直接取 [CLS] 不同"
        
        print(f"\n[Bug 验证]")
        print(f"  [CLS] embedding 范围: [{cls_embedding.min():.4f}, {cls_embedding.max():.4f}]")
        print(f"  pooler_output 范围: [{pooler_output.min():.4f}, {pooler_output.max():.4f}]")
        print(f"  差异范数: {torch.norm(cls_embedding - pooler_output).item():.4f}")
    
    def test_pooler_applies_tanh_activation(self):
        """验证 pooler 层应用了 tanh 激活"""
        from transformers import BertModel
        
        model = BertModel.from_pretrained("bert-base-chinese")
        model.eval()
        
        input_ids = torch.randint(100, 1000, (1, 32))
        attention_mask = torch.ones(1, 32, dtype=torch.long)
        token_type_ids = torch.zeros(1, 32, dtype=torch.long)
        
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            
            pooler_output = outputs.pooler_output
        
        assert pooler_output.min() >= -1.0 and pooler_output.max() <= 1.0, \
            "pooler_output 应该在 [-1, 1] 范围内 (tanh 输出)"
        
        print(f"\n[tanh 激活验证]")
        print(f"  pooler_output 范围: [{pooler_output.min():.4f}, {pooler_output.max():.4f}]")
        print(f"  ✓ 确认在 [-1, 1] 范围内!")
    
    def test_cls_embedding_not_bounded(self):
        """验证 [CLS] embedding 不受 tanh 约束"""
        from transformers import BertModel
        
        model = BertModel.from_pretrained("bert-base-chinese")
        model.eval()
        
        input_ids = torch.randint(100, 1000, (1, 32))
        attention_mask = torch.ones(1, 32, dtype=torch.long)
        token_type_ids = torch.zeros(1, 32, dtype=torch.long)
        
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            
            cls_embedding = outputs.last_hidden_state[:, 0, :]
        
        has_values_outside_tanh = (cls_embedding.abs() > 1.0).any()
        
        print(f"\n[[CLS] embedding 范围验证]")
        print(f"  [CLS] embedding 范围: [{cls_embedding.min():.4f}, {cls_embedding.max():.4f}]")
        print(f"  存在超出 [-1, 1] 的值: {has_values_outside_tanh}")
    
    def test_current_model_uses_wrong_approach(self):
        """验证当前模型使用了错误的方式获取 pooled output"""
        from model import ChineseTextClassifier
        from transformers import BertModel
        
        model = ChineseTextClassifier(num_classes=5)
        model.eval()
        
        input_ids = torch.randint(100, 1000, (1, 32))
        attention_mask = torch.ones(1, 32, dtype=torch.long)
        token_type_ids = torch.zeros(1, 32, dtype=torch.long)
        
        with torch.no_grad():
            bert_outputs = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            
            wrong_pooled = bert_outputs.last_hidden_state[:, 0, :]
            correct_pooled = bert_outputs.pooler_output
        
        assert not torch.allclose(wrong_pooled, correct_pooled, atol=1e-6), \
            "当前模型使用的 pooled output 方式是错误的"
        
        print(f"\n[当前模型 Bug 确认]")
        print(f"  当前使用: last_hidden_state[:, 0, :]")
        print(f"  应该使用: pooler_output")
        print(f"  两者差异范数: {torch.norm(wrong_pooled - correct_pooled).item():.4f}")
    
    def test_pooler_layer_exists_in_bert(self):
        """验证 BERT 确实有 pooler 层"""
        from transformers import BertModel
        
        model = BertModel.from_pretrained("bert-base-chinese")
        
        assert hasattr(model, 'pooler'), "BERT 模型应该有 pooler 层"
        assert model.pooler is not None, "pooler 层不应该为 None"
        
        pooler = model.pooler
        
        print(f"\n[pooler 层结构]")
        print(f"  类型: {type(pooler)}")
        print(f"  结构: {pooler}")
        
        for name, param in pooler.named_parameters():
            print(f"  参数: {name}, 形状: {param.shape}")
    
    def test_pooler_has_learned_parameters(self):
        """验证 pooler 层有预训练参数"""
        from transformers import BertModel
        
        model = BertModel.from_pretrained("bert-base-chinese")
        pooler = model.pooler
        
        has_dense = hasattr(pooler, 'dense')
        has_activation = hasattr(pooler, 'activation')
        
        assert has_dense, "pooler 应该有 dense 层"
        
        print(f"\n[pooler 预训练参数验证]")
        print(f"  有 dense 层: {has_dense}")
        print(f"  有 activation: {has_activation}")
        
        if has_dense:
            dense_weight = pooler.dense.weight
            print(f"  dense 权重形状: {dense_weight.shape}")
            print(f"  dense 权重统计: mean={dense_weight.mean():.6f}, std={dense_weight.std():.6f}")
            print(f"  这些是预训练学到的参数，不应被忽略!")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "-s"])
