# -*- coding: utf-8 -*-
"""验证Bug修复脚本"""

import sys
sys.path.insert(0, 'src')

def test_freeze_layers():
    """测试 freeze_layers 参数验证"""
    from model import ChineseTextClassifier
    
    print("=" * 60)
    print("测试 1: freeze_layers 参数验证 (Bug 1)")
    print("=" * 60)
    
    # 测试负值应该抛出异常
    try:
        model = ChineseTextClassifier(freeze_layers=-1)
        print("❌ 失败: 负值未抛出异常")
        return False
    except ValueError as e:
        print(f"✅ 通过: 负值正确抛出异常")
    
    # 测试零值: embedding 应该可训练
    model = ChineseTextClassifier(freeze_layers=0)
    if next(model.bert.embeddings.parameters()).requires_grad:
        print("✅ 通过: freeze_layers=0 时 embedding 可训练")
    else:
        print("❌ 失败: embedding 应该可训练")
        return False
    
    # 测试正值: embedding 应该被冻结
    model = ChineseTextClassifier(freeze_layers=6)
    if not next(model.bert.embeddings.parameters()).requires_grad:
        print("✅ 通过: freeze_layers=6 时 embedding 被冻结")
    else:
        print("❌ 失败: embedding 应该被冻结")
        return False
    
    return True

def test_predict_input_validation():
    """测试 predict 输入验证"""
    from predict import predict, predict_batch
    import torch
    
    print("\n" + "=" * 60)
    print("测试 2: predict 输入验证 (Bug 2)")
    print("=" * 60)
    
    class MockModel:
        def eval(self): pass
        def to(self, d): return self
        def __call__(self, input_ids, attention_mask, token_type_ids=None):
            return torch.randn(input_ids.shape[0], 5)
    
    class MockTokenizer:
        def __call__(self, text, **kwargs):
            bs = 1 if isinstance(text, str) else len(text)
            ml = kwargs.get('max_length', 128)
            return {
                'input_ids': torch.randint(0, 1000, (bs, ml)),
                'attention_mask': torch.ones(bs, ml),
                'token_type_ids': torch.zeros(bs, ml)
            }
    
    model = MockModel()
    tokenizer = MockTokenizer()
    id2label = {0: '体育', 1: '财经', 2: '科技', 3: '娱乐', 4: '教育'}
    device = torch.device('cpu')
    
    # 测试无效输入
    invalid_inputs = [
        ('', '空字符串'),
        ('   ', '空白字符'),
        (None, 'None'),
        (123, '数字'),
    ]
    
    all_pass = True
    for input_val, desc in invalid_inputs:
        try:
            predict(input_val, model, tokenizer, id2label, device)
            print(f"❌ 失败: {desc} 未抛出异常")
            all_pass = False
        except ValueError:
            print(f"✅ 通过: {desc} 正确抛出异常")
    
    # 测试有效输入
    try:
        label, conf, probs = predict('测试文本', model, tokenizer, id2label, device)
        print(f"✅ 通过: 有效输入正常工作 (预测: {label})")
    except Exception as e:
        print(f"❌ 失败: 有效输入出错: {e}")
        all_pass = False
    
    return all_pass

def test_dataloader_none_safe():
    """测试 DataLoader None 安全"""
    from dataset import create_dataloaders, ChineseTextDataset
    
    print("\n" + "=" * 60)
    print("测试 3: DataLoader None 安全 (Bug 3)")
    print("=" * 60)
    
    class MockTokenizer:
        def __call__(self, text, **kwargs):
            return {
                'input_ids': [1, 2, 3],
                'attention_mask': [1, 1, 1],
                'token_type_ids': [0, 0, 0]
            }
    
    tokenizer = MockTokenizer()
    val_dataset = ChineseTextDataset(['测试1', '测试2', '测试3'], [0, 1, 2], tokenizer, max_length=32)
    
    # 测试 None 训练集
    train_loader, val_loader = create_dataloaders(None, val_dataset, batch_size=2)
    if train_loader is None:
        print("✅ 通过: train_dataset=None 时返回 None")
    else:
        print("❌ 失败: 应该返回 None")
        return False
    
    if val_loader is not None:
        print("✅ 通过: val_loader 正常创建")
    else:
        print("❌ 失败: val_loader 不应为 None")
        return False
    
    return True

def main():
    results = []
    results.append(('freeze_layers', test_freeze_layers()))
    results.append(('predict_input', test_predict_input_validation()))
    results.append(('dataloader_none', test_dataloader_none_safe()))
    
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    all_passed = True
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有 Bug 修复验证通过！")
    else:
        print("⚠️  部分测试未通过！")
    print("=" * 60)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
