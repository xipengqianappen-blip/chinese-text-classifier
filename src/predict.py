"""推理脚本：使用训练好的模型对中文文本进行分类预测。"""

import argparse
import json
import torch
from transformers import BertTokenizer

from model import ChineseTextClassifier
from utils import get_device, ID2LABEL


def load_model(model_path, device):
    """加载训练好的模型。
    
    Args:
        model_path: 模型目录路径
        device: 目标设备
        
    Returns:
        model, tokenizer
    """
    # 加载分词器
    tokenizer = BertTokenizer.from_pretrained(model_path)
    
    # 加载标签映射
    label_map_path = f"{model_path}/label_map.json"
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    num_classes = len(id2label)
    
    # 加载模型
    model = ChineseTextClassifier(num_classes=num_classes)
    checkpoint = torch.load(
        f"{model_path}/checkpoint.pt",
        map_location="cpu",
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, tokenizer, id2label


def predict(text, model, tokenizer, id2label, device, max_length=128):
    """对单条文本进行分类预测。
    
    Args:
        text: 输入文本
        model: 模型
        tokenizer: 分词器
        id2label: ID到标签的映射
        device: 设备
        max_length: 最大序列长度
        
    Returns:
        predicted_label: 预测标签
        confidence: 置信度
        all_probs: 各类别概率字典
    """
    # 输入验证
    if text is None:
        raise ValueError("输入文本不能为 None")
    if not isinstance(text, str):
        raise ValueError(f"输入文本必须是字符串类型，当前类型: {type(text)}")
    if not text.strip():
        raise ValueError("输入文本不能为空或仅包含空白字符")
        
    # 编码文本
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)
    
    # 推理
    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_id = torch.max(probabilities, dim=1)
    
    predicted_label = id2label[predicted_id.item()]
    
    # 构建各类别概率
    all_probs = {}
    for idx, prob in enumerate(probabilities[0]):
        all_probs[id2label[idx]] = round(prob.item(), 4)
    
    return predicted_label, confidence.item(), all_probs


def predict_batch(texts, model, tokenizer, id2label, device, max_length=128):
    """对一批文本进行分类预测。
    
    Args:
        texts: 文本列表
        model: 模型
        tokenizer: 分词器
        id2label: ID到标签的映射
        device: 设备
        max_length: 最大序列长度
        
    Returns:
        results: 预测结果列表
    """
    # 输入验证
    if texts is None:
        raise ValueError("输入文本列表不能为 None")
    if not isinstance(texts, (list, tuple)):
        raise ValueError(f"输入必须是列表或元组类型，当前类型: {type(texts)}")
    if len(texts) == 0:
        raise ValueError("输入文本列表不能为空")
    for i, text in enumerate(texts):
        if text is None:
            raise ValueError(f"第 {i} 个文本不能为 None")
        if not isinstance(text, str):
            raise ValueError(f"第 {i} 个文本必须是字符串类型，当前类型: {type(text)}")
        if not text.strip():
            raise ValueError(f"第 {i} 个文本不能为空或仅包含空白字符")
        
    # 批量编码
    encoding = tokenizer(
        texts,
        add_special_tokens=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)
    
    # 推理
    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids)
        probabilities = torch.softmax(logits, dim=1)
        confidences, predicted_ids = torch.max(probabilities, dim=1)
    
    results = []
    for i in range(len(texts)):
        results.append({
            "text": texts[i],
            "label": id2label[predicted_ids[i].item()],
            "confidence": round(confidences[i].item(), 4),
        })
    
    return results


def interactive_mode(model, tokenizer, id2label, device):
    """交互式预测模式。"""
    print("\n" + "=" * 50)
    print("  中文文本分类器 - 交互模式")
    print("  输入文本进行分类，输入 'quit' 退出")
    print("=" * 50)
    
    while True:
        text = input("\n请输入文本: ").strip()
        if text.lower() == "quit":
            print("再见！")
            break
        
        if not text:
            print("请输入有效文本。")
            continue
        
        label, confidence, all_probs = predict(
            text, model, tokenizer, id2label, device
        )
        
        print(f"  预测类别: {label}")
        print(f"  置信度:   {confidence:.2%}")
        print(f"  各类别概率:")
        for cat, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 30)
            print(f"    {cat}: {prob:.2%} {bar}")


def main():
    parser = argparse.ArgumentParser(description="中文文本分类预测")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model",
                        help="模型路径")
    parser.add_argument("--text", type=str, default=None, help="待分类文本")
    parser.add_argument("--interactive", action="store_true", help="交互模式")
    args = parser.parse_args()
    
    device = get_device()
    print(f"使用设备: {device}")
    
    # 加载模型
    model, tokenizer, id2label = load_model(args.model_path, device)
    print("[✓] 模型加载完成")
    
    if args.text:
        label, confidence, all_probs = predict(
            args.text, model, tokenizer, id2label, device
        )
        print(f"\n输入文本: {args.text}")
        print(f"预测类别: {label}")
        print(f"置信度:   {confidence:.2%}")
    elif args.interactive:
        interactive_mode(model, tokenizer, id2label, device)
    else:
        print("请使用 --text 指定文本或使用 --interactive 进入交互模式。")


if __name__ == "__main__":
    main()
