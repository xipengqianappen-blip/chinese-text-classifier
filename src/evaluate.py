"""评估脚本：对训练好的模型进行全面评估。"""

import argparse
import json
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from model import ChineseTextClassifier
from dataset import load_data, create_dataloaders, get_tokenizer
from utils import get_device, LABEL_LIST


def evaluate(model, dataloader, device):
    """评估模型，返回预测结果和真实标签。
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
        
    Returns:
        all_preds, all_labels
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="评估中"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["label"].to(device)
            
            logits = model(input_ids, attention_mask, token_type_ids)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return all_preds, all_labels


def print_confusion_matrix(cm, labels):
    """格式化打印混淆矩阵。"""
    # 表头
    header = "真实\\预测"
    print(f"\n{'':>8}", end="")
    for label in labels:
        print(f"{label:>6}", end="")
    print()
    print("-" * (8 + 6 * len(labels)))
    
    # 矩阵内容
    for i, label in enumerate(labels):
        print(f"{label:>6} |", end="")
        for j in range(len(labels)):
            print(f"{cm[i][j]:>6}", end="")
        print()


def main():
    parser = argparse.ArgumentParser(description="评估中文文本分类器")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model",
                        help="模型路径")
    parser.add_argument("--data_path", type=str, default="data/sample_data.csv",
                        help="评估数据路径")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小")
    args = parser.parse_args()
    
    device = get_device()
    print(f"使用设备: {device}")
    
    # 加载标签映射
    with open(f"{args.model_path}/label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    num_classes = len(id2label)
    
    # 加载模型
    model = ChineseTextClassifier(num_classes=num_classes)
    checkpoint = torch.load(
        f"{args.model_path}/checkpoint.pt",
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print("[✓] 模型加载完成")
    
    # 加载数据
    tokenizer = get_tokenizer()
    _, val_dataset = load_data(args.data_path, tokenizer)
    _, val_loader = create_dataloaders(None, val_dataset, args.batch_size)
    
    # 评估
    preds, labels = evaluate(model, val_loader, device)
    
    # 输出报告
    target_names = [id2label[i] for i in range(num_classes)]
    
    print("\n" + "=" * 50)
    print("分类报告")
    print("=" * 50)
    print(classification_report(labels, preds, target_names=target_names))
    
    print("混淆矩阵")
    print("-" * 50)
    cm = confusion_matrix(labels, preds)
    print_confusion_matrix(cm, target_names)


if __name__ == "__main__":
    main()
