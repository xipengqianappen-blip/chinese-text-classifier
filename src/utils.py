"""工具函数模块：设备选择、随机种子、模型保存/加载等。"""

import torch
import random
import numpy as np
import os
import json


# 类别标签映射
LABEL_LIST = ["体育", "财经", "科技", "娱乐", "教育"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}


def get_device():
    """获取最佳可用设备。
    
    优先级: CUDA > MPS (Apple Silicon) > CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def set_seed(seed: int = 42):
    """设置随机种子以确保可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, tokenizer, optimizer, epoch, loss, accuracy, path):
    """保存模型检查点。
    
    Args:
        model: 模型实例
        tokenizer: 分词器
        optimizer: 优化器
        epoch: 当前训练轮次
        loss: 当前损失值
        accuracy: 当前准确率
        path: 保存路径
    """
    os.makedirs(path, exist_ok=True)
    
    # 保存模型权重和训练状态
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "accuracy": accuracy,
    }, os.path.join(path, "checkpoint.pt"))
    
    # 保存分词器
    tokenizer.save_pretrained(path)
    
    # 保存标签映射
    with open(os.path.join(path, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, ensure_ascii=False, indent=2)
    
    print(f"[✓] 检查点已保存至 {path}")


def load_checkpoint(model, optimizer, path, device):
    """加载模型检查点。
    
    Args:
        model: 模型实例
        optimizer: 优化器
        path: 检查点路径
        device: 目标设备
        
    Returns:
        epoch, loss
    """
    checkpoint_file = os.path.join(path, "checkpoint.pt")
    
    if not os.path.exists(checkpoint_file):
        print(f"[✗] 未找到检查点: {checkpoint_file}")
        return 0, float("inf")
    
    checkpoint = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    
    print(f"[✓] 已加载检查点 (轮次 {epoch}, 损失 {loss:.4f})")
    return epoch, loss


def count_parameters(model):
    """统计模型参数数量。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量:     {total:,}")
    print(f"可训练参数量: {trainable:,}")
    
    return trainable
