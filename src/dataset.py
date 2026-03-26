"""数据集模块：中文文本数据的加载、处理与 DataLoader 构建。"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split

from utils import LABEL2ID


class ChineseTextDataset(Dataset):
    """中文文本分类数据集。
    
    Args:
        texts: 文本列表
        labels: 标签ID列表（整数）
        tokenizer: HuggingFace 分词器
        max_length: 最大序列长度
    """
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # 使用 BERT 分词器编码文本
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def load_data(data_path, tokenizer, max_length=128, test_size=0.2, seed=42):
    """从 CSV 文件加载数据并创建训练/验证数据集。
    
    CSV 文件需要包含 'text' 和 'label' 两列，label 为中文类别名。
    
    Args:
        data_path: CSV 文件路径
        tokenizer: HuggingFace 分词器
        max_length: 最大序列长度
        test_size: 验证集比例
        seed: 随机种子
        
    Returns:
        train_dataset, val_dataset
    """
    df = pd.read_csv(data_path)
    
    # 验证列名
    assert "text" in df.columns, "CSV 文件必须包含 'text' 列"
    assert "label" in df.columns, "CSV 文件必须包含 'label' 列"
    
    # 将文本标签转换为数字ID
    texts = df["text"].tolist()
    labels = [LABEL2ID[label] for label in df["label"]]
    
    # 划分训练集和验证集
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    
    train_dataset = ChineseTextDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = ChineseTextDataset(val_texts, val_labels, tokenizer, max_length)
    
    print(f"训练样本数: {len(train_dataset)}")
    print(f"验证样本数: {len(val_dataset)}")
    
    return train_dataset, val_dataset


def create_dataloaders(train_dataset, val_dataset, batch_size=16, num_workers=0):
    """创建 DataLoader。
    
    Args:
        train_dataset: 训练数据集（可为 None）
        val_dataset: 验证数据集
        batch_size: 批次大小
        num_workers: 数据加载线程数
        
    Returns:
        train_loader, val_loader（如果 train_dataset 为 None，train_loader 也为 None）
    """
    train_loader = None
    if train_dataset is not None:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def get_tokenizer(model_name="bert-base-chinese"):
    """加载并返回 BERT 中文分词器。"""
    return BertTokenizer.from_pretrained(model_name)
