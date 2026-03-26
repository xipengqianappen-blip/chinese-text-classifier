"""训练脚本：中文文本分类模型的训练流程。"""

import argparse
import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from model import build_model
from dataset import load_data, create_dataloaders, get_tokenizer
from utils import get_device, set_seed, save_checkpoint, count_parameters


def train_one_epoch(model, dataloader, optimizer, scheduler, criterion, device, grad_accum_steps=1):
    """训练一个轮次。
    
    Args:
        model: 模型
        dataloader: 训练数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        criterion: 损失函数
        device: 设备
        grad_accum_steps: 梯度累积步数
        
    Returns:
        平均训练损失, 训练准确率
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    optimizer.zero_grad()
    
    progress = tqdm(dataloader, desc="  训练中", leave=False)
    for step, batch in enumerate(progress):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["label"].to(device)
        
        # 前向传播
        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)
        loss = loss / grad_accum_steps
        
        # 反向传播
        loss.backward()
        
        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
        
        # 统计指标
        total_loss += loss.item() * grad_accum_steps
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        progress.set_postfix({
            "损失": f"{total_loss / (step + 1):.4f}",
            "准确率": f"{correct / total:.4f}",
        })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """验证模型。
    
    Args:
        model: 模型
        dataloader: 验证数据加载器
        criterion: 损失函数
        device: 设备
        
    Returns:
        平均验证损失, 验证准确率
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="  验证中", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["label"].to(device)
            
            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="训练中文文本分类器")
    parser.add_argument("--data_path", type=str, default="data/sample_data.csv",
                        help="训练数据路径")
    parser.add_argument("--model_name", type=str, default="bert-base-chinese",
                        help="预训练模型名称")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮次")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率")
    parser.add_argument("--max_length", type=int, default=128, help="最大序列长度")
    parser.add_argument("--grad_accum_steps", type=int, default=2,
                        help="梯度累积步数（降低显存占用）")
    parser.add_argument("--freeze_layers", type=int, default=6,
                        help="冻结 BERT 前 N 层 (推荐 6 层以节省内存)")
    parser.add_argument("--output_dir", type=str, default="checkpoints/best_model",
                        help="模型保存路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()
    
    # 初始化
    set_seed(args.seed)
    device = get_device()
    print(f"使用设备: {device}")
    
    # 加载分词器和数据
    tokenizer = get_tokenizer(args.model_name)
    train_dataset, val_dataset = load_data(
        args.data_path, tokenizer, args.max_length
    )
    train_loader, val_loader = create_dataloaders(
        train_dataset, val_dataset, args.batch_size
    )
    
    # 构建模型
    model = build_model(
        model_name=args.model_name,
        num_classes=5,
        freeze_layers=args.freeze_layers,
        device=device,
    )
    count_parameters(model)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01,
    )
    
    # 学习率调度器：考虑梯度累积步数，实际优化步数为 (len(train_loader) // grad_accum_steps) * epochs
    steps_per_epoch = len(train_loader) // args.grad_accum_steps
    total_steps = steps_per_epoch * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    
    # 训练循环
    best_val_acc = 0.0
    
    print(f"\n{'='*50}")
    print(f"开始训练 | 共 {args.epochs} 轮 | 批次大小 {args.batch_size}")
    print(f"{'='*50}")
    
    for epoch in range(args.epochs):
        print(f"\n轮次 {epoch + 1}/{args.epochs}")
        print("-" * 40)
        
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            criterion, device, args.grad_accum_steps,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"  训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
        print(f"  验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.4f}")
        print(f"  当前学习率: {scheduler.get_last_lr()[0]:.2e}")
        
        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, tokenizer, optimizer, epoch,
                val_loss, val_acc, args.output_dir,
            )
            print("  ✓ 最优模型已更新！")
    
    print(f"\n训练完成！最优验证准确率: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
