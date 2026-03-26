# 📰 中文文本分类器

基于 PyTorch 和 Hugging Face Transformers 的中文新闻/评论文本分类工具，使用轻量级 BERT-Chinese 模型，专为 Apple Silicon (M1/M2) 低内存环境优化。

## 功能特点

- 使用 `bert-base-chinese` 进行中文文本分类
- 支持多分类任务（新闻分类、评论情感分析等）
- 支持 MPS (Metal Performance Shaders) Apple Silicon 加速
- 梯度累积 + 混合精度训练，适合 8GB 内存设备
- 交互式预测模式
- 完整的训练、评估、推理流程

## 环境要求

- Python 3.9+
- macOS Apple Silicon (M1/M2) 或 CUDA GPU（可选）
- 最低 8GB 运行内存

## 安装

```bash
git clone https://github.com/your-username/chinese-text-classifier.git
cd chinese-text-classifier
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
python src/train.py --epochs 5 --batch_size 16 --lr 2e-5
```

### 单条预测

```bash
python src/predict.py --text "国足在世界杯预选赛中战胜对手，球迷欢呼雀跃"
```

### 交互式预测

```bash
python src/predict.py --interactive
```

### 模型评估

```bash
python src/evaluate.py --model_path checkpoints/best_model
```

## 项目结构

```
chinese-text-classifier/
├── src/
│   ├── model.py          # 模型定义
│   ├── dataset.py        # 数据集与数据加载
│   ├── train.py          # 训练脚本
│   ├── predict.py        # 推理脚本
│   ├── evaluate.py       # 评估脚本
│   └── utils.py          # 工具函数
├── tests/
│   └── test_model.py     # 单元测试
├── data/
│   └── sample_data.csv   # 示例训练数据
├── requirements.txt
├── .gitignore
└── README.md
```

## 数据格式

训练数据为 CSV 格式，包含 `text` 和 `label` 两列：

```csv
text,label
"国足在世界杯预选赛中取得胜利",体育
"央行宣布下调存款准备金率",财经
```

## 模型说明

使用 `bert-base-chinese`（约 1.1 亿参数），是 Google 发布的中文 BERT 预训练模型，支持中文字粒度的 tokenization。通过冻结底层参数 + 梯度累积，可以在 8GB 内存的 M1 上顺利训练。

## 许可证

MITpython src/predict.py --text "国足在世界杯预选赛中战胜对手，球迷欢呼雀跃"python src/predict.py --text "国足在世界杯预选赛中战胜对手，球迷欢呼雀跃"python src/predict.py --interactivepython src/predict.py --interactive
