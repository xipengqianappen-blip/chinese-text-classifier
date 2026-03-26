"""模型定义模块：基于 BERT-Chinese 的中文文本分类模型。"""

import torch
import torch.nn as nn
from transformers import BertModel


class ChineseTextClassifier(nn.Module):
    """中文文本分类模型。
    
    结构:
        BERT-Chinese -> Dropout -> Linear -> ReLU -> Linear -> Output
    
    Args:
        model_name: 预训练模型名称
        num_classes: 分类类别数
        dropout_rate: Dropout 概率
        freeze_layers: 冻结 BERT 前 N 层 (0 表示不冻结)
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-chinese",
        num_classes: int = 5,
        dropout_rate: float = 0.3,
        freeze_layers: int = 0,
    ):
        super(ChineseTextClassifier, self).__init__()
        
        # 加载预训练 BERT
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768
        
        # 冻结指定层数以节省显存
        if freeze_layers > 0:
            # 冻结 embedding 层
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            # 冻结前 N 层 encoder
            for i in range(min(freeze_layers, len(self.bert.encoder.layer))):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """前向传播。
        
        Args:
            input_ids: 词元ID [batch_size, seq_len]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            token_type_ids: 句子类型ID [batch_size, seq_len]
            
        Returns:
            logits: 分类 logits [batch_size, num_classes]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        # 使用 BERT 预训练的 pooler_output（<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> 标记经过Tanh层的输出）
        # pooler_output 已经包含了 <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> token 的特征并经过非线性变换
        pooled_output = outputs.pooler_output
        
        logits = self.classifier(pooled_output)
        return logits


def build_model(
    model_name: str = "bert-base-chinese",
    num_classes: int = 5,
    dropout_rate: float = 0.3,
    freeze_layers: int = 0,
    device: torch.device = None,
):
    """构建并返回分类模型。
    
    Args:
        model_name: 预训练模型名称
        num_classes: 分类类别数
        dropout_rate: Dropout 概率
        freeze_layers: 冻结 BERT 前 N 层
        device: 目标设备
    
    Returns:
        模型实例（已移至指定设备）
    """
    model = ChineseTextClassifier(
        model_name=model_name,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        freeze_layers=freeze_layers,
    )
    
    if device is not None:
        model = model.to(device)
    
    return model
