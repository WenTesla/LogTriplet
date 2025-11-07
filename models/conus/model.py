import torch
import torch.nn as nn
from torch.nn import functional as F
import math
from typing import Optional
from torch import Tensor
from torch.nn import TransformerEncoderLayer
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config import bertModel,bge_small_en_model  # 或 from config import *
from parameter import Parameters

# From https://github.com/pytorch/examples/blob/master/word_language_model/model.py
class FixedPositionalEncoding(nn.Module):
    r"""Inject some information about the relative or absolute position of the tokens
        in the sequence. The positional encodings have the same dimension as
        the embeddings, so that the two can be summed. Here, we use sine and cosine
        functions of different frequencies.
    .. math::
        \text{PosEncoder}(pos, 2i) = sin(pos/10000^(2i/d_model))
        \text{PosEncoder}(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        \text{where pos is the word position and i is the embed idx)
    Args:
        d_model: the embed dim (required).
        dropout: the dropout value (default=0.1).
        max_len: the max. length of the incoming sequence (default=1024).
    """
    def __init__(self, d_model, dropout=0.1, max_len=1024, scale_factor=1.0):
        super(FixedPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # positional encoding
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = scale_factor * pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)  # this stores the variable in the state_dict (used for non-trainable variables)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class LearnablePositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # Each position gets its own embedding
        # Since indices are always 0 ... max_len, we don't have to do a look-up
        self.pe = nn.Parameter(torch.empty(max_len, 1, d_model))  # requires_grad automatically set to True
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerBatchNormEncoderLayer(nn.modules.Module):
    r"""This transformer encoder layer block is made up of self-attn and feedforward network.
    It differs from TransformerEncoderLayer in torch/nn/modules/transformer.py in that it replaces LayerNorm
    with BatchNorm.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
    """

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerBatchNormEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.BatchNorm1d(d_model, eps=1e-5)  # normalizes each feature across batch samples and time steps
        self.norm2 = nn.BatchNorm1d(d_model, eps=1e-5)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = {'relu': F.relu, 'gelu': F.gelu}[activation]

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerBatchNormEncoderLayer, self).__setstate__(state)

    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: Optional[bool] = None) -> Tensor:  # 新增is_causal参数
        r"""Pass the input through the encoder layer.
        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        src2 = self.self_attn(src, src, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)  # [seq_len, batch_size, d_model]
        src = src.permute(1, 2, 0)  # [batch_size, d_model, seq_len]
        # src = src.reshape([src.shape[0], -1])  # [batch_size, seq_length * d_model]
        src = self.norm1(src)
        src = src.permute(2, 0, 1)  # restore [seq_len, batch_size, d_model]
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)  # [seq_len, batch_size, d_model]
        src = src.permute(1, 2, 0)  # [batch_size, d_model, seq_len]
        src = self.norm2(src)
        src = src.permute(2, 0, 1)  # restore [seq_len, batch_size, d_model]
        return src

class TSTransformerEncoder(nn.Module):

    def __init__(self, feat_dim=512, max_len=128, d_model=64, n_heads=8, num_layers=3, dim_feedforward=256, dropout=0.1,
                 pos_encoding='learnable', activation='gelu', norm='BatchNorm', freeze=False):
        super(TSTransformerEncoder, self).__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.project_inp = nn.Linear(feat_dim, d_model)
        self.pos_enc = {'fixed': FixedPositionalEncoding, 'learnable': LearnablePositionalEncoding}[pos_encoding] \
            (d_model, dropout=dropout * (1.0 - freeze), max_len=max_len)
        # 先定义是否启用优化的标志
        enable_optim = True if norm == 'LayerNorm' else False
        if norm == 'LayerNorm':
            encoder_layer = TransformerEncoderLayer(d_model, self.n_heads, dim_feedforward, dropout * (1.0 - freeze),
                                                    activation=activation)
        elif norm == 'BatchNorm':
            encoder_layer = TransformerBatchNormEncoderLayer(d_model, self.n_heads, dim_feedforward,
                                                             dropout * (1.0 - freeze), activation=activation)
        else:
            raise ValueError('norm must be "LayerNorm" or "BatchNorm"')
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=enable_optim)
        self.output_layer = nn.Linear(d_model, feat_dim)
        self.act = {'relu': F.relu, 'gelu': F.gelu}[activation]
        self.dropout1 = nn.Dropout(dropout)
        self.feat_dim = feat_dim

    def forward(self, x, padding_masks):
        """
        Args:
            x: [batch_size, seq_length, feat_dim] torch tensor of masked features (input)
            padding_masks: [batch_size, seq_length] boolean tensor, 1 means keep vector at this position, 0 means padding
        Returns:
            output: [batch_size, seq_length, feat_dim]
        """
        # permute because pytorch convention for transformers is [seq_length, batch_size, feat_dim]. padding_masks [batch_size, feat_dim]
        inp = x.permute(1, 0, 2)
        # [seq_length, batch_size, d_model] project input vectors to d_model dimensional space
        inp = self.project_inp(inp) * math.sqrt(self.d_model)
        # add positional encoding
        inp = self.pos_enc(inp)
        # NOTE: logic for padding masks is reversed to comply with definition in MultiHeadAttention, TransformerEncoderLayer
        output = self.transformer_encoder(inp, src_key_padding_mask=~padding_masks)  # [seq_length, batch_size, d_model]
        # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.act(output)
        output = output.permute(1, 0, 2)  # [batch_size, seq_length, d_model]
        output = self.dropout1(output)
        # Most probably defining a Linear(d_model, feat_dim) vectorizes the operation over [seq_length, batch_size].
        output = self.output_layer(output)  # [batch_size, seq_length, feat_dim]
        return output
    
# 序列结构特征提取器，输入是logkey序列，输出是feat_dim维特征
class LogKeyFeatureExtractor(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 feat_dim: int,
                 max_len: int):
        super(LogKeyFeatureExtractor, self).__init__()
        self.embedings = nn.Embedding(vocab_size, feat_dim)
        self.model = TSTransformerEncoder(feat_dim=feat_dim, max_len=max_len)
        self.linear = nn.Linear(feat_dim, feat_dim)

    def forward(self, inputs, padding_masks):
        # 检查索引范围
        assert torch.all((inputs >= 0) & (inputs < self.embedings.num_embeddings)), \
        f"Embedding 索引越界，最大值: {inputs.max().item()}, vocab_size: {self.embedings.num_embeddings}"
        embeddings = self.embedings(inputs)
        outputs = self.model(embeddings, padding_masks)
        outputs = torch.einsum('bsf->bf', [outputs])
        feature = self.linear(outputs)
        return feature


# 语义特征提取器,输入的是预训练语言模型，输出是feat_dim维特征，维度转换通过线性层实现,其中微调预训练模型
class LogSemanticsFeatureExtractor(nn.Module):
    def __init__(self, semantic_model, feat_dim: int): # 输入直接是预训练模型实例
        super(LogSemanticsFeatureExtractor, self).__init__()
        self.semantic_model = semantic_model
        # 定义线性层将隐藏层维度转换为feat_dim
        hidden_size = self.semantic_model.config.hidden_size
        self.linear = nn.Linear(hidden_size, feat_dim)
        # # 冻结部分层参数，只微调最后几层
        # for name, param in self.semantic_model.named_parameters():
        #     param.requires_grad_(False)
        #     if name.startswith('encoder.layer.'):
        #         layer_num = int(name.split('.')[2])
        #         if layer_num >= self.semantic_model.config.num_hidden_layers - 2:  # 微调最后两层
        #             param.requires_grad_(True)
        self._freeze_all_except_last_transformer_layer()
    def _freeze_all_except_last_transformer_layer(self):
        # 1. 冻结所有参数（先全局冻结）
        for param in self.semantic_model.parameters():
            param.requires_grad = False
        
        # 2. 解冻最后一层Transformer（仅训练最后一层）
        # 在`encoder.layer`列表中，最后一层索引为-1
        last_transformer_layer = self.semantic_model.encoder.layer[-1]
        for param in last_transformer_layer.parameters():
            param.requires_grad = True
        
        # 3. 解冻输出层（必须训练，否则无法适配任务）
        for param in self.linear.parameters():
            param.requires_grad = True
    def _freeze_all_layers(self):
        for param in self.semantic_model.parameters():
            param.requires_grad = False
    # def forward(self, semantics): # 输入
    #     # semantics: (B, T_semantics)
    #     outputs = self.semantic_model(input_ids=semantics, attention_mask=(semantics != 0))
    #     cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (B, hidden_size)
    #     feat = self.linear(cls_embeddings)  # (B, feat_dim)
    #     return feat
    def forward(self, inputs):
        outputs = self.semantic_model(**inputs)
        cls_feature = outputs.last_hidden_state[:, 0, :]
        feature = self.linear(cls_feature)
        return feature

# 拼接特征 输入的是logkey特征提取器和语义特征提取器，输出的是融合后的特征(feat)
class MultiModalLogEncoder(nn.Module):
    def __init__(self, logkey_extractor, semantics_extractor, feat_dim: int, fusion_method: str = "concat"):
        super(MultiModalLogEncoder, self).__init__()
        self.logkey_extractor = logkey_extractor
        self.semantics_extractor = semantics_extractor
        self.fusion_method = fusion_method
        self.feat_dim = feat_dim
        
        # 根据融合方式设置最终的投影层
        if fusion_method == "concat":
            # 拼接后维度翻倍
            self.fusion_projection = nn.Linear(feat_dim * 2, feat_dim)
        elif fusion_method == "weighted_sum":
            # 可学习的权重参数
            self.weight_logkey = nn.Parameter(torch.tensor(0.5))
            self.weight_semantics = nn.Parameter(torch.tensor(0.5))
            self.fusion_projection = nn.Linear(feat_dim, feat_dim)
        elif fusion_method == "attention":
            # 注意力融合
            self.attention = nn.MultiheadAttention(feat_dim, num_heads=1, batch_first=True)
            self.fusion_projection = nn.Linear(feat_dim, feat_dim)
        else:
            self.fusion_projection = nn.Linear(feat_dim, feat_dim)
    
    def forward(self, logkeys, padding_masks, semantics):
        # 提取序列结构特征
        logkey_features = self.logkey_extractor(logkeys, padding_masks)  # (B, feat_dim)
        
        # 提取语义特征
        semantic_features = self.semantics_extractor(semantics)  # (B, feat_dim)
        
        # 特征融合
        if self.fusion_method == "concat":
            # 拼接融合
            fused_features = torch.cat([logkey_features, semantic_features], dim=-1)  # (B, feat_dim * 2)
            fused_features = self.fusion_projection(fused_features)  # (B, feat_dim)
            
        elif self.fusion_method == "weighted_sum":
            # 加权求和融合
            weight_logkey = torch.sigmoid(self.weight_logkey)
            weight_semantics = torch.sigmoid(self.weight_semantics)
            total_weight = weight_logkey + weight_semantics
            fused_features = (weight_logkey/total_weight) * logkey_features + \
                           (weight_semantics/total_weight) * semantic_features
            fused_features = self.fusion_projection(fused_features)
            
        elif self.fusion_method == "attention":
            # 注意力融合
            features_stack = torch.stack([logkey_features, semantic_features], dim=1)  # (B, 2, feat_dim)
            attended_features, _ = self.attention(features_stack, features_stack, features_stack)
            fused_features = attended_features.mean(dim=1)  # (B, feat_dim)
            fused_features = self.fusion_projection(fused_features)
            
        else:
            # 默认使用拼接
            fused_features = torch.cat([logkey_features, semantic_features], dim=-1)
            fused_features = self.fusion_projection(fused_features)
        
        # L2归一化，便于计算距离
        fused_features = F.normalize(fused_features, p=2, dim=1)
        
        return fused_features, logkey_features, semantic_features
    

# 修改MultiModalLogEncoder以支持三元组
class MultiModalLogEncoderWithTriplet(MultiModalLogEncoder):
    def __init__(self, logkey_extractor, semantics_extractor, feat_dim: int, fusion_method: str = "concat", num_classes: int = 2):
        super().__init__(logkey_extractor, semantics_extractor, feat_dim, fusion_method)
        self.classifier = nn.Linear(feat_dim, num_classes) # 加入分类器
        
    def forward(self, 
                logkeys, padding_masks, semantics,
                positive_logkeys=None, positive_padding_masks=None, positive_semantics=None,
                negative_logkeys=None, negative_padding_masks=None, negative_semantics=None):
        
        # 编码锚点样本
        anchor_features, anchor_logkey_feat, anchor_semantic_feat = super().forward(logkeys, padding_masks, semantics)
        anchor_logits = self.classifier(anchor_features)
        
        outputs = {
            'logits': anchor_logits,
            'anchor_features': anchor_features,
        }
        
        # 如果有三元组输入，编码正负样本
        if positive_logkeys is not None:
            positive_features, _, _ = super().forward(positive_logkeys, positive_padding_masks, positive_semantics)
            negative_features, _, _ = super().forward(negative_logkeys, negative_padding_masks, negative_semantics)
            
            outputs.update({
                'positive_features': positive_features,
                'negative_features': negative_features
            })
        
        return outputs
        


class TripletContrastiveLearning(nn.Module):
    def __init__(self, multimodal_encoder, margin=1.0, temperature=0.1):
        super(TripletContrastiveLearning, self).__init__()
        self.multimodal_encoder = multimodal_encoder
        self.margin = margin
        self.temperature = temperature
        
        # 三元组损失函数
        self.triplet_loss = nn.TripletMarginLoss(margin=margin, p=2)
        
        # 可选的对比学习损失
        self.contrastive_loss = nn.CosineEmbeddingLoss()
        
    def forward(self, anchor, positive, negative, padding_masks_anchor, 
                padding_masks_positive, padding_masks_negative,
                semantics_anchor, semantics_positive, semantics_negative):
        """
        前向传播计算三元组损失
        
        Args:
            anchor: 锚点样本的logkey序列 (B, T)
            positive: 正样本的logkey序列 (B, T)  
            negative: 负样本的logkey序列 (B, T)
            padding_masks_*: 对应的padding掩码 (B, T)
            semantics_*: 对应的语义序列 (B, T_sem)
        """
        # 编码三个样本
        anchor_features, _, _ = self.multimodal_encoder(
            anchor, padding_masks_anchor, semantics_anchor)
        positive_features, _, _ = self.multimodal_encoder(
            positive, padding_masks_positive, semantics_positive)
        negative_features, _, _ = self.multimodal_encoder(
            negative, padding_masks_negative, semantics_negative)
        
        return anchor_features, positive_features, negative_features
    
    def compute_triplet_loss(self, anchor_features, positive_features, negative_features):
        """计算三元组损失"""
        return self.triplet_loss(anchor_features, positive_features, negative_features)
    
    def compute_contrastive_loss(self, anchor_features, positive_features, negative_features):
        """计算对比学习损失"""
        batch_size = anchor_features.size(0)
        
        # 正样本对标签为1，负样本对标签为-1
        pos_labels = torch.ones(batch_size).to(anchor_features.device)
        neg_labels = -torch.ones(batch_size).to(anchor_features.device)
        
        # 正样本对损失
        pos_loss = self.contrastive_loss(anchor_features, positive_features, pos_labels)
        # 负样本对损失  
        neg_loss = self.contrastive_loss(anchor_features, negative_features, neg_labels)
        
        return (pos_loss + neg_loss) / 2
    
    def compute_infoNCE_loss(self, anchor_features, positive_features, negative_features):
        """计算InfoNCE损失(对比学习的另一种形式)"""
        # 计算正样本相似度
        pos_sim = F.cosine_similarity(anchor_features, positive_features, dim=-1) / self.temperature
        
        # 计算负样本相似度
        neg_sim = F.cosine_similarity(anchor_features.unsqueeze(1), 
                                    negative_features.unsqueeze(0), dim=-1) / self.temperature
        
        # 构建logits
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        
        # 标签：第一个位置是正样本
        labels = torch.zeros(logits.size(0), dtype=torch.long).to(anchor_features.device)
        
        return F.cross_entropy(logits, labels)

# 完整的三元组对比学习训练框架
class TripletLogContrastiveModel(nn.Module):
    def __init__(self, vocab_size, feat_dim, max_len, semantic_model, 
                 fusion_method="concat", margin=1.0, temperature=0.1):
        super(TripletLogContrastiveModel, self).__init__()
        
        # 构建多模态编码器
        logkey_extractor = LogKeyFeatureExtractor(vocab_size, feat_dim, max_len)
        semantics_extractor = LogSemanticsFeatureExtractor(semantic_model, feat_dim)
        
        multimodal_encoder = MultiModalLogEncoder(
            logkey_extractor, semantics_extractor, feat_dim, fusion_method)
        
        # 对比学习模块
        self.contrastive_learner = TripletContrastiveLearning(
            multimodal_encoder, margin, temperature)
        
    def forward(self, anchor, positive, negative, padding_masks_anchor,
                padding_masks_positive, padding_masks_negative,
                semantics_anchor, semantics_positive, semantics_negative,
                loss_type="triplet"):
        """
        前向传播
        
        Args:
            loss_type: 损失类型，可选 "triplet", "contrastive", "infoNCE"
        """
        # 获取特征
        anchor_features, positive_features, negative_features = self.contrastive_learner(
            anchor, positive, negative, padding_masks_anchor,
            padding_masks_positive, padding_masks_negative,
            semantics_anchor, semantics_positive, semantics_negative)
        
        # 计算损失
        if loss_type == "triplet":
            loss = self.contrastive_learner.compute_triplet_loss(
                anchor_features, positive_features, negative_features)
        elif loss_type == "contrastive":
            loss = self.contrastive_learner.compute_contrastive_loss(
                anchor_features, positive_features, negative_features)
        elif loss_type == "infoNCE":
            loss = self.contrastive_learner.compute_infoNCE_loss(
                anchor_features, positive_features, negative_features)
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        
        return {
            "loss": loss,
            "anchor_features": anchor_features,
            "positive_features": positive_features, 
            "negative_features": negative_features
        }
    
# model = TripletLogContrastiveModel(
#     vocab_size=500,
#     feat_dim=512,
#     max_len=128,
#     semantic_model=bertModel,  # 使用您config中的模型
#     fusion_method="concat",
#     margin=1.0,
#     temperature=0.1
# )


# 实例化参数
parameters = Parameters()

# 参数
vocab_size = parameters.vocab_size # logkey的种类数
feat_dim = parameters.feat_dim
max_seq_len = parameters.max_seq_len
train_batch_size= parameters.train_batch_size
test_batch_size= parameters.test_batch_size

# 实例化模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logkey_extractor = LogKeyFeatureExtractor(vocab_size, feat_dim, max_seq_len).to(device)
semantics_extractor = LogSemanticsFeatureExtractor(bertModel, feat_dim).to(device)
TripletModel = MultiModalLogEncoderWithTriplet(
    logkey_extractor, semantics_extractor, feat_dim, parameters.fusion_method, num_classes=2).to(device)  # 二分类


if __name__ == "__main__":
    print(TripletModel)
    pass

