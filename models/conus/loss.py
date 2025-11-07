import torch
from torch import nn
from torch.nn import functional as F
from parameter import parameters

class TripletLoss(nn.Module):

    def __init__(self, margin=1.0, lambda_triplet=0.1, temperature=0.5):
        """
        三元组损失函数
        
        Args:
            margin: 三元组损失的边界值
            lambda_triplet: 三元组损失的权重
            temperature: 对比学习温度参数
        """
        super().__init__()
        self.xent_loss = nn.CrossEntropyLoss(ignore_index=-1) # 忽略无监督样本的标签-1
        self.margin = margin # 三元组损失的边界值
        self.lambda_triplet = lambda_triplet # 三元组损失的权重
        self.temperature = temperature # 对比学习温度参数

    def forward(self, logits, label, anchor_feat, positive_feat, negative_feat): 
        """
        前向传播计算损失
        
        Args:
            logits: 分类logits (B, num_classes)
            label: 真实标签 (B,)
            anchor_feat: 锚点特征 (B, feat_dim)
            positive_feat: 正样本特征 (B, feat_dim)
            negative_feat: 负样本特征 (B, feat_dim)
        """
        # Cross-entropy loss
        ce_loss = self.xent_loss(logits, label) # 计算交叉熵损失

        # 三元组损失 - 基础版本
        pos_dist = F.pairwise_distance(anchor_feat, positive_feat, p=2)
        neg_dist = F.pairwise_distance(anchor_feat, negative_feat, p=2)
        triplet_loss = F.relu(pos_dist - neg_dist + self.margin).mean() # 计算三元组损失 max(0,d(a,p)−d(a,n)+m)

        # 可选的对比学习风格的三元组损失
        cl_triplet_loss = self._compute_contrastive_triplet_loss(
            anchor_feat, positive_feat, negative_feat) # 计算对比学习风格的三元组损失

        # 组合损失
        if torch.isnan(ce_loss).any():
            # 如果交叉熵损失为NaN（无监督场景），只使用三元组损失
            loss = self.lambda_triplet * (triplet_loss + cl_triplet_loss) / 2
        else:
            loss = ce_loss + self.lambda_triplet * (triplet_loss + cl_triplet_loss) / 2

        return {
            'loss': loss, # 总损失
            'ce_loss': ce_loss, # 交叉熵损失
            'triplet_loss': triplet_loss, # 基础三元组损失
            'cl_triplet_loss': cl_triplet_loss, # 对比学习风格的三元组损失
        }

    def _compute_contrastive_triplet_loss(self, anchor, positive, negative):
        """
        使用对比学习风格计算三元组损失
        """
        # 归一化特征
        norm_anchor = F.normalize(anchor, dim=1)
        norm_positive = F.normalize(positive, dim=1)
        norm_negative = F.normalize(negative, dim=1)

        # 计算相似度
        pos_sim = torch.sum(norm_anchor * norm_positive, dim=1)  # (B,)
        neg_sim = torch.sum(norm_anchor * norm_negative, dim=1)  # (B,)

        # 对比学习风格的三元组损失
        # 我们希望 pos_sim >> neg_sim
        cl_loss = -torch.log(torch.exp(pos_sim / self.temperature) / 
                           (torch.exp(pos_sim / self.temperature) + 
                            torch.exp(neg_sim / self.temperature))).mean()

        return cl_loss

# 未使用
class HardTripletLoss(nn.Module):

    def __init__(self, margin=1.0, lambda_triplet=0.1, hard_ratio=0.5):
        """
        困难三元组损失函数
        
        Args:
            margin: 三元组损失的边界值
            lambda_triplet: 三元组损失的权重
            hard_ratio: 困难样本比例
        """
        super().__init__()
        self.xent_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.margin = margin
        self.lambda_triplet = lambda_triplet
        self.hard_ratio = hard_ratio

    def forward(self, logits, label, anchor_feat, positive_feat, negative_feat):
        """
        前向传播计算困难三元组损失
        """
        # Cross-entropy loss
        ce_loss = self.xent_loss(logits, label)

        # 计算所有样本的三元组损失
        pos_dist = F.pairwise_distance(anchor_feat, positive_feat, p=2)
        neg_dist = F.pairwise_distance(anchor_feat, negative_feat, p=2)
        triplet_losses = F.relu(pos_dist - neg_dist + self.margin)

        # 选择困难样本（损失最大的前hard_ratio比例）
        k = max(1, int(self.hard_ratio * triplet_losses.size(0)))
        hard_triplet_loss = torch.topk(triplet_losses, k=k).values.mean()

        # 组合损失
        if torch.isnan(ce_loss).any():
            loss = self.lambda_triplet * hard_triplet_loss
        else:
            loss = ce_loss + self.lambda_triplet * hard_triplet_loss

        return {
            'loss': loss,
            'ce_loss': ce_loss,
            'hard_triplet_loss': hard_triplet_loss,
        }

# 未使用
class MultiModalTripletLoss(nn.Module):

    def __init__(self, margin=1.0, lambda_triplet=0.1, lambda_modality=0.05):
        """
        多模态三元组损失函数
        
        Args:
            margin: 三元组损失的边界值
            lambda_triplet: 三元组损失的权重
            lambda_modality: 模态一致性损失的权重
        """
        super().__init__()
        self.xent_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.margin = margin
        self.lambda_triplet = lambda_triplet
        self.lambda_modality = lambda_modality

    def forward(self, logits, label, 
                anchor_feat, positive_feat, negative_feat,
                anchor_logkey_feat=None, anchor_semantic_feat=None,
                positive_logkey_feat=None, positive_semantic_feat=None):
        """
        前向传播计算多模态三元组损失
        
        Args:
            anchor_logkey_feat: 锚点的logkey特征 (B, feat_dim)
            anchor_semantic_feat: 锚点的语义特征 (B, feat_dim)
            ... 其他类似
        """
        # Cross-entropy loss
        ce_loss = self.xent_loss(logits, label)

        # 基础三元组损失
        pos_dist = F.pairwise_distance(anchor_feat, positive_feat, p=2)
        neg_dist = F.pairwise_distance(anchor_feat, negative_feat, p=2)
        triplet_loss = F.relu(pos_dist - neg_dist + self.margin).mean()

        # 模态一致性损失（如果提供了模态特定特征）
        modality_loss = 0.0
        if (anchor_logkey_feat is not None and anchor_semantic_feat is not None and
            positive_logkey_feat is not None and positive_semantic_feat is not None):
            
            # 确保不同模态的特征在相同样本上保持一致
            anchor_modality_sim = F.cosine_similarity(anchor_logkey_feat, anchor_semantic_feat, dim=1)
            positive_modality_sim = F.cosine_similarity(positive_logkey_feat, positive_semantic_feat, dim=1)
            
            modality_loss = (1.0 - anchor_modality_sim).mean() + (1.0 - positive_modality_sim).mean()
            modality_loss = modality_loss / 2.0

        # 组合损失
        if torch.isnan(ce_loss).any():
            loss = self.lambda_triplet * triplet_loss + self.lambda_modality * modality_loss
        else:
            loss = ce_loss + self.lambda_triplet * triplet_loss + self.lambda_modality * modality_loss

        return {
            'loss': loss,
            'ce_loss': ce_loss,
            'triplet_loss': triplet_loss,
            'modality_loss': modality_loss,
        }

# 定义损失函数的实例
triplet_loss = TripletLoss(margin=1.0, lambda_triplet=0.1, temperature=0.5)
hard_triplet_loss = HardTripletLoss()

# 使用示例
if __name__ == "__main__":
    # 初始化损失函数
    triplet_loss_fn = TripletLoss(margin=1.0, lambda_triplet=0.1)
    
    # 模拟数据
    batch_size = 32
    feat_dim = 256
    num_classes = 10
    
    logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))
    anchor_feat = torch.randn(batch_size, feat_dim)
    positive_feat = torch.randn(batch_size, feat_dim)
    negative_feat = torch.randn(batch_size, feat_dim)
    
    # 计算损失
    loss_dict = triplet_loss_fn(logits, labels, anchor_feat, positive_feat, negative_feat)
    
    print("损失明细:")
    for key, value in loss_dict.items():
        print(f"{key}: {value.item():.4f}")


