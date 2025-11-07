from triplet_dataset import load_triplet_data
from tqdm import tqdm
import torch
from model import TripletModel
from loss import triplet_loss
from typing import Dict
from torch.utils.tensorboard import SummaryWriter
from parameter import parameters
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config import get_logger,model_checkpoints_dir,output_dir,bertTokenizer,bge_small_en_model,dataset  # 或 from config import *
import logging
from datetime import datetime

logger = get_logger("[训练]",Level=logging.INFO)

# loss_fn = TripletLoss(margin=1.0, lambda_triplet=0.1, temperature=0.5)
experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
print(f"开始训练实验: {experiment_name}")
writer = SummaryWriter(f"runs/{dataset}_triplet_experiment/{experiment_name}/")

# 训练数据集
def train(model,data_loader,criterion,optimizer,device='cuda',epochs=10):
    model.train()
    model.to(device)
    print("训练模型...")
    for epoch in range(epochs):
        epoch_total_loss = 0.0 # 记录每个epoch的总损失
        epoch_ce_loss = 0.0 # 记录每个epoch的交叉熵损失
        epoch_triplet_loss = 0.0 # 记录每个epoch的三元组损失
        for batch_idx, batch in enumerate(tqdm(data_loader, desc=f"Epoch {epoch} Training")):
            # 将数据移动到设备
            batch = _move_to_device(batch,device)
            
            # 前向传播
            outputs = model(
                logkeys=batch['anchor_sequences'],
                padding_masks=batch['anchor_sequence_masks'],
                semantics=batch['anchor_semantics'],
                
                positive_logkeys=batch['positive_sequences'],
                positive_padding_masks=batch['positive_sequence_masks'],
                positive_semantics=batch['positive_semantics'],
                
                negative_logkeys=batch['negative_sequences'],
                negative_padding_masks=batch['negative_sequence_masks'],
                negative_semantics=batch['negative_semantics'],
            )
            
            # 计算损失
            loss_dict = criterion(
                logits=outputs['logits'],
                label=batch['anchor_train_labels'],
                anchor_feat=outputs['anchor_features'],
                positive_feat=outputs['positive_features'],
                negative_feat=outputs['negative_features']
            )
            
            loss = loss_dict['loss']
            if (batch_idx + 1) % 10 == 0:
                logger.debug(f"批次 {batch_idx+1}, 损失: {loss.item():.4f}, 交叉熵损失: {loss_dict['ce_loss'].item():.4f}, 三元组损失: {loss_dict['triplet_loss'].item():.4f}")
                # 记录损失到 TensorBoard
                writer.add_scalar('训练/总损失', loss.item(), epoch * len(data_loader) + batch_idx)
                writer.add_scalar('训练/交叉熵损失', loss_dict['ce_loss'].item(), epoch * len(data_loader) + batch_idx)
                writer.add_scalar('训练/三元组损失', loss_dict['triplet_loss'].item(), epoch * len(data_loader) + batch_idx)
            epoch_total_loss += loss.item()
            epoch_ce_loss += loss_dict['ce_loss'].item()
            epoch_triplet_loss += loss_dict['triplet_loss'].item()
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # 每一个epoch结束保存一次模型
        if not os.path.exists(model_checkpoints_dir):
            os.makedirs(model_checkpoints_dir)
        # 每十个epoch保存一次模型
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(model_checkpoints_dir, f'triplet_model_epoch_{epoch+1}.pth'))
        # print(f"Epoch {epoch+1} 模型已保存。")
        # 统计损失
        logger.info(f"Epoch {epoch+1}/{epochs}, 平均损失: {epoch_total_loss/(batch_idx+1):.4f}, 平均交叉熵损失: {epoch_ce_loss/(batch_idx+1):.4f}, 平均三元组损失: {epoch_triplet_loss/(batch_idx+1):.4f}")
    # 保存模型
    torch.save(model.state_dict(), os.path.join(model_checkpoints_dir, 'triplet_model.pth'))
    print("模型训练完成并已保存。")
    writer.close()

def _move_to_device(batch: Dict, device) -> Dict:
    """将批次数据移动到设备"""
    device_batch = {}
    for key, value in batch.items():
        # print(f"type of {key}: {type(value)}")
        if isinstance(value, torch.Tensor):
            device_batch[key] = value.to(device)
        else :
            device_batch[key] = {
                k: v.to(device) for k, v in value.items()
            }
    return device_batch

if __name__ == "__main__":
    train_triplet_data_Loader = load_triplet_data(
        tokenizer=bertTokenizer,
        # data_file=os.path.join(output_dir,"train_data_5751.csv"),
        # data_file=os.path.join(output_dir,"train_data_2374.csv"),
        data_file=os.path.join(output_dir,"train_data.csv"),
        batch_size=parameters.train_batch_size,
        max_seq_len=parameters.max_seq_len,
        sup_ratio=parameters.sup_ratio,
        noise_ratio=parameters.noise_ratio,
        semantic_evo_ratio=parameters.semantic_evo_ratio,
        sequence_evo_ratio=parameters.sequence_evo_ratio,
        triplet_mode=True
    )
    optimizer = torch.optim.AdamW(TripletModel.parameters(), lr=1e-4, weight_decay=1e-5)
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train(TripletModel, train_triplet_data_Loader, triplet_loss, optimizer, epochs=parameters.num_epochs)
    # 保存配置文件
    
    logger.info(f"配置参数{parameters.save_to_yaml(os.path.join(model_checkpoints_dir, 'training_config.yaml'))}")
    pass
