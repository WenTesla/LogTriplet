import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import evolution,sequence_evolution
from config import bertTokenizer,output_dir,logger
import ast
import pandas as pd
from functools import partial
from parameter import parameters

class TripletLogDataset(Dataset):
    def __init__(self, 
                 raw_data,
                 tokenizer,
                 max_seq_len: int = 128,
                 sup_ratio: float = 1.0,
                 noise_ratio: float = 0.0,
                 semantic_evo_ratio: float = 0.0,
                 sequence_evo_ratio: float = 0.0,
                 triplet_mode: bool = True):
        
        self.dataset = []
        self.triplet_mode = triplet_mode
        dataset_len = len(raw_data['semantics'])
        
        # 首先构建所有样本
        for idx in range(dataset_len):
            log_semantics = raw_data['semantics'][idx]
            if np.random.rand() < semantic_evo_ratio:
                log_semantics = evolution(log_semantics, tokenizer)
            else:
                log_semantics = log_semantics.split()

            log_sequence = ast.literal_eval(raw_data['sequences'][idx])
            if np.random.rand() < sequence_evo_ratio: # 序列增强
                log_sequence = sequence_evolution(log_sequence, vocab_size=parameters.vocab_size)
            
            log_sequence_mask = [1] * len(log_sequence)
            
            if len(log_sequence) < max_seq_len:
                log_sequence += [0] * (max_seq_len - len(log_sequence))
                log_sequence_mask += [0] * (max_seq_len - len(log_sequence_mask))
            else:
                log_sequence = log_sequence[:max_seq_len]
                log_sequence_mask = log_sequence_mask[:max_seq_len]
                
            true_label = raw_data['labels'][idx]
            if np.random.rand() < sup_ratio:
                train_label = true_label
                if np.random.rand() < noise_ratio:
                    train_label = 0 if true_label == 1 else 1
            else:
                train_label = -1

            self.dataset.append({
                'semantics': log_semantics,
                'sequence': log_sequence,
                'sequence_mask': log_sequence_mask,
                'true_label': true_label,
                'train_label': train_label,
                'idx': idx
            })
        
        # 构建标签索引映射（用于三元组采样）
        self.label_to_indices = {}
        for idx, item in enumerate(self.dataset):
            label = item['true_label']
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)
        
        self.unique_labels = list(self.label_to_indices.keys())
        logger.info(f"三元组数据集构建完成，总样本数: {len(self.dataset)}, 标签分布: { {label: len(indices) for label, indices in self.label_to_indices.items()} }")
    
    def __getitem__(self, index):
        if self.triplet_mode:
            return self._get_triplet_item(index)
        else:
            return self._get_single_item(index)
    
    def _get_single_item(self, index):
        """获取单个样本（用于验证）"""
        item = self.dataset[index]
        return {
            'semantics': item['semantics'],
            'sequence': item['sequence'],
            'sequence_mask': item['sequence_mask'],
            'true_label': item['true_label'],
            'train_label': item['train_label']
        }
    
    def _get_triplet_item(self, index):
        """获取三元组样本（用于训练）"""
        anchor_item = self.dataset[index]
        anchor_label = anchor_item['true_label']
        
        # 选择正样本（相同标签）
        positive_indices = [idx for idx in self.label_to_indices[anchor_label] if idx != index]
        if not positive_indices:
            positive_idx = index  # 如果没有其他正样本，使用自身
        else:
            positive_idx = np.random.choice(positive_indices)
        positive_item = self.dataset[positive_idx]
        
        # 选择负样本（不同标签）
        negative_labels = [l for l in self.unique_labels if l != anchor_label]
        if negative_labels:
            negative_label = np.random.choice(negative_labels)
            negative_idx = np.random.choice(self.label_to_indices[negative_label])
            negative_item = self.dataset[negative_idx]
        else:
            # 如果只有一种标签，随机选择其他样本作为负样本
            negative_idx = np.random.choice([i for i in range(len(self.dataset)) if i != index])
            negative_item = self.dataset[negative_idx]
        
        return {
            # 锚点样本
            'anchor_semantics': anchor_item['semantics'],
            'anchor_sequence': anchor_item['sequence'],
            'anchor_sequence_mask': anchor_item['sequence_mask'],
            'anchor_train_label': anchor_item['train_label'],
            'anchor_true_label': anchor_item['true_label'],
            
            # 正样本
            'positive_semantics': positive_item['semantics'],
            'positive_sequence': positive_item['sequence'],
            'positive_sequence_mask': positive_item['sequence_mask'],
            'positive_train_label': positive_item['train_label'],
            
            # 负样本
            'negative_semantics': negative_item['semantics'],
            'negative_sequence': negative_item['sequence'],
            'negative_sequence_mask': negative_item['sequence_mask'],
            'negative_train_label': negative_item['train_label'],
        }
    
    def __len__(self):
        return len(self.dataset)
    
def collate_fn(batch, tokenizer):
    # log_semantics, log_sequences, log_sequence_masks, true_labels, train_labels = map(list, zip(*batch))
    log_semantics = [item['semantics'] for item in batch]
    log_sequences = [item['sequence'] for item in batch]
    log_sequence_masks = [item['sequence_mask'] for item in batch]
    true_labels = [item['true_label'] for item in batch]
    train_labels = [item['train_label'] for item in batch]
    log_semantics = tokenizer(log_semantics,
                              padding=True,
                              truncation=True,
                              max_length=256,
                              is_split_into_words=True,
                              add_special_tokens=True,
                              return_tensors='pt')
    log_sequences = torch.tensor(log_sequences, dtype=torch.long)
    log_sequence_masks = torch.tensor(log_sequence_masks, dtype=torch.bool)
    true_labels = torch.tensor(true_labels, dtype=torch.long)
    train_labels = torch.tensor(train_labels, dtype=torch.long)

    return {
        'semantics': log_semantics, # 只有文本没有编码过
        'sequences': log_sequences,
        'sequence_masks': log_sequence_masks,
        'true_labels': true_labels,
        'train_labels': train_labels,
    }

def triplet_collate_fn(batch, tokenizer):
    """三元组数据的组合函数"""
    if 'anchor_semantics' in batch[0]:  # 三元组模式
        # 锚点数据
        anchor_semantics = [item['anchor_semantics'] for item in batch]
        anchor_sequences = [item['anchor_sequence'] for item in batch]
        anchor_sequence_masks = [item['anchor_sequence_mask'] for item in batch]
        anchor_train_labels = [item['anchor_train_label'] for item in batch]
        anchor_true_labels = [item['anchor_true_label'] for item in batch]
        
        # 正样本数据
        positive_semantics = [item['positive_semantics'] for item in batch]
        positive_sequences = [item['positive_sequence'] for item in batch]
        positive_sequence_masks = [item['positive_sequence_mask'] for item in batch]
        positive_train_labels = [item['positive_train_label'] for item in batch]
        
        # 负样本数据
        negative_semantics = [item['negative_semantics'] for item in batch]
        negative_sequences = [item['negative_sequence'] for item in batch]
        negative_sequence_masks = [item['negative_sequence_mask'] for item in batch]
        negative_train_labels = [item['negative_train_label'] for item in batch]
        
        # 处理语义数据
        def process_semantics(semantics_list):
            return tokenizer(
                semantics_list,
                padding=True,
                truncation=True,
                max_length=256,
                is_split_into_words=True,
                add_special_tokens=True,
                return_tensors='pt'
            )
        
        anchor_semantics_tensor = process_semantics(anchor_semantics)
        positive_semantics_tensor = process_semantics(positive_semantics)
        negative_semantics_tensor = process_semantics(negative_semantics)
        # 转换为tensor
        anchor_sequences = torch.tensor(anchor_sequences, dtype=torch.long)
        anchor_sequence_masks = torch.tensor(anchor_sequence_masks, dtype=torch.bool)
        anchor_train_labels = torch.tensor(anchor_train_labels, dtype=torch.long)
        anchor_true_labels = torch.tensor(anchor_true_labels, dtype=torch.long)
        
        positive_sequences = torch.tensor(positive_sequences, dtype=torch.long)
        positive_sequence_masks = torch.tensor(positive_sequence_masks, dtype=torch.bool)
        positive_train_labels = torch.tensor(positive_train_labels, dtype=torch.long)
        
        negative_sequences = torch.tensor(negative_sequences, dtype=torch.long)
        negative_sequence_masks = torch.tensor(negative_sequence_masks, dtype=torch.bool)
        negative_train_labels = torch.tensor(negative_train_labels, dtype=torch.long)
        
        return {
            # 锚点
            'anchor_semantics': anchor_semantics_tensor,
            'anchor_sequences': anchor_sequences,
            'anchor_sequence_masks': anchor_sequence_masks,
            'anchor_train_labels': anchor_train_labels,
            'anchor_true_labels': anchor_true_labels,
            
            # 正样本
            'positive_semantics': positive_semantics_tensor,
            'positive_sequences': positive_sequences,
            'positive_sequence_masks': positive_sequence_masks,
            'positive_train_labels': positive_train_labels,
            
            # 负样本
            'negative_semantics': negative_semantics_tensor,
            'negative_sequences': negative_sequences,
            'negative_sequence_masks': negative_sequence_masks,
            'negative_train_labels': negative_train_labels,
        }
    else:  # 单样本模式
        # from your_dataset_file import collate_fn  # 导入您原来的collate_fn
        return collate_fn(batch, tokenizer)
    

def load_triplet_data(tokenizer,
                     data_file: str,
                     batch_size: int = 16,
                     max_seq_len: int = 128,
                     sup_ratio: float = 1.0,
                     noise_ratio: float = 0.0,
                     semantic_evo_ratio: float = 0.0,
                     sequence_evo_ratio: float = 0.0,
                     triplet_mode: bool = True):
    """加载三元组数据"""
    data_df = pd.read_csv(data_file)
    raw_data = {
        'semantics': data_df['Contents'].values.tolist(),
        'sequences': data_df['EventIds'].values.tolist(),
        'labels': data_df['Labels'].values.tolist()
    }

    dataset = TripletLogDataset(
        raw_data, tokenizer,
        max_seq_len=max_seq_len,
        sup_ratio=sup_ratio,
        noise_ratio=noise_ratio,
        semantic_evo_ratio=semantic_evo_ratio,
        sequence_evo_ratio=sequence_evo_ratio,
        triplet_mode=triplet_mode
    )
    
    collate_fn_to_use = partial(triplet_collate_fn, tokenizer=tokenizer) if triplet_mode else partial(collate_fn, tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=8, collate_fn=collate_fn_to_use, shuffle=triplet_mode)
    
    mode = "三元组" if triplet_mode else "单样本"
    logger.info(f"加载{mode}数据 {data_file} 完成，样本数：{len(dataset)}")
    logger.info(f"batch_size：{batch_size}, max_seq_len：{max_seq_len}, 监督比例：{sup_ratio}, 噪声比例：{noise_ratio}, 语义增强：{semantic_evo_ratio}, 序列增强：{sequence_evo_ratio}")

    return dataloader


# train_triplet_data_Loader = load_triplet_data(
#     tokenizer=bertTokenizer,
#     data_file=os.path.join(output_dir,"train_data_5751.csv"),
#     batch_size=32,
#     max_seq_len=128,
#     sup_ratio=1.0,
#     noise_ratio=0.0,
#     semantic_evo_ratio=0.3,
#     sequence_evo_ratio=0.0,
#     triplet_mode=True
# )

# test_triplet_data_Loader = load_triplet_data(
#     tokenizer=bertTokenizer,
#     data_file=os.path.join(output_dir, "test_data_569310.csv"),
#     batch_size=16,
#     max_seq_len=32,
#     sup_ratio=1.0,
#     noise_ratio=0.0,
#     semantic_evo_ratio=0.0,  # 验证时不使用增强
#     sequence_evo_ratio=0.0,
#     triplet_mode=False  # 验证时使用单样本模式
# )

if __name__ == "__main__":
    # for batch in train_triplet_data_Loader:
    #     logger.info(f"批次内容: {batch}")
    #     break  # 只打印第一个批次进行测试
    pass
