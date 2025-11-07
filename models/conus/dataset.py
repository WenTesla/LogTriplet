from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils import evolution,sequence_evolution
from config import bertTokenizer,output_dir,logger
import ast
from model import LogKeyFeatureExtractor
from functools import partial
import pandas as pd

class LogDataset(Dataset):
    def __init__(self,
                 raw_data,
                 tokenizer,
                 max_seq_len: int = 128, # 最大序列长度
                 sup_ratio: float = 1.0, # 监督比例
                 noise_ratio: float = 0.0, # 噪声比例
                 semantic_evo_ratio: float = 0.0, # 语义增强比例
                 seqence_evo_ratio: float = 0.0): # 序列增强比例
        self.dataset = []
        dataset_len = len(raw_data['semantics'])
        for idx in range(dataset_len):
            log_semantics = raw_data['semantics'][idx]
            if np.random.rand() < semantic_evo_ratio: # 语义增强比例
                log_semantics = evolution(log_semantics, tokenizer)
            else: # 直接分词
                log_semantics = log_semantics.split()
            log_sequence = ast.literal_eval(raw_data['sequences'][idx]) # 安全转为list
            if np.random.rand() < seqence_evo_ratio:
                log_sequence = sequence_evolution(log_sequence)
            
            log_sequence_mask = [1] * len(log_sequence) # 告诉模型序列中的哪些位置是有效数据，哪些是为了统一长度而填充的无效数据，避免无效数据干扰模型计算
            if len(log_sequence) < max_seq_len: # 不足则补齐
                log_sequence += [0] * (max_seq_len - len(log_sequence))
                log_sequence_mask += [0] * (max_seq_len - len(log_sequence_mask))
            else: # 超过则截断
                log_sequence = log_sequence[:max_seq_len]
                log_sequence_mask = log_sequence_mask[:max_seq_len]
            # 设置标签，0表示正常，1表示异常，-1表示无监督，其中
            # true_label = 0 if raw_data['labels'][idx] == 'Normal' else 1
            true_label = raw_data['labels'][idx]
            if np.random.rand() < sup_ratio: # 监督比例，如果是100%监督，则所有样本都有标签
                train_label = true_label # 训练标签
                if np.random.rand() < noise_ratio: # 噪声比例，如果是20%噪声，则20%的标签会被翻转
                    train_label = 0 if true_label == 1 else 1
            else:
                train_label = -1

            self.dataset.append((log_semantics, log_sequence, log_sequence_mask, true_label, train_label))

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)

# 组合函数
def collate_fn(batch, tokenizer):
    log_semantics, log_sequences, log_sequence_masks, true_labels, train_labels = map(list, zip(*batch))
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


# 加载数据
def load_data(tokenizer,
              data_file: str, # 
              batch_size: int = 16,
              max_seq_len: int = 32,
              sup_ratio: float = 1.0, # 监督比例
              noise_ratio: float = 0.0,
              semantic_evo_ratio: float = 0.0, # 语义增强比例
              seq_evo_ratio: float = 0.0): # 序列增强比例
    data_df = pd.read_csv(data_file)
    raw_data = {
        'semantics': data_df['Contents'].values.tolist(), # 事件模板序列
        'sequences': data_df['EventIds'].values.tolist(), # 日志ID序列
        'labels': data_df['Labels'].values.tolist() # 标签
    }

    dataset = LogDataset(raw_data, tokenizer,
                         max_seq_len=max_seq_len,
                         sup_ratio=sup_ratio,
                         noise_ratio=noise_ratio,
                         semantic_evo_ratio=semantic_evo_ratio,
                         seqence_evo_ratio=seq_evo_ratio)
    log_collate_fn = partial(collate_fn, tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=log_collate_fn)
    print(f"加载数据{data_file}完成，样本数：{len(dataset)}")
    print(f"其中真实标签分布：{np.bincount(data_df['Labels'].values)}")
    print(f"监督比例：{sup_ratio}, 噪声比例：{noise_ratio}, 语义增强比例：{semantic_evo_ratio}, 序列增强比例：{seq_evo_ratio}")

    return dataloader

# train_data_Loader =  load_data(tokenizer=bertTokenizer,
#                                data_file=os.path.join(output_dir,"train_data_5751.csv"),
#                                batch_size=16,
#                                max_seq_len=32,
#                                sup_ratio=1.0,
#                                noise_ratio=0.0,
#                                semantic_evo_ratio=0.0,
#                                seq_evo_ratio=0.0)
# 测试代码
# test_data_Loader =  load_data(tokenizer=bertTokenizer,
#                               data_file=os.path.join(output_dir,"test_data_569310.csv"),
#                                batch_size=16,
#                                max_seq_len=32,
#                                sup_ratio=1.0,
#                                noise_ratio=0.0,
#                               semantic_evo_ratio=0.0,
#                               seq_evo_ratio=0.0)


if __name__ == "__main__":
    # 测试数据集
    # raw_data = {
    #     'semantics': ['正常登录', '异常登录', '正常支付', '异常支付'],
    #     'sequences': ['[1, 2, 3]', '[1, 2, 3]', '[4, 5, 6]', '[4, 5, 6]'],
    #     'labels': ['Normal', 'Abnormal', 'Normal', 'Abnormal']
    # }
    # tokenizer = bertTokenizer  # 替换为实际的tokenizer
    # dataset = LogDataset(raw_data, tokenizer)
    # dataloader = DataLoader(dataset, batch_size=2, collate_fn=lambda x: collate_fn(x, tokenizer))
    # feature_extractor = LogKeyFeatureExtractor(vocab_size=100, feat_dim=256, max_len=128)
    # for batch in dataloader:
    #     # print(batch)
    #     # 这里可以添加对batch的进一步处理
    #     features = feature_extractor(batch['sequences'], batch['sequence_masks'])
    #     # print(features.shape)  # 输出特征的形状进行验证
    # pass
    
    # 打印出每个批次的内容
    # for batch in train_data_Loader:
    #     logger.info(f"批次内容: {batch}")
    #     break  # 只打印第一个批次进行测试


    pass