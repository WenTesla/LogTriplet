from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.utils import shuffle
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import os
import sys
# Add project root (parent dir of this file) to sys.path so we can import pre_process reliably
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import npz_file,npz_data_file
from sklearn.decomposition import PCA,IncrementalPCA,KernelPCA
from sklearn.preprocessing import StandardScaler

# 长度
MAX_LEN = 75
# 降的维度
REDUCE_DIM = 64

# class LogDataset(Dataset):
#     def __init__(self, x, y=None):
#         # 如果 x 是 object 数组（变长序列），自动 pad 到 MAX_LEN 并 stack
#         if isinstance(x, np.ndarray) and x.dtype == object:
#             # 获取每个样本的 shape
#             shapes = [np.asarray(v).shape for v in x]
#             dim = shapes[0][1] if len(shapes[0]) > 1 else 1
#             x_pad = np.zeros((len(x), MAX_LEN, dim), dtype=np.float32)
#             for i, v in enumerate(x):
#                 arr = np.asarray(v)
#                 L = min(arr.shape[0], MAX_LEN)
#                 x_pad[i, :L, ...] = arr[:L]
#             x = x_pad
#         self.x = torch.tensor(x, dtype=torch.float32)
#         y_np = np.asarray(y, dtype=np.int64)  # 显式指定为int64
#         self.y = torch.tensor(y_np, dtype=torch.long)

#     def __len__(self):
#         return len(self.x)
#     def __getitem__(self, idx):
#         return self.x[idx], self.y[idx]

class LogDataset(Dataset):
    def __init__(self, x, y=None):
        # 保留原始数据引用，不做全量 pad/stack
        self.x = list(x)  # 或保留为原始 object array
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], int(self.y[idx])
    
# def collate_fn(batch):
#     # batch: list of (x, y); x 可以是 np.ndarray (T, D)
#     xs, ys = zip(*batch)
#     # 转为 tensor（更高效地从 numpy -> torch，避免慢路径警告）
#     xs_t = []
#     lengths = []
#     for x in xs:
#         # 如果是 numpy array，尽量避免复制并使用 from_numpy
#         if isinstance(x, np.ndarray):
#             arr = np.asarray(x, dtype=np.float32)
#             xs_t.append(torch.from_numpy(arr))
#             lengths.append(arr.shape[0])
#         else:
#             # 兼容 list 或其他可迭代类型
#             t = torch.as_tensor(x, dtype=torch.float32)
#             xs_t.append(t)
#             lengths.append(t.shape[0])
#     # pad_sequence 按时间维度 padding，得到 (B, L_max, D) 需要先 transpose if necessary
#     # pad_sequence expects sequence length first for each tensor: (L, D) -> we use batch_first after stacking
#     # pad to same time-length (each tensor shape: (T, D))
#     x_padded = pad_sequence(xs_t, batch_first=True, padding_value=0.0)  # (B, L_max, D)
#     ys_t = torch.tensor(ys, dtype=torch.long)
#     return x_padded, ys_t

def collate_fn(batch):
    xs, ys = zip(*batch)
    
    # 获取batch信息
    lengths = [x.shape[0] for x in xs]
    max_len = max(lengths)
    feature_dim = xs[0].shape[1]
    batch_size = len(xs)
    
    # 预分配numpy数组
    batch_array = np.zeros((batch_size, max_len, feature_dim), dtype=np.float32)
    
    # 批量填充
    for i, x in enumerate(xs):
        batch_array[i, :lengths[i]] = x  # 自动处理numpy数组
    
    # 单次tensor转换 - 消除警告
    x_padded = torch.from_numpy(batch_array)
    ys_t = torch.tensor(ys, dtype=torch.long)
    
    return x_padded, ys_t


def balancing(x, y):
    # 平衡数据集
    pos_idx = np.where(y == 1)[0] # 正样本
    neg_idx = np.where(y == 0)[0] # 负样本
    print(f"正样本数(异常): {len(pos_idx)}, 负样本数(正常): {len(neg_idx)}")
    if len(neg_idx) > len(pos_idx):
        print("负样本多于正样本")
        # neg_idx = shuffle(neg_idx)[:len(pos_idx) * 5] #将负样本数量下采样为正样本数量的5倍。
        neg_idx = shuffle(neg_idx)[:len(pos_idx)] #将负样本数量下采样为正样本数量的5倍。
    else:
        print("正样本多于负样本")
        pos_idx = shuffle(pos_idx)[:len(neg_idx)] #将正样本数量下采样为负样本数量。
    
    selected_idx = np.concatenate([pos_idx, neg_idx])
    selected_idx = shuffle(selected_idx)
    # 输出平衡后的样本数
    print(f"平衡后样本数: {len(selected_idx)}, 其中正样本数: {len(pos_idx)}, 负样本数: {len(neg_idx)}")
    return x[selected_idx], y[selected_idx]

def load_data(input_path=npz_file)->Dataset:
    # 加载numpy数据集
    data = np.load(input_path,allow_pickle=True)
    # 平衡数据集
    train_x, train_y = balancing(data['train_x'], data['train_y'])
    test_x, test_y = balancing(data['test_x'], data['test_y'])
    return LogDataset(train_x, train_y), LogDataset(test_x, test_y)

# 半监督的数据加载，只用正常样本训练，测试集保留异常样本,不平衡
def load_semi_data(input_path=npz_data_file)->DataLoader:
    print(f"加载数据集: {input_path}")
    # 加载numpy数据集
    data = np.load(input_path,allow_pickle=True)
    # 划分数据集
    train_x = data['train_x']
    train_y = data['train_y']
    test_x = data['test_x']
    test_y = data['test_y']
    # 只保留正常样本作为训练集
    train_x = train_x[train_y == 0]
    train_y = train_y[train_y == 0]
    print(f"type:{type(train_x)}, len:{len(train_x)}, sample0 type:{type(train_x[0])}, shape:{getattr(train_x[0],'shape', None)}")
    # 进行降维
    # train_x, test_x = reduce_dim(train_x, test_x, n_components=64)
    train_x, test_x = reduce_dim_incremental_simple(train_x, test_x, n_components=REDUCE_DIM, batch_size=10000)
    print(f"半监督训练集样本数: {len(train_x)}, 测试集样本数: {len(test_x)}")
    # 加载数据集
    return DataLoader(LogDataset(train_x, train_y), batch_size=32, shuffle=True,collate_fn=collate_fn), DataLoader(LogDataset(test_x, test_y), batch_size=32, shuffle=False,collate_fn=collate_fn)

# 降维dim
def reduce_dim(train_x, test_x, n_components=64):
    # 将变长序列的每个时间步的特征降维
    # train_x, test_x 是 object 数组
    all_data = np.vstack(train_x.tolist() + test_x.tolist())
    print(f"降维前特征维度: {all_data.shape[1]}")
    pca = PCA(n_components=n_components)
    pca.fit(all_data)
    train_x_reduced = np.array([pca.transform(x) for x in train_x])
    test_x_reduced = np.array([pca.transform(x) for x in test_x])
    print(f"降维后特征维度: {train_x_reduced[0].shape[1]}")
    return train_x_reduced, test_x_reduced


# 采用增量式PCA进行降维
def reduce_dim_incremental_simple(train_x: np.ndarray, test_x: np.ndarray, n_components=64, batch_size=10000):
    """
    简化版本
    """
    
    print("处理numpy array of lists...")
    # 提取特征
    for i in range(len(train_x)):
        train_x[i] = np.asarray(train_x[i], dtype=np.float32)
    for i in range(len(test_x)):
        test_x[i] = np.asarray(test_x[i], dtype=np.float32)
    print(f"训练集样本数: {len(train_x)}, 测试集样本数: {len(test_x)}")
    # 提取第三个维度
    train_x_3d = np.array([x[:, 2] for x in train_x])
    test_x_3d = np.array([x[:, 2] for x in test_x])
    print(f"样本0类型: {type(train_x_3d[0])}, 形状: {getattr(train_x_3d[0],'shape', None)}")
    # 标准化
    scaler = StandardScaler()
    train_x_3d = scaler.fit_transform(train_x_3d)
    test_x_3d = scaler.transform(test_x_3d)
    return train_x_3d, test_x_3d

def reduce_dim(train_x, test_x, n_components=64):
    # 提取第三个维度
    train_x_3d = np.array([x[:, 2] for x in train_x])
    test_x_3d = np.array([x[:, 2] for x in test_x])
    print(f"训练集样本数: {len(train_x_3d)}, 测试集样本数: {len(test_x_3d)}")
    print(f"样本0类型: {type(train_x_3d[0])}, 形状: {getattr(train_x_3d[0],'shape', None)}")

# 采用增量式PCA进行降维，优化内存使用
def reduce_dims(data, n_components=64, batch_size=10000):
    ipca = IncrementalPCA(n_components=n_components)
    num_samples = len(data)
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        batch_data = np.vstack(data[start:end].tolist())
        ipca.partial_fit(batch_data)
        print(f"Fitting batch {start} to {end}, cumulative samples: {end}")
    return ipca


if __name__ == "__main__":
    # 测试数据集加载
    train_dataset, test_dataset = load_semi_data()
    print(f"训练集样本数: {len(train_dataset)}, 测试集样本数: {len(test_dataset)}")
