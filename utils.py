import os
import torch
import random
import numpy as np


def set_seed(seed: int):
    """ Set RNG seeds for python's `random` module, numpy and torch"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 在句子中随机位置插入一个词
def word_insert(sent: str, word: str) -> list:
    sent_ls = sent.split()
    sent_ls.insert(np.random.randint(0, len(sent_ls) + 1), word)
    return sent_ls

# 随机删除句子中的一个词
def word_drop(sent: str) -> list:
    sent_ls = sent.split()
    if len(sent_ls) > 1:
        sent_ls.pop(np.random.randint(0, len(sent_ls)))
    return sent_ls

# 随机替换句子中的一个词
def word_replace(sent: str, word: str) -> list:
    sent_ls = sent.split()
    idx = np.random.randint(0, len(sent_ls))
    sent_ls[idx] = word
    return sent_ls

# 随机打乱句子中的一段词序
def word_shuffle(sent: str) -> list:
    sent_ls = sent.split()
    left = np.random.randint(0, len(sent_ls) - 1)
    right = np.random.randint(left + 1, len(sent_ls))
    sent_shuffle = sent_ls[left:right]
    random.shuffle(sent_shuffle)
    return sent_ls[:left] + sent_shuffle + sent_ls[right:]

# 对句子进行随机数据增强
def evolution(sent: str, tokenizer) -> list:
    op = np.random.randint(0, 3)
    if op == 0:
        word_id = np.random.randint(10000, 25000)
        word = ''.join(tokenizer.decode(word_id).split())
        sent_ls = word_insert(sent, word)
    elif op == 1:
        sent_ls = word_drop(sent)
    elif op == 2:
        word_id = np.random.randint(10000, 25000)
        word = ''.join(tokenizer.decode(word_id).split())
        sent_ls = word_replace(sent, word)
    else:
        sent_ls = word_shuffle(sent)

    return sent_ls

# 随机替换序列（仅支持list输入）
def sequence_random_replace(seq: list, replace_ratio: float = 0.1, vocab_size: int = 50) -> list:
    """
    随机替换序列中的元素，确保替换的ID在词表范围内
    
    参数:
        seq: 输入序列（list of int）
        replace_ratio: 替换比例（0-1）
        vocab_size: 词表大小，用于限制替换ID的范围
    """
    seq_len = len(seq)
    num_replace = int(seq_len * replace_ratio)
    if num_replace > 0 and vocab_size > 1:  # 避免vocab_size=1时出错
        replace_indices = random.sample(range(seq_len), num_replace)
        # 生成[1, vocab_size-1]范围内的随机ID（排除0，防止与padding冲突）
        max_id = vocab_size - 1
        for idx in replace_indices:
            seq[idx] = random.randint(1, max_id)  # 严格限制在词表范围内
    return seq


# 随机裁剪序列（仅支持list输入）
def sequence_random_crop(seq: list, crop_ratio: float = 0.1) -> list:
    seq_len = len(seq)
    crop_len = int(seq_len * crop_ratio)
    if crop_len == 0:
        return seq.copy()  # 避免返回原列表引用
    # 随机选择裁剪起始位置
    start_idx = random.randint(0, seq_len - crop_len)
    # 裁剪：保留除 [start_idx:start_idx+crop_len] 外的元素
    return seq[:start_idx] + seq[start_idx + crop_len:]


# 随机掩码序列（仅支持list输入）
def sequence_random_mask(seq: list, mask_ratio: float = 0.1, mask_token_id: int = 0) -> list:
    seq_len = len(seq)
    num_mask = int(seq_len * mask_ratio)
    if num_mask > 0:
        mask_indices = random.sample(range(seq_len), num_mask)
        for idx in mask_indices:
            seq[idx] = mask_token_id
    return seq


# 随机打乱序列（仅支持list输入）
def sequence_random_shuffle(seq: list, shuffle_ratio: float = 0.1) -> list:
    seq_len = len(seq)
    shuffle_len = int(seq_len * shuffle_ratio)
    if shuffle_len < 2:
        return seq.copy()  # 至少2个元素才需要打乱
    # 随机选择子序列起始位置
    start_idx = random.randint(0, seq_len - shuffle_len)
    # 提取子序列并打乱
    subseq = seq[start_idx:start_idx + shuffle_len]
    random.shuffle(subseq)
    # 替换原位置的子序列
    return seq[:start_idx] + subseq + seq[start_idx + shuffle_len:]


# 随机数据增强（仅支持list输入）
def sequence_evolution(seq: list, replace_ratio: float = 0.1, crop_ratio: float = 0.1,
                       mask_ratio: float = 0.1, shuffle_ratio: float = 0.1,
                       mask_token_id: int = 0, vocab_size: int = 50) -> list:
    # 随机选择一种增强操作
    op = random.randint(0, 3)
    if op == 0:
        return sequence_random_replace(seq.copy(), replace_ratio, vocab_size)  # 传副本避免修改原列表
    elif op == 1:
        return sequence_random_crop(seq, crop_ratio)
    elif op == 2:
        return sequence_random_mask(seq.copy(), mask_ratio, mask_token_id)
    else:
        return sequence_random_shuffle(seq, shuffle_ratio)
    

# # 随机替换序列
# def sequence_random_replace(seq: np.ndarray, replace_ratio: float = 0.1) -> np.ndarray:
#     seq_len = seq.shape[0]
#     num_replace = int(seq_len * replace_ratio)
#     replace_indices = np.random.choice(seq_len, num_replace, replace=False)
#     for idx in replace_indices:
#         seq[idx] = np.random.randint(1, 10000)  # 假设词表大小为10000，ID范围为1-9999
#     return seq

# # 随机裁剪序列
# def sequence_random_crop(seq: np.ndarray, crop_ratio: float = 0.1) -> np.ndarray:
#     seq_len = seq.shape[0]
#     crop_len = int(seq_len * crop_ratio)
#     if crop_len == 0:
#         return seq
#     start_idx = np.random.randint(0, seq_len - crop_len + 1)
#     cropped_seq = np.delete(seq, np.s_[start_idx:start_idx + crop_len], axis=0)
#     return cropped_seq

# # 随机掩码序列
# def sequence_random_mask(seq: np.ndarray, mask_ratio: float = 0.1, mask_token_id: int = 0) -> np.ndarray:
#     seq_len = seq.shape[0]
#     num_mask = int(seq_len * mask_ratio)
#     mask_indices = np.random.choice(seq_len, num_mask, replace=False)
#     for idx in mask_indices:
#         seq[idx] = mask_token_id
#     return seq

# # 随机打乱序列
# def sequence_random_shuffle(seq: np.ndarray, shuffle_ratio: float = 0.1) -> np.ndarray:
#     seq_len = seq.shape[0]
#     shuffle_len = int(seq_len * shuffle_ratio)
#     if shuffle_len < 2:
#         return seq
#     start_idx = np.random.randint(0, seq_len - shuffle_len + 1)
#     subseq = seq[start_idx:start_idx + shuffle_len]
#     np.random.shuffle(subseq)
#     seq[start_idx:start_idx + shuffle_len] = subseq
#     return seq

# # 对序列进行随机数据增强
# def sequence_evolution(seq: np.ndarray, replace_ratio: float = 0.1, crop_ratio: float = 0.1,
#                           mask_ratio: float = 0.1, shuffle_ratio: float = 0.1,
#                           mask_token_id: int = 0) -> np.ndarray:
#      op = np.random.randint(0, 4)
#      if op == 0:
#           return sequence_random_replace(seq, replace_ratio)
#      elif op == 1:
#           return sequence_random_crop(seq, crop_ratio)
#      elif op == 2:
#           return sequence_random_mask(seq, mask_ratio, mask_token_id)
#      else:
#           return sequence_random_shuffle(seq, shuffle_ratio)