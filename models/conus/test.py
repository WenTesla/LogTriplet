
import torch
from tqdm import tqdm
from typing import Dict
from sklearn.metrics import roc_auc_score

from triplet_dataset import load_triplet_data
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from model import TripletModel as model
from model import test_batch_size,max_seq_len
from config import bertTokenizer, output_dir,model_checkpoints_dir,model_checkpoints_file,get_logger
import pandas as pd
import json 
from parameter import parameters


logger = get_logger("[测试]")

def test(model, dataloader, device, logger=logger):
    """
    测试模型在验证/测试集上的性能，计算准确率、精确率、召回率、F1分数和混淆矩阵
    
    Args:
        model: 待测试的PyTorch模型
        dataloader: 验证/测试集的DataLoader（单样本模式，需包含sequences/sequence_masks/semantics/true_labels）
        device: 计算设备（如torch.device('cuda:0')）
        logger: 日志对象（可选，用于输出详细信息，无则打印到控制台）
    """
    model.eval()  # 切换到评估模式，禁用Dropout等训练特有的层
    # 初始化混淆矩阵和总样本计数器
    TN, TP, FN, FP = 0, 0, 0, 0
    total_samples = 0
    correct_predictions = 0

    # 关闭梯度计算，节省内存并加速推理
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating/Testing"):
            # 1. 数据移到目标设备（确保与模型设备一致）
            batch = _move_to_device(batch, device)
            
            # 2. 模型推理（注意：键名需与DataLoader输出一致，这里用单样本的键）
            # 若模型输入键名不同（如logkeys对应sequences），需确保与模型forward参数匹配
            outputs = model(
                logkeys=batch['sequences'],
                padding_masks=batch['sequence_masks'],
                semantics=batch['semantics']
            )
            
            # 3. 提取预测结果和真实标签
            logits = outputs.get('logits', None)
            # 检查logits是否存在，避免键名错误导致崩溃
            if logits is None:
                raise KeyError("模型输出中未找到'logits'键，请确认模型forward返回正确的字典结构")
            
            # 计算预测类别（二分类：取logits维度1的最大值索引）
            preds = torch.argmax(logits, dim=1)
            true_labels = batch['true_labels']  # 真实标签
            
            # 4. 更新总样本数和正确预测数（计算准确率）
            batch_size = true_labels.size(0)
            total_samples += batch_size
            correct_predictions += (preds == true_labels).sum().item()
            
            # 5. 更新混淆矩阵（需将张量移到CPU再转numpy，避免GPU内存占用）
            preds_np = preds.cpu().numpy()
            true_np = true_labels.cpu().numpy()
            for pred, true in zip(preds_np, true_np):
                if pred == 1 and true == 1: # 异常样本正确识别到
                    TP += 1
                elif pred == 0 and true == 0: # 正常样本正确识别到
                    TN += 1
                elif pred == 1 and true == 0: # 正常样本误识别为异常
                    FP += 1
                elif pred == 0 and true == 1: # 异常样本误识别为正常
                    FN += 1

    # 6. 计算各项评估指标（避免除零错误）
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # 7. 输出结果（优先用logger，无则打印）
    result_msg = (
        f"\n测试集性能结果:\n"
        f"总样本数: {total_samples}, 正确预测数: {correct_predictions}\n"
        f"混淆矩阵 - TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}\n"
        # f"准确率(Accuracy): {accuracy:.4f}\n"
        f"精确率(Precision): {precision:.4f}\n"
        f"召回率(Recall): {recall:.4f}\n"
        f"F1分数: {f1_score:.4f}\n"
    )
    if logger:
        logger.info(result_msg)
    else:
        print(result_msg)

    # 8. 返回指标字典，方便后续保存或进一步分析
    return {
        'total_samples': total_samples,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'confusion_matrix': {'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN}
    }

def save_results(results, output_file):
    """追加结构化数据到JSON数组（兼容多次追加）"""
    # 读取已有数据（若文件存在）
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
            # 如果不是列表，强制转为列表
            if not isinstance(existing_data, list):
                existing_data = [existing_data]
    else:
        existing_data = []
    # 追加新结果
    existing_data.append(results)
    # 写回文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, indent=4)
    print(f"Results saved to {output_file}")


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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # device = 'cpu'
    
    # 加载模型
    # model.load_state_dict(torch.load(model_checkpoints_file, weights_only=True, map_location=device))
    model.load_state_dict(torch.load(os.path.join(model_checkpoints_dir ,"triplet_model.pth"), weights_only=True, map_location=device))
    logger.info(f"Loaded model weights from {os.path.join(model_checkpoints_dir,'triplet_model.pth')}")  
    # logger.debug(f"Model structure:\n{model}")
    model.to(device)
    # 加载测试数据
    test_triplet_data_Loader = load_triplet_data(
        tokenizer=bertTokenizer,
        # data_file=os.path.join(output_dir, "test_data_235024.csv"),
        # data_file=os.path.join(output_dir, "test_data.csv"),
        # data_file=os.path.join(output_dir, "train_data_490050.csv"),
        # data_file=os.path.join(output_dir, "val_data.csv"),
        data_file=os.path.join(output_dir, "test_data_0.5.csv"),
        batch_size=test_batch_size,
        max_seq_len=max_seq_len,
        sup_ratio=1.0,
        noise_ratio=0.0,
        semantic_evo_ratio=0.0,  # 验证时不使用增强
        sequence_evo_ratio=0.0,
        triplet_mode=False  # 验证时使用单样本模式
    )
    results=test(model, test_triplet_data_Loader, device)
    # 取出参数字典
    parameters = parameters.to_dict()
    # 合并参数和结果
    results.update({'parameters': parameters})
    # 保存结果
    save_results(results, os.path.join(output_dir, "test_results.json"))

