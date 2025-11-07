from sklearn.manifold import TSNE
from umap import UMAP  # 需要安装：pip install umap-learn
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from model import TripletModel as model
from triplet_dataset import load_triplet_data

from typing import Dict
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from model import TripletModel as model
from model import test_batch_size,max_seq_len
from config import bertTokenizer, output_dir,model_checkpoints_dir,model_checkpoints_file,get_logger,device,bertModel
from tqdm import tqdm
model.load_state_dict(torch.load(os.path.join(model_checkpoints_dir ,"triplet_model.pth"), weights_only=True, map_location=device))
# logger.info(f"Loaded model weights from {os.path.join(model_checkpoints_dir,'triplet_model.pth')}")

# tsne = TSNE(n_components=2, perplexity=30, random_state=42)
# features_tsne = tsne.fit_transform(features)  # [N, 2]

def get_features(model, dataloader, device):
    """
    获取模型在验证/测试集上的特征表示

    Args:
        model: 待测试的PyTorch模型
        dataloader: 验证/测试集的DataLoader（单样本模式，需包含sequences/sequence_masks/semantics/true_labels）
        device: 计算设备（如torch.device('cuda:0')）
        logger: 日志对象（可选，用于输出详细信息，无则打印到控制台）
    """
    model.eval()  # 切换到评估模式，禁用Dropout等训练特有的层
    features_list = []
    labels_list = []
    # 关闭梯度计算，节省内存并加速推理
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="开始获取特征"):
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
            anchor_features = outputs.get('anchor_features', None)
            # 检查anchor_features是否存在，避免键名错误导致崩溃
            if anchor_features is None:
                raise KeyError("模型输出中未找到'anchor_features'键，请确认模型forward返回正确的字典结构")
            features_list.append(anchor_features.cpu())
            labels_list.append(batch['true_labels'].cpu())

    return features_list, labels_list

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

# def get_raw_features(dataloader, device):
#     features_list = []
#     labels_list = []
#     with torch.no_grad():
#         for batch in tqdm(dataloader, desc="开始获取原始特征"):
#             batch = _move_to_device(batch, device)
#             # 直接使用输入的logkeys作为特征
#             logkeys = batch['sequences']
#             # padding_masks = batch['sequence_masks']
#             semantics = batch['semantics']
#             # 融合语义特征和日志特征（这里简单拼接）
#             fused_features = torch.cat((logkeys, semantics), dim=1)
#             features_list.append(fused_features.cpu())
#             labels_list.append(batch['true_labels'].cpu())
#     return features_list, labels_list

if __name__ == "__main__":
    test_triplet_data_Loader = load_triplet_data(
        tokenizer=bertTokenizer,
        data_file=os.path.join(output_dir,"val_data.csv"),
        # data_file=os.path.join(output_dir,"train_data_5751.csv"),
        # data_file=os.path.join(output_dir,"test_data_235024.csv"),
        # data_file=os.path.join(output_dir,"test_data_235024.csv"),
        batch_size=test_batch_size,
        max_seq_len=max_seq_len,
        triplet_mode=False  # 验证时使用单样本模式
    )
    features_list, labels_list = get_features(model, test_triplet_data_Loader, device)
    # features_list, labels_list = get_raw_features(test_triplet_data_Loader, device)
    features = torch.cat(features_list, dim=0).numpy()  # [N, D]
    labels = torch.cat(labels_list, dim=0).numpy()      # [N]

    # 使用t-SNE降维
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    features_2d = tsne.fit_transform(features)  # [N, 2]

    # 可视化,其中标签为0表示正常，1表示异常,不同颜色表示不同类别
    plt.figure(figsize=(10, 8))
    palette = sns.color_palette("hsv", len(set(labels)))
    sns.scatterplot(x=features_2d[:, 0], y=features_2d[:, 1], hue=labels, palette=palette, legend='full', alpha=0.7)
    plt.title("t-SNE Visualization of Log Features")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend(title='Classes (0: normal, 1: anomaly)', loc='best')
    plt.grid(True)
    # 生成
    plt.savefig(os.path.join(output_dir, "tsne_log_features.png"))
    # plt.savefig(os.path.join(output_dir, "tsne_log_features3.png"),dpi=300)
    # 保存图为svg格式，即矢量图格式
    plt.savefig(os.path.join(output_dir,"tsne_log_features.svg"), dpi=300, format="svg")
    plt.show()


