import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from models.AutoEncoder.dataset import load_semi_data
from tqdm import tqdm
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import get_logger

logger = get_logger(__name__)
# 模型文件保存路径
MODEL_DIR = os.path.join('models','checkpoints')
model_path = os.path.join(MODEL_DIR,'lstm_ae.pth')

# 定义LSTM自编码器,输入的特征维度为64
train_loader, test_loader = load_semi_data()

# 输入的是75长度的序列，768维特征,压缩到32维,输出也是768维
class LSTM_Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        # 瓶颈层维度为 hidden_dim
        self.decoder = nn.LSTM(hidden_dim, input_dim, num_layers, batch_first=True)
        
    def forward(self, x):
        # 编码
        _, (hidden, cell) = self.encoder(x)
        # 重复最后一个隐藏状态以匹配序列长度
        encoded_seq = hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        # 解码
        decoded, _ = self.decoder(encoded_seq)
        return decoded
    

# 初始化模型
model = LSTM_Autoencoder(input_dim=64, hidden_dim=32, num_layers=2)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)



def train():
    print("开始训练LSTM自编码器...")
    # 3. 训练模型
    num_epochs = 10
    for epoch in range(num_epochs):
        for batch in tqdm(train_loader,desc=f"Epoch {epoch+1}/{num_epochs}"):
            inputs, _ = batch
            inputs = inputs.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
        if (epoch+1) % 5 == 0:
            # 每5个epoch保存一次模型
            torch.save(model.state_dict(), os.path.join(MODEL_DIR,f'lstm_ae_epoch{epoch+1}.pth'))
    # 最后保存模型
    torch.save(model.state_dict(), model_path)
    print(f"模型已保存到 {model_path}")

def evaluate():
    model.load_state_dict(torch.load(model_path,weights_only=True))
    model.eval()
    
    all_train_errors = []  # 存储所有训练样本的重建误差
    all_test_predictions = []
    all_test_labels = []
    
    with torch.no_grad():
        # 计算所有训练数据的重建误差，用于设定阈值
        print("计算训练集重建误差...")
        for batch in tqdm(train_loader, desc="Processing train data"):
            inputs, _ = batch
            inputs = inputs.to(device)
            reconstructions = model(inputs)
            
            # 计算每个样本的重建误差 (batch_size,)
            batch_errors = torch.mean((reconstructions - inputs) ** 2, dim=(1, 2))
            all_train_errors.extend(batch_errors.cpu().numpy())
        
        # 设定阈值
        all_train_errors = np.array(all_train_errors)
        threshold = np.mean(all_train_errors) + 3 * np.std(all_train_errors)
        print(f"设定的异常检测阈值: {threshold:.4f}")
        print(f"训练集误差统计 - 均值: {np.mean(all_train_errors):.4f}, 标准差: {np.std(all_train_errors):.4f}")
        print(f"训练集最小误差: {np.min(all_train_errors):.4f}, 最大误差: {np.max(all_train_errors):.4f}")
        
        # 测试集评估
        print("\n开始测试集评估...")
        TN, FP, FN, TP = 0, 0, 0, 0
        
        for batch in tqdm(test_loader, desc="Processing test data"):
            test_sequences, test_labels = batch
            test_sequences = test_sequences.to(device)
            test_reconstructions = model(test_sequences)
            
            # 计算每个测试样本的重建误差 (batch_size,)
            test_errors = torch.mean((test_reconstructions - test_sequences) ** 2, dim=(1, 2))
            test_errors = test_errors.cpu().numpy()
            
            # 对batch中的每个样本单独判断
            for i in range(len(test_errors)):
                test_error = test_errors[i]
                true_label = test_labels[i].item()  # 0=正常, 1=异常
                
                # 预测：误差大于阈值则为异常(1)，否则为正常(0)
                predicted_label = 1 if test_error > threshold else 0
                
                # 更新混淆矩阵
                if true_label == 1 and predicted_label == 1:
                    TP += 1
                elif true_label == 0 and predicted_label == 0:
                    TN += 1
                elif true_label == 0 and predicted_label == 1:
                    FP += 1
                elif true_label == 1 and predicted_label == 0:
                    FN += 1
                
                # 保存用于后续分析
                all_test_predictions.append(predicted_label)
                all_test_labels.append(true_label)
        
        # 计算评估指标
        total_samples = TP + TN + FP + FN
        logger.info(f"\n=== 评估结果 ===")
        logger.info(f"总测试样本数: {total_samples}")
        logger.info(f"混淆矩阵: TP={TP}, TN={TN}, FP={FP}, FN={FN}")

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (TP + TN) / total_samples if total_samples > 0 else 0
        
        # 计算FPR和FNR
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0
        fnr = FN / (TP + FN) if (TP + FN) > 0 else 0
        
        logger.info(f"准确率 (Accuracy): {accuracy:.4f}")
        logger.info(f"精确率 (Precision): {precision:.4f}")
        logger.info(f"召回率 (Recall): {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        logger.info(f"误报率 (FPR): {fpr:.4f}")
        logger.info(f"漏报率 (FNR): {fnr:.4f}")


def main():
    train()
    evaluate()




if __name__ == "__main__":
    main()



# === 评估结果 ===
# 总测试样本数: 71220
# 混淆矩阵: TP=5434, TN=64037, FP=1010, FN=739
# 准确率 (Accuracy): 0.9754
# 精确率 (Precision): 0.8433
# 召回率 (Recall): 0.8803
# F1-Score: 0.8614
# 误报率 (FPR): 0.0155
# 漏报率 (FNR): 0.1197

# === 预测详情 ===
# 阈值: 0.0251
# 正常样本预测正确的数量: 64037
# 异常样本预测正确的数量: 5434
# 误报数量 (正常被预测为异常): 1010
# 漏报数量 (异常被预测为正常): 739