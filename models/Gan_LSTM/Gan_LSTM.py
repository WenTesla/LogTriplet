import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report, confusion_matrix
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import get_logger
from models.AutoEncoder.dataset import load_semi_data
from tqdm import tqdm


logger = get_logger(__name__)
# 模型文件保存路径
MODEL_DIR = os.path.join('models','checkpoints')

train_loader, test_loader = load_semi_data()

# 输入的是75长度的序列，768维特征
class Generator(nn.Module):
    def __init__(self, seq_len, feature_dim, hidden_dim=128, latent_dim=50, num_layers=2):
        super(Generator, self).__init__()
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        
        # 编码器
        self.encoder_lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)
        
        # 解码器
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        self.output_layer = nn.Linear(hidden_dim, feature_dim)

    def encode(self, x):
        # x shape: (batch_size, seq_len, feature_dim)
        lstm_out, (hidden, cell) = self.encoder_lstm(x)
        # 取最后一个时间步的输出
        last_hidden = lstm_out[:, -1, :]
        z = self.encoder_fc(last_hidden)
        return z
    
    def decode(self, z):
        # z shape: (batch_size, latent_dim)
        h = self.decoder_fc(z).unsqueeze(1)  # (batch_size, 1, hidden_dim)
        # 重复以匹配序列长度
        h_repeated = h.repeat(1, self.seq_len, 1)  # (batch_size, seq_len, hidden_dim)
        
        lstm_out, _ = self.decoder_lstm(h_repeated)
        reconstructed = self.output_layer(lstm_out)
        return reconstructed
    
    def forward(self, x):
        z = self.encode(x)
        reconstructed = self.decode(z)
        return reconstructed, z
    

class Discriminator(nn.Module):
    def __init__(self, seq_len, feature_dim, hidden_dim=128, num_layers=2, latent_dim=50):
        super(Discriminator, self).__init__()
        
        # 特征提取器
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # 真/假判别分支
        self.real_fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 特征提取分支（用于编码器损失）
        self.feature_fc = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LeakyReLU(0.2)
        )
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, feature_dim)
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]  # (batch_size, hidden_dim)
        
        real_out = self.real_fc(last_hidden)
        feature_out = self.feature_fc(last_hidden)
        
        return real_out, feature_out


# 创建模型
generator = Generator(seq_len=75, feature_dim=768, hidden_dim=128, latent_dim=50, num_layers=2)
discriminator = Discriminator(seq_len=75, feature_dim=768, hidden_dim=128, num_layers=2, latent_dim=50)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator.to(device)
discriminator.to(device)


# 损失函数和优化器
reconstruction_criterion = nn.MSELoss()
bce_criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=0.0001)
optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0001)
lambda_recon = 0.5  # 重建损失权重
lambda_enc = 0.5    # 编码器损失权重

def train():
    num_epochs = 20
    generator_losses = []
    discriminator_losses = []
    reconstruction_losses = []
    
    for epoch in range(num_epochs):
        generator.train()
        discriminator.train()
        epoch_g_loss = 0
        epoch_d_loss = 0
        epoch_recon_loss = 0
        num_batches = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            inputs, _ = batch
            inputs = inputs.to(device)
            batch_size = inputs.size(0)
            
            # 训练判别器
            optimizer_D.zero_grad()
            real_labels = torch.ones((batch_size, 1), device=device)
            fake_labels = torch.zeros((batch_size, 1), device=device)
            
            # 判别真实样本
            real_out, _ = discriminator(inputs)
            d_loss_real = bce_criterion(real_out, real_labels)
            
            # 判别生成样本
            reconstructed, _ = generator(inputs)
            fake_out, _ = discriminator(reconstructed.detach())
            d_loss_fake = bce_criterion(fake_out, fake_labels)
            
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # 训练生成器
            optimizer_G.zero_grad()
            reconstructed, z_fake = generator(inputs)
            fake_out, z_real = discriminator(reconstructed)
            
            # 重建损失
            recon_loss = reconstruction_criterion(reconstructed, inputs)
            # 编码器损失（使生成样本的特征接近真实样本）
            enc_loss = nn.MSELoss()(z_fake, z_real.detach())
            # 欺骗判别器损失
            g_adv_loss = bce_criterion(fake_out, real_labels)
            
            g_loss = lambda_recon * recon_loss + lambda_enc * enc_loss + g_adv_loss
            g_loss.backward()
            optimizer_G.step()
            
            # 记录损失
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            epoch_recon_loss += recon_loss.item()
            num_batches += 1
        
        # 计算平均损失
        avg_g_loss = epoch_g_loss / num_batches
        avg_d_loss = epoch_d_loss / num_batches
        avg_recon_loss = epoch_recon_loss / num_batches
        
        generator_losses.append(avg_g_loss)
        discriminator_losses.append(avg_d_loss)
        reconstruction_losses.append(avg_recon_loss)
        
        print(f"Epoch [{epoch+1}/{num_epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}, Recon Loss: {avg_recon_loss:.4f}")
        
        if (epoch + 1) % 5 == 0:
            # 每5个epoch保存一次模型
            torch.save(generator.state_dict(), os.path.join(MODEL_DIR,f'generator_epoch{epoch+1}.pth'))
            torch.save(discriminator.state_dict(), os.path.join(MODEL_DIR,f'discriminator_epoch{epoch+1}.pth'))
    
    # 保存最终模型
    torch.save(generator.state_dict(), os.path.join(MODEL_DIR,'generator_final.pth'))
    torch.save(discriminator.state_dict(), os.path.join(MODEL_DIR,'discriminator_final.pth'))
    
    # 绘制损失曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(generator_losses)
    plt.title('Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 3, 2)
    plt.plot(discriminator_losses)
    plt.title('Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 3, 3)
    plt.plot(reconstruction_losses)
    plt.title('Reconstruction Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'training_losses.png'))
    plt.close()


def compute_anomaly_scores(generator, data_loader):
    """计算异常分数（基于重建误差）"""
    generator.eval()
    anomaly_scores = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="计算异常分数"):
            inputs, labels = batch
            inputs = inputs.to(device)
            
            # 重建数据
            reconstructed, _ = generator(inputs)
            
            # 计算重建误差作为异常分数
            # 对每个样本计算序列维度的平均MSE
            batch_scores = torch.mean((reconstructed - inputs) ** 2, dim=(1, 2))
            
            anomaly_scores.extend(batch_scores.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(anomaly_scores), np.array(all_labels)


def evaluate():
    """评估模型性能"""
    # 加载模型
    generator.load_state_dict(torch.load(os.path.join(MODEL_DIR,'generator_final.pth')))
    generator.eval()
    
    # 计算训练集的异常分数用于设定阈值
    print("计算训练集异常分数...")
    train_scores, _ = compute_anomaly_scores(generator, train_loader)
    
    # 设定阈值（使用95%分位数）
    threshold = np.percentile(train_scores, 95)
    print(f"异常检测阈值 (95%分位数): {threshold:.4f}")
    print(f"训练集异常分数统计:")
    print(f"  均值: {np.mean(train_scores):.4f}, 标准差: {np.std(train_scores):.4f}")
    print(f"  最小值: {np.min(train_scores):.4f}, 最大值: {np.max(train_scores):.4f}")
    
    # 计算测试集的异常分数
    print("计算测试集异常分数...")
    test_scores, test_labels = compute_anomaly_scores(generator, test_loader)
    
    # 根据阈值进行预测
    predictions = (test_scores > threshold).astype(int)
    
    # 计算评估指标
    TP = np.sum((predictions == 1) & (test_labels == 1))
    TN = np.sum((predictions == 0) & (test_labels == 0))
    FP = np.sum((predictions == 1) & (test_labels == 0))
    FN = np.sum((predictions == 0) & (test_labels == 1))
    
    accuracy = (TP + TN) / len(test_labels)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # 计算AUC
    auc_score = roc_auc_score(test_labels, test_scores)
    
    print(f"\n=== 评估结果 ===")
    print(f"测试集样本数: {len(test_labels)}")
    print(f"正常样本: {np.sum(test_labels == 0)}, 异常样本: {np.sum(test_labels == 1)}")
    print(f"混淆矩阵:")
    print(f"  TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}")
    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"AUC Score: {auc_score:.4f}")
    
    # 绘制ROC曲线
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(test_labels, test_scores)
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    
    # 绘制分数分布
    plt.subplot(1, 2, 2)
    normal_scores = test_scores[test_labels == 0]
    anomaly_scores = test_scores[test_labels == 1]
    
    plt.hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='blue')
    plt.hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red')
    plt.axvline(threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.4f}')
    plt.xlabel('Anomaly Score')
    plt.ylabel('Frequency')
    plt.title('Anomaly Score Distribution')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'evaluation_results.png'))
    plt.close()
    
    # 保存评估结果
    results = {
        'threshold': threshold,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_score': auc_score,
        'confusion_matrix': {'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN},
        'test_scores': test_scores,
        'test_labels': test_labels
    }
    
    # 打印分类报告
    print(f"\n分类报告:")
    print(classification_report(test_labels, predictions, target_names=['Normal', 'Anomaly']))
    
    return results


def visualize_reconstruction(generator, test_loader, num_samples=5):
    """可视化重建结果"""
    generator.eval()
    
    with torch.no_grad():
        for batch in test_loader:
            inputs, labels = batch
            inputs = inputs.to(device)
            
            # 重建数据
            reconstructed, _ = generator(inputs)
            
            # 选择前几个样本进行可视化
            for i in range(min(num_samples, inputs.size(0))):
                plt.figure(figsize=(12, 4))
                
                # 原始序列（取前10个特征进行可视化）
                plt.subplot(1, 2, 1)
                original_seq = inputs[i, :, :10].cpu().numpy()
                plt.plot(original_seq)
                plt.title(f'Original Sequence (Label: {labels[i].item()})')
                plt.xlabel('Time Step')
                plt.ylabel('Feature Value')
                
                # 重建序列
                plt.subplot(1, 2, 2)
                reconstructed_seq = reconstructed[i, :, :10].cpu().numpy()
                plt.plot(reconstructed_seq)
                plt.title('Reconstructed Sequence')
                plt.xlabel('Time Step')
                plt.ylabel('Feature Value')
                
                plt.tight_layout()
                plt.savefig(os.path.join(MODEL_DIR, f'reconstruction_sample_{i}.png'))
                plt.close()
            
            break  # 只可视化第一个batch


def main():
    # 训练模型
    train()
    
    # 评估模型
    results = evaluate()
    
    # 可视化重建结果
    visualize_reconstruction(generator, test_loader)
    
    logger.info("训练和评估完成！")


if __name__ == "__main__":
    main()

#     Traceback (most recent call last):
#   File "f:/Log/LogConus/pre_process.py", line 292, in <module>
#     process_HDFS_logs(log_file, no_word_piece=0)
#   File "f:/Log/LogConus/pre_process.py", line 186, in process_HDFS_logs
#     np.savez_compressed(npz_file, train_x=X_train, train_y=Y_train, test_x=X_test, test_y=Y_test)
#   File "<__array_function__ internals>", line 200, in savez_compressed
#   File "F:\Miniconda3\envs\log\lib\site-packages\numpy\lib\npyio.py", line 686, in savez_compressed
#     _savez(file, args, kwds, True)
#   File "F:\Miniconda3\envs\log\lib\site-packages\numpy\lib\npyio.py", line 716, in _savez
#     val = np.asanyarray(val)
# ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was (57506,) + inhomogeneous part.