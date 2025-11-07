import os
import yaml


class Parameters:
    def __init__(self):
        # 模型的参数
        self.train_batch_size = 256
        self.test_batch_size = 256
        self.max_seq_len = 200 # Thunderbird数据集较长
        self.learning_rate = 1e-4
        self.weight_decay = 1e-5
        # 超参数
        self.vocab_size = 50 # BGL:500, HDFS:50, Thunderbird:1500
        self.feat_dim = 256
        self.sup_ratio = 0.9
        self.noise_ratio = 0.0
        self.semantic_evo_ratio = 0.0
        self.sequence_evo_ratio = 0.0
        self.num_epochs = 40
        self.fusion_method = 'concat'  # 'concat' or 'weighted_sum' or 'attention'
        # 损失函数的超参数 --todo 
        self.lambda_triplet = 0.9 # 1
        self.margin = 1.0
        self.temperature = 0.5
        # 数据集相关路径
        # self.dataset = "HDFS"  # 'HDFS', 'BGL', 'Thunderbird'
        # self.output_dir = os.path.abspath((os.path.join(os.path.dirname(__file__),'output',dataset)))
        # self.model_dir = os.path.abspath((os.path.join(os.path.dirname(__file__),'models','conus')))
        # self.model_checkpoints_dir = os.path.join(self.model_dir, 'checkpoints')
        # self.train_data_path = os.path.join(self.output_dir,"train.csv")
        # self.test_data_path = os.path.join(self.output_dir,"test.csv")

    
    def save_to_yaml(self, file_path):
        """保存参数到YAML文件"""
        config_dict = {key: value for key, value in self.__dict__.items() 
                      if not key.startswith('_')}
        
        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        return config_dict
    
    # 返回参数
    def to_dict(self):
        """将参数转换为字典"""
        return {key: value for key, value in self.__dict__.items() 
                if not key.startswith('_')}
    
parameters = Parameters()

if __name__ == "__main__":
    params = Parameters(dataset='HDFS')
    yaml_path = os.path.join(params.output_dir, 'config.yaml')
    params.save_to_yaml(yaml_path)
    print(f"Configuration saved to {yaml_path}")
