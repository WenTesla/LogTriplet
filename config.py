import argparse
import torch
import os
import logging
from datetime import datetime
import sys
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModel



    
dataset = "HDFS"  # "HDFS" or "BGL" or "Thunderbird_20M"
input_dir  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Datasets',dataset)) # The input directory of log file
output_dir = os.path.abspath((os.path.join(os.path.dirname(__file__),'output',dataset)))  # The output directory of parsing results
log_file   = os.path.join(input_dir,("{}.log").format(dataset))  # The input log file name
_LOGS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'logs', 'outs'))
log_structured_file = os.path.join(output_dir, dataset+"_structured.csv") #
log_sequence_file = os.path.join(output_dir,dataset+"_sequence.csv") #
log_config = os.path.join(input_dir,("{}.ini").format(dataset))  # The config file of log parser
# 项目的根目录
project_root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# HDFS的标签文件
blk_label_file = os.path.join(input_dir,"preprocessed","anomaly_label.csv")
# 划分的比例
train_ratio=0.01
valid_ratio=0.01 # 验证集比例
# 持久化NUMPY文件
npz_file = os.path.join(output_dir,f"data_{train_ratio}.npz")
npz_data_file = os.path.join(output_dir,f"data.npz")
# device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# 模型保存权重的位置
model_checkpoints_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'models','conus','checkpoints',dataset))
model_checkpoints_file = os.path.join(model_checkpoints_dir, 'triplet_model.pth')
# bert模型的配置
bertTokenizer=BertTokenizer.from_pretrained('./checkouts/bert-base-uncased',local_files_only=True,ImportWarning=True)
bertModel=BertModel.from_pretrained('./checkouts/bert-base-uncased',local_files_only=True)
bertModel.to(device)

# bge_small_en模型的配置
bge_small_en_tokenizer = AutoTokenizer.from_pretrained('./checkouts/bge-small-en-v1.5',local_files_only=True)
bge_small_en_model = AutoModel.from_pretrained('./checkouts/bge-small-en-v1.5',local_files_only=True)
bge_small_en_model.to(device)


def get_logger(name=None, Level=logging.INFO, console_output=True):
    """
    获取配置好的日志器
    :param name: 日志器名称，通常使用 __name__ 传入当前模块名
    :param level: 日志级别，默认INFO
    :param console_output: 是否输出到控制台，True表示同时输出到控制台和文件，False表示只输出到文件
    :return: 配置好的 logger 对象
    DEBUG 级别日志只会写入日志文件，不会显示在命令行。
    INFO、WARNING、ERROR、CRITICAL 会根据console_output参数决定输出目标
    """
    # 如果已有配置好的日志器，直接返回（避免重复配置）
    logger = logging.getLogger(name or __name__)
    if logger.handlers:
        return logger
    
    # 设置日志级别
    logger.setLevel(Level)
    
    # 日志格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    handlers = []
    
    # 1. 控制台处理器（可选）
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        # 控制台只输出INFO及以上级别
        console_handler.setLevel(logging.INFO)
        handlers.append(console_handler)
    
    # 2. 文件处理器（按日期创建日志文件）
    current_date = datetime.now().strftime("%Y-%m-%d")
    file_path = os.path.join(_LOGS_DIR, f"{current_date}.log")
    file_handler = logging.FileHandler(file_path, encoding='utf-8')
    file_handler.setFormatter(formatter)
    # 文件输出所有级别（包括DEBUG）
    file_handler.setLevel(logging.DEBUG)
    handlers.append(file_handler)
    
    # 添加处理器到日志器
    for handler in handlers:
        logger.addHandler(handler)
    
    logger.propagate = False

    return logger


# Module-level logger: other modules can use `from config import logger`
# Create this at import time so log directories and handlers are initialized once.
logger = get_logger()

def load_configs():
    parser = argparse.ArgumentParser(description='Command line interface for LogContrast')

    ''' Base '''
    parser.add_argument('--log_type', type=str, default='HDFS', choices=['HDFS', 'BGL', 'Thunderbird'],
                        help='The type of log dataset ["HDFS", "BGL", "Thunderbird"] (default: HDFS)')
    parser.add_argument('--model_dir', type=str, default='./models/',
                        help='The directory where LogContrast model checkpoints will be loaded or saved (default: "./models/")')
    parser.add_argument('--semantic_model_name', type=str, default='bert', choices=['bert', 'roberta', 'albert'],
                        help='The name of LogContrast semantic model ["bert", "roberta", "albert"] (default: "albert")')
    parser.add_argument('--feat_type', type=str, default='both', choices=['semantics', 'logkey', 'both'],
                        help='Feature type ["semantics", "logkey", "both"] (default: "both")')
    parser.add_argument('--feat_dim', type=int, default=512,
                        help='Feature dimensions of log semantics and logkey (default: 512)')
    parser.add_argument('--vocab_size', type=int, default=120,
                        help='Vocaburary size of different kind of logkeys, recommend 120 for HDFS and 2000 for BGL (default: 2000)')
    parser.add_argument('--max_seq_len', type=int, default=128,
                        help='The maximum of log key sequence length (default: 128)')

    ''' Training '''
    parser.add_argument('--do_train', action='store_true',
                        help='Whether to perform training')
    parser.add_argument('--load_model', action='store_true',
                        help='Whether to load model for training')
    parser.add_argument('--train_batch_size', type=int, default=32,
                        help='Batch size for training (default: 32)')
    parser.add_argument('--train_data_dir', type=str, default='./datasets/HDFS/HDFS_train_10000.csv',
                        help='The directory of training data (default: "./datasets/HDFS/HDFS_train_10000.csv")')
    parser.add_argument('--loss_fct', type=str, default='cl', choices=['ce', 'cl'],
                        help='Loss function used in training stage ["cl", "ce"] (default: "cl")')
    parser.add_argument('--num_epochs', type=int, default=20,
                        help='Number of epochs in training stage (default: 20)')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Initial learning rate for optimizer in training stage (default: 1e-5)')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay for optimizer in training stage (default: 0.01)')
    parser.add_argument('--dropout_p', type=float, default=0.1,
                        help='Dropout rate for feature augmentation in training stage (default: 0.1)')
    parser.add_argument('--best_metric_to_save', type=str, default='f1', choices=['precision', 'recall', 'f1', 'accuracy'],
                        help='Save model based on the metric (default: "f1")')
    parser.add_argument('--lambda_cl', type=float, default=0.1,
                        help='Weight hyperparameter of contrastive loss (default: 0.1)')
    parser.add_argument('--temperature', type=float, default=0.5,
                        help='Temperature hyperparameter of contrastive loss (default: 0.5)')
    parser.add_argument('--sup_ratio', type=float, default=0.2,
                        help='The ratio of supervised learning for training (default: 0.2)')
    parser.add_argument('--noise_ratio', type=float, default=0.0,
                        help='The ratio of noisy label for training (default: 0.0)')

    ''' Testing '''
    parser.add_argument('--do_test', action='store_true',
                        help='Whether to perform testing')
    parser.add_argument('--test_batch_size', type=int, default=32,
                        help='Batch size for testing (default: 32)')
    parser.add_argument('--test_data_dir', type=str, default='./datasets/HDFS/HDFS_test_575061.csv',
                        help='The directory of testing data (default: "./datasets/HDFS/HDFS_test_575061.csv")')
    parser.add_argument('--evo_ratio', type=float, default=0.0,
                        help='The ratio of evolution for testing logs (default: 0.0)')

    ''' Environment '''
    parser.add_argument('--seed', type=int, default=1234,
                        help='Random seed for reproducibility (default: 1234)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='The device for training or testing (default: "cuda" if available else "cpu")')

    args = parser.parse_args()

    return args




def main():
    args = load_configs()
    assert args.do_train or args.do_test, '`do_train` and `do_test` should be at least true for one'
    # 创建模型目录
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir, exist_ok=True)
        print(f"Created model directory: {args.model_dir}")



if __name__ == '__main__':
    main()