import os
import re
from tqdm import tqdm
import pandas as pd
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple
from collections import OrderedDict
import torch
import re
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from config import blk_label_file, log_sequence_file, npz_file, dataset,log_file,logger,bertTokenizer,bertModel,train_ratio,npz_data_file,log_config,output_dir
from sklearn.decomposition import PCA,IncrementalPCA,KernelPCA
from sklearn.preprocessing import StandardScaler
import umap
from sklearn.random_projection import GaussianRandomProjection
from parse.Drain3 import create_template_miner,parse_HDFS_file,parse_BGL_file,parse_Thunderbird_file





# 加载HDFS标签文件，返回一个字典，键为BlockId，值为标签（0或1）    
def load_label_file(path=blk_label_file)->defaultdict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"标签文件 {path} 不存在，请检查路径是否正确。")
    blk_label_dict = defaultdict() # create a dictionary to store the label of each block
    blk_df = pd.read_csv(path,engine="c",memory_map=True) #读取 CSV 文件并将其内容加载到一个 pandas DataFrame 对象中。
    for _ , row in tqdm(blk_df.iterrows()): #iterrows() 方法返回一个迭代器，用于遍历 DataFrame 的每一行。
        blk_label_dict[row["BlockId"]] = 1 if row["Label"] == "Anomaly" else 0 #将 blk_label_dict 字典中的 BlockId 键对应的值设置为 1 或 0，具体取决于 Label 列的值。
    print(f"加载标签文件 {path} 完成, 共 {len(blk_label_dict)} 个 BlockId 标签.")
    return blk_label_dict





# 划分数据集
def split_dataset(X: list, Y: list, train_ratio: float = 0.1, shuffle: bool = True, seed: int = 1234) -> Tuple[list, list, list, list]:
    """Split X and Y into train/test lists without converting to numpy.

    This works in-place on Python lists and is memory-friendly for large datasets.
    """
    assert len(X) == len(Y), "X and Y must have the same length"
    n = len(X)
    indices = list(range(n))
    if shuffle:
        rnd = __import__('random').Random(seed)
        rnd.shuffle(indices)
    train_size = int(n * train_ratio)
    train_idx = set(indices[:train_size])
    X_train = [X[i] for i in indices[:train_size]]
    X_test = [X[i] for i in indices[train_size:]]
    Y_train = [Y[i] for i in indices[:train_size]]
    Y_test = [Y[i] for i in indices[train_size:]]
    # 统计数据
    try:
        pos_train = int(sum(Y_train))
        pos_test = int(sum(Y_test))
    except Exception:
        pos_train = sum(1 for y in Y_train if y)
        pos_test = sum(1 for y in Y_test if y)
    logger.info(f"划分{dataset}数据集完成, 训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    logger.info(f"训练集中正样本数(异常): {pos_train}, 负样本数(正常): {len(Y_train)-pos_train}")
    logger.info(f"测试集中正样本数(异常): {pos_test}, 负样本数(正常): {len(Y_test)-pos_test}")
    return X_train, X_test, Y_train, Y_test

def split_dataset(npz_file: str=npz_data_file, train_ratio: float = 0.1, shuffle: bool = True, seed: int = 1234) -> Tuple[list, list, list, list]:
    """Split the dataset stored in a NPZ file into training and testing sets."""
    with np.load(npz_file,allow_pickle=True) as data:
        X = data['X']
        Y = data['Y']
    assert len(X) == len(Y), "X and Y must have the same length"
    n = len(X)
    indices = list(range(n))
    if shuffle:
        rnd = __import__('random').Random(seed)
        rnd.shuffle(indices)
    train_size = int(n * train_ratio)
    train_idx = set(indices[:train_size])
    X_train = [X[i] for i in indices[:train_size]]
    X_test = [X[i] for i in indices[train_size:]]
    Y_train = [Y[i] for i in indices[:train_size]]
    Y_test = [Y[i] for i in indices[train_size:]]
    # 统计数据
    try:
        pos_train = int(sum(Y_train))
        pos_test = int(sum(Y_test))
    except Exception:
        pos_train = sum(1 for y in Y_train if y)
        pos_test = sum(1 for y in Y_test if y)
    logger.info(f"划分{dataset}数据集完成, 训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    logger.info(f"训练集中正样本数(异常): {pos_train}, 负样本数(正常): {len(Y_train)-pos_train}")
    logger.info(f"测试集中正样本数(异常): {pos_test}, 负样本数(正常): {len(Y_test)-pos_test}")
    return X_train, X_test, Y_train, Y_test

# 结构化HDFS日志,提取数据
def structure_HDFS_logs(log_file:str,output_dir:str):
# 081109,INFO,4,081109 203519 147 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.14.224,[NUM] [NUM] [NUM] INFO dfs.DataNode$PacketResponder: Received block [ID] of size [NUM] from /[IP],"
# 时间，等级，节点ID，内容

# 081109 203519 145 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_-1608999687919862906 terminating
# 081109 203519 145 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.10.6
# 081109 203519 145 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.19.102
# 081109 203519 147 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-1608999687919862906 terminating
# 081109 203519 147 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.14.224
    try:
        template_miner=create_template_miner(log_config, output_dir)
        times, levels, event_ids, components, contents, templates, timestamps = [], [], [], [], [], [], []
        with open(log_file, 'r', buffering=8192*16) as file:
            lines=file.readlines()
            for line in tqdm(lines, desc=f"结构化{log_file}中"):
                line = line.strip()
                line_parts = line.split()
                if len(line_parts) < 4:
                    continue
                times.append(" ".join(line_parts[:2]))
                levels.append(line_parts[3])
                components.append(line_parts[4])
                # content = ' '.join(line_parts[6:])
                content = line.split(': ', 1)[1].strip()
                contents.append(content)
                log_cluster = template_miner.match(content)
                event_ids.append(log_cluster.cluster_id if log_cluster else -1)
                templates.append(log_cluster.get_template())
                # 081109 203519 147
                timestamp = datetime.strptime(" ".join(line.split()[:2]), '%y%m%d %H%M%S').timestamp()
                timestamps.append(timestamp)
                # print(timestamp)
                # exit()
        # 计算时间间隔
        time_intervals = [0.0] + [timestamps[i] - timestamps[i-1] for i in tqdm(range(1, len(timestamps)), desc="计算时间间隔中")]
        del timestamps  # 释放内存
        # 构建DataFrame（使用字典推导式，减少中间变量）
        structured_log = pd.DataFrame({
            "Time": times,
            "TimeInterval": time_intervals,
            "Level": levels,
            "EventId": event_ids,
            "Component": components,
            "Content": contents,
            "Template": templates,
        })
        
        
        # 优化输出（指定CSV格式参数，减少I/O耗时）
        output_path = os.path.join(output_dir, "structured.csv")
        structured_log.to_csv(
            output_path,
            index=False,
            chunksize=100_000,  # 分块写入大文件
            encoding='utf-8'
        )        
        print(f"结构化日志已保存至: {output_path}")
        
    except Exception as e:
        print(f"解析日志文件时出错: {str(e)}")
        raise

# 结构化BGL日志
def structure_BGL_logs(log_file:str,output_dir:str):
# - 1117869871 2005.06.04 R23-M1-N8-I:J18-U01 2005-06-04-00.24.31.594456 R23-M1-N8-I:J18-U01 RAS APP FATAL ciod: LOGIN chdir(/p/gb2/draeger/benchmark/dat32k_060205) failed: No such file or directory
# APPREAD 1117869872 2005.06.04 R23-M1-N8-I:J18-U11 2005-06-04-00.24.32.398284 R23-M1-N8-I:J18-U11 RAS APP FATAL ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33399
    try:
        template_miner=create_template_miner(log_config, output_dir)
        times, levels, event_ids, components, contents, templates, labels, timestamps = [], [], [], [], [], [], [], []
        with open(log_file, 'r', buffering=8192*16) as file:
            lines=file.readlines()
            for line in tqdm(lines, desc=f"结构化{log_file}中"):
                line = line.strip()
                line_parts = line.split()
                labels.append(0 if line_parts[0] == '-' else 1)
                if len(line_parts) < 4:
                    continue
                times.append(line_parts[4]) # 2005-06-04-00.24.31.594456
                levels.append(line_parts[8]) # 
                components.append(line_parts[7])
                content = line.split(' ', 9)[-1]
                contents.append(content)
                log_cluster = template_miner.match(content)
                event_ids.append(log_cluster.cluster_id if log_cluster else -1)
                templates.append(log_cluster.get_template())
                timestamp = datetime.strptime(line_parts[4], '%Y-%m-%d-%H.%M.%S.%f').timestamp() #2005-06-04-00.24.32.398284
                timestamps.append(timestamp)
                # 处理时间间隔
        time_intervals = [0.0] + [timestamps[i] - timestamps[i-1] for i in tqdm(range(1, len(timestamps)), desc="计算时间间隔中")]
        del timestamps  # 释放内存
        # 构建DataFrame（使用字典推导式，减少中间变量）
        structured_log = pd.DataFrame({
            "Time": times,
            "TimeInterval": time_intervals,
            "Level": levels,
            "EventId": event_ids,
            "Component": components,
            "Content": contents,
            "Template": templates,
            "Labels": labels,
        })
        output_path = os.path.join(output_dir, "structured.csv")
        structured_log.to_csv(
            output_path,
            index=False,
            chunksize=100_000,  # 分块写入大文件
            encoding='utf-8'
        )        
        print(f"结构化日志已保存至: {output_path}")
        
    except Exception as e:
        print(f"解析日志文件时出错: {str(e)}")
        raise
    pass

# 结构化Thunderbird日志
def structure_Thunderbird_logs(log_file:str,output_dir:str):
    # - 1131566461 2005.11.09 en74 Nov 9 12:01:01 en74/en74 crond[3081]: (root) CMD (run-parts /etc/cron.hourly)
    # '<Label> <Timestamp> <Date> <User> <Month> <Day> <Time> <Location> <Component>(\[<PID>\])?: <Content>'
    # 0 1          2          3    4   5 6        7         8            9                        10
    try:
            template_miner=create_template_miner(log_config, output_dir)
            times, event_ids, components, contents, templates, labels, timestamps = [], [], [], [], [], [], []
            with open(log_file, 'r', buffering=8192*16) as file:
                lines=file.readlines()
                for line in tqdm(lines, desc=f"结构化{log_file}中"):
                    # line = line.strip()
                    line_parts = line.split()
                    labels.append(0 if line_parts[0] == '-' else 1)
                    if len(line_parts) < 4:
                        continue
                    times.append(line_parts[2]+" "+line_parts[6]) #2005.11.09 12:01:01
                    # print(times)
                    # exit()
                    components.append(line_parts[8])
                    content = line.split(' ', 9)[-1]
                    # result = line.split(' ', 9)[-1]
                    contents.append(content) # 'warning: unable to look up public/pickup: No such file or directory\n' 'warning: unable to look up public/pickup: No such file or directory\n'
                    log_cluster = template_miner.match(content)
                    event_ids.append(log_cluster.cluster_id if log_cluster else -1)
                    # templates.append(log_cluster.get_template() if log_cluster else "")
                    templates.append(log_cluster.get_template())
                    timestamp = datetime.strptime(line_parts[2]+" "+line_parts[6], '%Y.%m.%d %H:%M:%S').timestamp() #2005.11.09 12:01:01
                    timestamps.append(timestamp)
                    # 处理时间间隔
            time_intervals = [0.0] + [timestamps[i] - timestamps[i-1] for i in tqdm(range(1, len(timestamps)), desc="计算时间间隔中")]
            del timestamps  # 释放内存
            # 构建DataFrame（使用字典推导式，减少中间变量）
            structured_log = pd.DataFrame({
                "Time": times,
                "TimeInterval": time_intervals,
                # "Timestamp": timestamps,
                "EventId": event_ids,
                "Component": components,
                "Content": contents,
                "Template": templates,
                "Label": labels,
            })
            output_path = os.path.join(output_dir, "structured.csv")
            structured_log.to_csv(
                output_path,
                index=False,
                chunksize=100_000,  # 分块写入大文件
                encoding='utf-8'
            )        
            print(f"结构化日志已保存至: {output_path}")
            
    except Exception as e:
        print(f"解析日志文件时出错: {str(e)}")
        raise

# 分组HDFS日志
def group_HDFS_logs(structured_log_file:str, output_dir:str):
    # 加载标签
    blk_label_dict = load_label_file(blk_label_file)
    # 读取结构化日志文件
    structured_log = pd.read_csv(structured_log_file,engine="c",memory_map=True)
    # # 按BlockId分组日志
    # data_dict = defaultdict(list) #preserve insertion order of items
    # for idx, row in tqdm(structured_log.iterrows(),desc="按BlockId分组日志中"):
    #     blkId_list = re.findall(r'(blk_-?\d+)', row['Content'])
    #     blkId_set = set(blkId_list)
    #     for blk_Id in blkId_set:
    #         data_dict[blk_Id].append((row["EventId"], row["Time"], row["Component"], row["Content"]))

    # 向量化替代：先批量提取再 explode（不指定文件路径）
    pattern = r'(blk_-?\d+)'
    df = structured_log.copy()
    df['blkIds'] = df['Content'].str.findall(pattern)
    df_exploded = df.explode('blkIds').dropna(subset=['blkIds'])
    # 可选：去除同一行-同一blkId的重复
    df_exploded = df_exploded.drop_duplicates(subset=['EventId', 'blkIds'])
    # 构建字典
    data_dict = defaultdict(list)
    for _, r in df_exploded.iterrows():
        data_dict[r['blkIds']].append((r['EventId'], r['TimeInterval'], r['Component'], r['Content']))
    print(f"共识别出 {len(data_dict)} 个唯一的 BlockId")
    # 构建分组后的DataFrame
    grouped_data = []
    for blk_id, events in tqdm(data_dict.items(),desc="构建分组DataFrame中"):
        event_ids = [event[0] for event in events]
        times = [event[1] for event in events]
        components = [event[2] for event in events]
        contents = [event[3] for event in events]
        labels = blk_label_dict.get(blk_id, None)  # 获取BlockId对应的标签
        grouped_data.append((blk_id, event_ids, times, components, contents, labels))
    grouped_log_df = pd.DataFrame(
        grouped_data,
        columns=['BlockId', 'EventIds', 'TimeIntervals', 'Components', 'Contents', 'Labels']
    )
    # 保存分组后的日志文件
    output_path = os.path.join(output_dir, "grouped_logs.csv")
    grouped_log_df.to_csv(
        output_path,
        index=False,
        chunksize=100_000,  # 分块写入大文件
        encoding='utf-8'
    )
    print(f"分组日志已保存至: {output_path}")
    pass


def group_BGL_logs(structured_log_file:str, window_size:int, step_size:int, output_dir:str,group_type:str="fixed"):
    # 读取结构化日志文件
    structured_log = pd.read_csv(structured_log_file,engine="c",memory_map=True)
    # 按滑动窗口分组日志
    grouped_data = []
    total_logs = len(structured_log)
    if group_type=="fixed": # 固定的滑动窗口
        logger.info(f"按固定滑动窗口分组日志中,窗口大小: {window_size}, 步长: {step_size}")
        for start_idx in tqdm(range(0, total_logs - window_size + 1, step_size), desc="按滑动窗口分组日志中"):
            window = structured_log.iloc[start_idx:start_idx + window_size]
            event_ids = window['EventId'].tolist()
            times = window['Time'].tolist()
            components = window['Component'].tolist()
            contents = window['Content'].tolist()
            label = 1 if window['Label'].any() else 0  # 窗口内有异常则标记为异常
            grouped_data.append((event_ids, times, components, contents, label))
    elif group_type=="time":
        logger.info(f"按时间窗口分组日志中,单位为s,窗口大小: {window_size}s")
        current_window = []
        current_start_time = None
        for idx, row in tqdm(structured_log.iterrows(), total=total_logs, desc="按时间窗口分组日志中"):
            # 解析时间字符串为时间戳，只需要到s级别
            log_time = int(datetime.strptime(row['Time'], '%Y-%m-%d-%H.%M.%S.%f').timestamp())
            if current_start_time is None:
                current_start_time = log_time
            if log_time - current_start_time <= window_size:
                current_window.append(row)
            else:
                if current_window:
                    window_df = pd.DataFrame(current_window)
                    event_ids = window_df['EventId'].tolist()
                    times = window_df['Time'].tolist()
                    components = window_df['Component'].tolist()
                    contents = window_df['Content'].tolist()
                    label = 1 if window_df['Label'].any() else 0
                    grouped_data.append((event_ids, times, components, contents, label))
                current_window = [row]
                current_start_time = log_time
        # 处理最后一个窗口
        if current_window:
            window_df = pd.DataFrame(current_window)
            event_ids = window_df['EventId'].tolist()
            times = window_df['Time'].tolist()
            components = window_df['Component'].tolist()
            contents = window_df['Content'].tolist()
            label = 1 if window_df['Label'].any() else 0
            grouped_data.append((event_ids, times, components, contents, label))
    
    grouped_log_df = pd.DataFrame(
        grouped_data,
        columns=['EventIds', 'TimeIntervals', 'Components', 'Contents', 'Labels']
    )
    # 保存分组后的日志文件
    output_path = os.path.join(output_dir, "grouped_logs.csv")
    grouped_log_df.to_csv(
        output_path,
        index=False,
        chunksize=100_000,  # 分块写入大文件
        encoding='utf-8'
    )
    print(f"分组日志已保存至: {output_path}")
    pass

def group_Thunderbird_logs(structured_log_file:str, window_size:int, step_size:int, output_dir:str,group_type:str="fixed"):
    structured_log = pd.read_csv(structured_log_file,engine="c",memory_map=True)
    # 按滑动窗口分组日志
    grouped_data = []
    total_logs = len(structured_log)
    if group_type=="fixed": # 固定的滑动窗口
        logger.info(f"按固定滑动窗口分组日志中,窗口大小: {window_size}, 步长: {step_size}")
        for start_idx in tqdm(range(0, total_logs - window_size + 1, step_size), desc="按滑动窗口分组日志中"):
            window = structured_log.iloc[start_idx:start_idx + window_size]
            event_ids = window['EventId'].tolist()
            times = window['Time'].tolist()
            components = window['Component'].tolist()
            contents = window['Content'].tolist()
            label = 1 if window['Label'].any() else 0  # 窗口内有异常则标记为异常
            grouped_data.append((event_ids, times, components, contents, label))
    elif group_type=="time":
        logger.info(f"按时间窗口分组日志中,单位为s,窗口大小: {window_size}s")
        current_window = []
        current_start_time = None
        for idx, row in tqdm(structured_log.iterrows(), total=total_logs, desc="按时间窗口分组日志中"):
            # 解析时间字符串为时间戳
            log_time = datetime.strptime(row['Time'], '%Y.%m.%d %H:%M:%S').timestamp()
            if current_start_time is None:
                current_start_time = log_time
            if log_time - current_start_time <= window_size:
                current_window.append(row)
            else:
                if current_window:
                    window_df = pd.DataFrame(current_window)
                    event_ids = window_df['EventId'].tolist()
                    times = window_df['Time'].tolist()
                    components = window_df['Component'].tolist()
                    contents = window_df['Content'].tolist()
                    label = 1 if window_df['Label'].any() else 0
                    grouped_data.append((event_ids, times, components, contents, label))
                current_window = [row]
                current_start_time = log_time
        # 处理最后一个窗口
        if current_window:
            window_df = pd.DataFrame(current_window)
            event_ids = window_df['EventId'].tolist()
            times = window_df['Time'].tolist()
            components = window_df['Component'].tolist()
            contents = window_df['Content'].tolist()
            label = 1 if window_df['Label'].any() else 0
            grouped_data.append((event_ids, times, components, contents, label))
    else:
        raise ValueError(f"不支持的分组类型: {group_type}")
    
    grouped_log_df = pd.DataFrame(
        grouped_data,
        columns=['EventIds', 'Time', 'Components', 'Contents', 'Labels']
    )
    # 保存分组后的日志文件
    output_path = os.path.join(output_dir, "grouped_logs.csv")
    grouped_log_df.to_csv(
        output_path,
        index=False,
        chunksize=100_000,  # 分块写入大文件
        encoding='utf-8'
    )
    logger.info(f"一共分组得到 {len(grouped_log_df)} 个日志组")
    print(f"分组日志已保存至: {output_path}")

# 统计日志
def log_statistics(log_file:str):
    structured_log = pd.read_csv(log_file, engine="c", memory_map=True)
    total_logs = len(structured_log)
    # unique_event_ids = structured_log['EventId'].nunique()
    logger.info(f"日志文件: {log_file}")
    logger.info(f"总行数: {total_logs}")
    logger.info(f"异常样本数量: {structured_log['Labels'].sum()}")
    logger.info(f"正常样本数量: {structured_log['Labels'].count() - structured_log['Labels'].sum()}")
    # 统计序列的平均长度
    if 'EventIds' in structured_log.columns:
        structured_log['SequenceLength'] = structured_log['EventIds'].apply(lambda x: len(eval(x)) if pd.notna(x) else 0)
        avg_length = structured_log['SequenceLength'].mean()
        logger.info(f"日志序列的平均长度: {avg_length:.2f}")
    pass

def template_count(log_config=log_config, output_dir=output_dir)-> int:
    template_miner=create_template_miner(log_config, output_dir)
    # 获得模板的总ID
    return max(cluster.cluster_id for cluster in template_miner.drain.clusters)



# 输入的是文件路径,输出划分后的DataFrame,同时划分训练集和测试集
def split_data(file: str, train_ratio: float = 0.8,val_ratio: float = 0.01) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    划分CSV数据集为训练集、验证集、测试集，并保存到指定目录。
    
    参数:
        file: CSV文件路径
        train_ratio: 训练集占比（建议0.6-0.8）
        val_ratio: 验证集占比（基于训练集之外的数据，建议0.1-0.2）
        output_dir: 输出目录路径，目录不存在时自动创建
        label_col: 标签列名称（默认"Label"，1为异常，0为正常）
        random_state: 随机种子，保证划分结果可复现
    
    返回:
        训练集、验证集、测试集DataFrame
    """
    data = pd.read_csv(file)
    train_data = data.sample(frac=train_ratio, random_state=42)
    # train_data.to_csv(os.path.join(output_dir, f"train_data_{len(train_data)}.csv"), index=False)
    train_data.to_csv(os.path.join(output_dir, f"train_data.csv"), index=False)
    test_data = data.drop(train_data.index).reset_index(drop=True)
    val_data = test_data.sample(frac=val_ratio, random_state=42)
    # val_data.to_csv(os.path.join(output_dir, f"val_data_{len(val_data)}.csv"), index=False)
    val_data.to_csv(os.path.join(output_dir, f"val_data.csv"), index=False)
    test_data = test_data.drop(val_data.index).reset_index(drop=True)
    test_data.to_csv(os.path.join(output_dir, f"test_data.csv"), index=False)
    # test_data.to_csv(os.path.join(output_dir, f"test_data_{len(test_data)}.csv"), index=False)
    logger.info(f"训练集划分比例: {train_ratio}, 验证集划分比例: {val_ratio} (基于剩余数据), 测试集划分比例: {1 - train_ratio - val_ratio}")
    logger.info(f"划分数据集完成, 训练集大小: {len(train_data)}, 测试集大小: {len(test_data)}, 验证集大小: {len(val_data)}")
    logger.info(f"训练集中正样本数(异常): {train_data['Labels'].sum()}, 负样本数(正常): {len(train_data)-train_data['Labels'].sum()}")
    logger.info(f"测试集中正样本数(异常): {test_data['Labels'].sum()}, 负样本数(正常): {len(test_data)-test_data['Labels'].sum()}")
    logger.info(f"验证集中正样本数(异常): {val_data['Labels'].sum()}, 负样本数(正常): {len(val_data)-val_data['Labels'].sum()}")
    return train_data, test_data

if __name__=="__main__":
    if dataset=="HDFS":
        # parse_HDFS_file(log_file,log_config,output_dir)
        # structure_HDFS_logs(log_file,output_dir)
        # group_HDFS_logs(os.path.join(output_dir,"structured.csv"),output_dir)
        split_data(os.path.join(output_dir,"grouped_logs.csv"), train_ratio=train_ratio)
        # log_statistics(os.path.join(output_dir,"train_data_5751.csv")) #  171 5580
        # log_statistics(os.path.join(output_dir,"test_data_569310.csv")) #  16667 552643
        pass
    elif dataset=="BGL":
        # - 1118342569 2005.06.09 R36-M1-N8-C:J03-U11 2005-06-09-11.42.49.317228 R36-M1-N8-C:J03-U11 RAS KERNEL INFO generating core.8095
        # parse_BGL_file(log_file,log_config,output_dir)
        # structure_BGL_logs(log_file,output_dir)
        # group_BGL_logs(os.path.join(output_dir,"structured.csv"),window_size=20,step_size=20,output_dir=output_dir,group_type="fixed")
        split_data(os.path.join(output_dir,"grouped_logs.csv"), train_ratio=train_ratio)

        # log_statistics(os.path.join(output_dir,"structured.csv")) # 总日志数: 4747963# 异常样本数量: 348460 # 正常样本数量: 4399503
        # log_statistics(os.path.join(output_dir,"train_data.csv")) # 总日志数: 243 异常14 229
        # log_statistics(os.path.join(output_dir,"test_data.csv")) # 总日志数: 23815 异常1614 22201
        # log_statistics(os.path.join(output_dir,"val_data.csv")) # 总日志数: 241 13 228

        pass
    elif dataset=="Thunderbird_20M":
        # - 1131566461 2005.11.09 en74 Nov 9 12:01:01 en74/en74 crond[3081]: (root) CMD (run-parts /etc/cron.hourly)
        # parse_Thunderbird_file(log_file,log_config,output_dir)
        # structure_Thunderbird_logs(log_file,output_dir)
        # group_Thunderbird_logs(os.path.join(output_dir,"structured.csv"),window_size=60,step_size=20,output_dir=output_dir,group_type="time")
        # split_data(os.path.join(output_dir,"grouped_logs.csv"), train_ratio=train_ratio)
        # split_data(os.path.join(output_dir,"test_data.csv"), train_ratio=0.5)
        # log_statistics(os.path.join(output_dir,"structured.csv")) # 总日志数: 20000000 异常样本数量: 758562 正常样本数量: 19241438
        # log_statistics(os.path.join(output_dir,"grouped_logs.csv")) # 总日志数: 59391 异常样本数量: 22166 正常样本数量: 37225
        log_statistics(os.path.join(output_dir,"val_data.csv")) 
        pass
    else:
        raise ValueError(f"不支持的数据集: {dataset}")
    
    
    pass



# test总行数: 58209 异常样本数量: 21726 正常样本数量: 36483 日志序列的平均长度: 337.44
# train 总行数: 594 异常样本数量: 215 正常样本数量: 379 日志序列的平均长度: 313.32
# val 总行数: 588 异常样本数量: 225 正常样本数量: 363 日志序列的平均长度: 292.12