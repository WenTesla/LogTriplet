
import os
import pandas as pd
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.file_persistence import FilePersistence





def create_template_miner(config_path: str, output_dir: str) -> TemplateMiner:
    """
    创建并初始化Drain3模板挖掘器（单例逻辑，避免重复初始化）
    """    
    # 加载配置
    config = TemplateMinerConfig()
    config.load(config_path)
    config.profiling_enabled = False  # 关闭性能分析，提升速度
    
    # 初始化持久化和模板挖掘器
    persistence_path = os.path.join(output_dir, "drain3_state.bin")
    persistence = FilePersistence(persistence_path)
    return TemplateMiner(persistence, config)



# 解析HDFS日志文件，提取模板，只提取日志的内容部分
def parse_HDFS_file(input_path:os.path,config_path:os.path, output_dir:str):
    if not os.path.exists(input_path) or not os.path.exists(config_path):
        raise FileNotFoundError("输入日志文件或配置文件路径不存在，请检查路径是否正确。")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    start_time = datetime.now()
    template_miner = create_template_miner(config_path, output_dir)
    # 读取日志文件
    with open(input_path, 'r') as file:
        lines = file.readlines()
        for line in tqdm(lines,desc=f"开始解析日志模板{input_path}"):
            line = line.strip()
            # 取内容
            result = line.split(': ', 1)[1].strip()
            template_miner.add_log_message(result)
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"日志解析完成，耗时: {duration}")
    template=pd.DataFrame()    
    template['EventId'] = [cluster.cluster_id for cluster in template_miner.drain.clusters]
    template['Template'] = [cluster.get_template() for cluster in template_miner.drain.clusters]
    template['Occurrences'] = [cluster.size for cluster in template_miner.drain.clusters]
    # 按Occurrences降序排序
    template=template.sort_values(by='Occurrences',ascending=False)
    template=template.reset_index(drop=True)
    template.index+=1
    print(template)
    #  写入pd文件
    template.to_csv(os.path.join(output_dir, "templates.csv"),index=False)
    print(f"CSV文件已保存至: {os.path.join(output_dir, 'templates.csv')}")
    



def parse_BGL_file(input_path:os.path,config_path:os.path, output_dir:str):
    if not os.path.exists(input_path) or not os.path.exists(config_path):
        raise FileNotFoundError("输入日志文件或配置文件路径不存在，请检查路径是否正确。")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    start_time = datetime.now()
    template_miner = create_template_miner(config_path, output_dir)
    # 读取日志文件
    with open(input_path, 'r') as file:
        lines = file.readlines()
        for line in tqdm(lines,desc=f"开始解析日志模板{input_path}"):
            # 取内容,取出第九个字段之后的内容
            result = line.split(' ', 9)[-1]
            template_miner.add_log_message(result)
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"日志解析完成，耗时: {duration}")
    template=pd.DataFrame()    
    template['EventId'] = [cluster.cluster_id for cluster in template_miner.drain.clusters]
    template['Template'] = [cluster.get_template() for cluster in template_miner.drain.clusters]
    template['Occurrences'] = [cluster.size for cluster in template_miner.drain.clusters]
    # 按Occurrences降序排序
    template=template.sort_values(by='Occurrences',ascending=False)
    template=template.reset_index(drop=True)
    template.index+=1
    print(template)
    #  写入pd文件
    template.to_csv(os.path.join(output_dir, "templates.csv"),index=False)
    print(f"CSV文件已保存至: {os.path.join(output_dir, 'templates.csv')}")


def parse_Thunderbird_file(input_path:os.path,config_path:os.path, output_dir:str):
    if not os.path.exists(input_path) or not os.path.exists(config_path):
        raise FileNotFoundError(f"输入日志文件{input_path}或配置文件路径:{config_path}不存在，请检查路径是否正确。")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    start_time = datetime.now()
    template_miner = create_template_miner(config_path, output_dir)
    # 读取日志文件
    with open(input_path, 'r') as file:
        lines = file.readlines()
        for line in tqdm(lines,desc=f"开始解析日志模板{input_path}"):
            line = line.strip()
            # 取内容,取出第十个字段之后的内容
            result = line.split(' ', 9)[-1] # 'warning: unable to look up public/pickup: No such file or directory\n'
            template_miner.add_log_message(result)
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"日志解析完成，耗时: {duration}")
    template=pd.DataFrame()    
    template['EventId'] = [cluster.cluster_id for cluster in template_miner.drain.clusters]
    template['Template'] = [cluster.get_template() for cluster in template_miner.drain.clusters]
    template['Occurrences'] = [cluster.size for cluster in template_miner.drain.clusters]
    # 按Occurrences降序排序
    template=template.sort_values(by='Occurrences',ascending=False)
    template=template.reset_index(drop=True)
    template.index+=1
    print(template)
    #  写入pd文件
    template.to_csv(os.path.join(output_dir, "templates.csv"),index=False)
    print(f"CSV文件已保存至: {os.path.join(output_dir, 'templates.csv')}")
