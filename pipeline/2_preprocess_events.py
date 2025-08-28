
import os
import glob
import json
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
from datetime import datetime
import zipfile
import io
import requests
import random
import pandas as pd
from tqdm import tqdm

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 常量定义
RAW_DATA_DIR = Path("/root/pipeline/data/raw")
PROCESSED_DATA_DIR = Path("/root/pipeline/data/processed")
CAMEO_CODES_FILE = Path("/root/pipeline/data/processed/cameo_codes.json")

# 根据GDELT文档：http://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf
GDELT_COLUMNS = [
    'GLOBALEVENTID', 'SQLDATE', 'MonthYear', 'Year', 'FractionDate',
    'Actor1Code', 'Actor1Name', 'Actor1CountryCode', 'Actor1KnownGroupCode',
    'Actor1EthnicCode', 'Actor1Religion1Code', 'Actor1Religion2Code',
    'Actor1Type1Code', 'Actor1Type2Code', 'Actor1Type3Code',
    'Actor2Code', 'Actor2Name', 'Actor2CountryCode', 'Actor2KnownGroupCode',
    'Actor2EthnicCode', 'Actor2Religion1Code', 'Actor2Religion2Code',
    'Actor2Type1Code', 'Actor2Type2Code', 'Actor2Type3Code',
    'IsRootEvent', 'EventCode', 'EventBaseCode', 'EventRootCode',
    'QuadClass', 'GoldsteinScale', 'NumMentions', 'NumSources', 'NumArticles',
    'AvgTone', 'Actor1Geo_Type', 'Actor1Geo_FullName', 'Actor1Geo_CountryCode',
    'Actor1Geo_ADM1Code', 'Actor1Geo_ADM2Code', 'Actor1Geo_Lat', 'Actor1Geo_Long',
    'Actor1Geo_FeatureID', 'Actor2Geo_Type', 'Actor2Geo_FullName',
    'Actor2Geo_CountryCode', 'Actor2Geo_ADM1Code', 'Actor2Geo_ADM2Code',
    'Actor2Geo_Lat', 'Actor2Geo_Long', 'Actor2Geo_FeatureID', 'ActionGeo_Type',
    'ActionGeo_FullName', 'ActionGeo_CountryCode', 'ActionGeo_ADM1Code',
    'ActionGeo_ADM2Code', 'ActionGeo_Lat', 'ActionGeo_Long', 'ActionGeo_FeatureID',
    'DATEADDED', 'SOURCEURL'
]

# CAMEO事件代码及其含义的映射
CAMEO_EVENT_CODES = {
    # 这里只列出根事件代码，完整版可以从GDELT文档中获取
    "01": "Make public statement",
    "02": "Appeal",
    "03": "Express intent to cooperate",
    "04": "Consult",
    "05": "Engage in diplomatic cooperation",
    "06": "Engage in material cooperation",
    "07": "Provide aid",
    "08": "Yield",
    "09": "Investigate",
    "10": "Demand",
    "11": "Disapprove",
    "12": "Reject",
    "13": "Threaten",
    "14": "Protest",
    "15": "Exhibit military posture",
    "16": "Reduce relations",
    "17": "Coerce",
    "18": "Assault",
    "19": "Fight",
    "20": "Use unconventional mass violence"
}

# QuadClass代码映射
QUAD_CLASS = {
    1: "Verbal Cooperation",
    2: "Material Cooperation",
    3: "Verbal Conflict",
    4: "Material Conflict"
}

def ensure_dir(directory):
    #确保目录存在，不存在则创建
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def save_cameo_codes():
    """保存CAMEO事件代码到JSON文件，供后续使用"""
    ensure_dir(PROCESSED_DATA_DIR)
    
    with open(CAMEO_CODES_FILE, 'w', encoding='utf-8') as f:
        json.dump(CAMEO_EVENT_CODES, f, ensure_ascii=False, indent=2)
    
    logger.info(f"CAMEO事件代码已保存到: {CAMEO_CODES_FILE}")

def read_gdelt_zip_files():
    """直接从ZIP文件读取GDELT事件数据并合并为一个DataFrame"""
    zip_files = glob.glob(str(RAW_DATA_DIR / "*.export.CSV.zip"))
    
    if not zip_files:
        logger.error(f"在{RAW_DATA_DIR}目录下未找到任何GDELT事件ZIP文件")
        return None
    
    logger.info(f"找到{len(zip_files)}个GDELT事件ZIP文件")
    
    # 读取并合并所有ZIP文件中的CSV数据
    all_data = []
    for zip_file in tqdm(zip_files, desc="读取GDELT ZIP文件"):
        try:
            with zipfile.ZipFile(zip_file, 'r') as z:
                # ZIP文件中通常只有一个CSV文件
                for filename in z.namelist():
                    if filename.endswith('.CSV') or filename.endswith('.csv'):
                        # 直接从ZIP文件中读取CSV数据
                        with z.open(filename) as f:
                            # 使用io.TextIOWrapper处理编码
                            text_io = io.TextIOWrapper(f, encoding='utf-8', errors='replace')
                            df = pd.read_csv(text_io, sep='\t', header=None, names=GDELT_COLUMNS, dtype=str)
                            all_data.append(df)
        except Exception as e:
            logger.error(f"读取ZIP文件失败: {zip_file}, 错误: {e}")
    
    if not all_data:
        logger.error("没有成功读取任何GDELT事件数据")
        return None
    
    # 合并所有数据
    combined_df = pd.concat(all_data, ignore_index=True)
    logger.info(f"成功读取并合并GDELT事件数据，共{len(combined_df)}条记录")
    
    return combined_df

def clean_data(df):
    logger.info("开始清洗GDELT事件数据...")
    
    # 转换数据类型
    numeric_cols = ['GLOBALEVENTID', 'Year', 'IsRootEvent', 'GoldsteinScale', 
                    'NumMentions', 'NumSources', 'NumArticles', 'AvgTone',
                    'Actor1Geo_Lat', 'Actor1Geo_Long', 'Actor2Geo_Lat', 'Actor2Geo_Long',
                    'ActionGeo_Lat', 'ActionGeo_Long']
    
    # 安全转换数值列，处理可能的空值或无效值
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 转换日期列
    date_cols = ['SQLDATE', 'DATEADDED']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format='%Y%m%d', errors='coerce')
    
    # 过滤掉缺少关键信息的记录
    clean_df = df.dropna(subset=['GLOBALEVENTID', 'EventCode', 'Actor1Name', 'Actor2Name'])
    
    # 添加可读的事件类型描述
    clean_df['EventRootCodeDesc'] = clean_df['EventRootCode'].apply(
        lambda x: CAMEO_EVENT_CODES.get(x, "Unknown event") if pd.notnull(x) else "Unknown"
    )
    
    clean_df['QuadClassDesc'] = clean_df['QuadClass'].apply(
        lambda x: QUAD_CLASS.get(int(float(x)), "Unknown") if pd.notnull(x) and x != '' else "Unknown"
    )
    
    logger.info(f"数据清洗完成，保留{len(clean_df)}条有效记录")
    return clean_df
"""
def generate_event_documents(df):
    #生成结构化事件文档
    logger.info("开始生成结构化事件文档...")
    
    events = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="生成事件文档"):
        try:
            # 构建事件文档
            event = {
                "event_id": str(row['GLOBALEVENTID']),
                "date": row['SQLDATE'].strftime('%Y-%m-%d') if pd.notnull(row['SQLDATE']) else None,
                "actor1": {
                    "name": row['Actor1Name'],
                    "country_code": row['Actor1CountryCode'],
                    "geo": {
                        "full_name": row['Actor1Geo_FullName'],
                        "country_code": row['Actor1Geo_CountryCode'],
                        "latitude": float(row['Actor1Geo_Lat']) if pd.notnull(row['Actor1Geo_Lat']) else None,
                        "longitude": float(row['Actor1Geo_Long']) if pd.notnull(row['Actor1Geo_Long']) else None
                    }
                },
                "actor2": {
                    "name": row['Actor2Name'],
                    "country_code": row['Actor2CountryCode'],
                    "geo": {
                        "full_name": row['Actor2Geo_FullName'],
                        "country_code": row['Actor2Geo_CountryCode'],
                        "latitude": float(row['Actor2Geo_Lat']) if pd.notnull(row['Actor2Geo_Lat']) else None,
                        "longitude": float(row['Actor2Geo_Long']) if pd.notnull(row['Actor2Geo_Long']) else None
                    }
                },
                "action": {
                    "code": row['EventCode'],
                    "base_code": row['EventBaseCode'],
                    "root_code": row['EventRootCode'],
                    "root_desc": row['EventRootCodeDesc'],
                    "quad_class": int(float(row['QuadClass'])) if pd.notnull(row['QuadClass']) and row['QuadClass'] != '' else None,
                    "quad_class_desc": row['QuadClassDesc'],
                    "goldstein_scale": float(row['GoldsteinScale']) if pd.notnull(row['GoldsteinScale']) else None,
                    "geo": {
                        "full_name": row['ActionGeo_FullName'],
                        "country_code": row['ActionGeo_CountryCode'],
                        "latitude": float(row['ActionGeo_Lat']) if pd.notnull(row['ActionGeo_Lat']) else None,
                        "longitude": float(row['ActionGeo_Long']) if pd.notnull(row['ActionGeo_Long']) else None
                    }
                },
                "metrics": {
                    "mentions": int(row['NumMentions']) if pd.notnull(row['NumMentions']) else None,
                    "sources": int(row['NumSources']) if pd.notnull(row['NumSources']) else None,
                    "articles": int(row['NumArticles']) if pd.notnull(row['NumArticles']) else None,
                    "tone": float(row['AvgTone']) if pd.notnull(row['AvgTone']) else None
                },
                "source_url": row['SOURCEURL']
            }
            
            # 生成事件描述文本
            event["description"] = generate_event_description(event)
            
            events.append(event)
        except Exception as e:
            logger.error(f"生成事件文档失败，事件ID: {row.get('GLOBALEVENTID', 'Unknown')}, 错误: {e}")
    
    logger.info(f"成功生成{len(events)}个结构化事件文档")
    return events

def generate_event_description(event):
    #根据事件信息生成自然语言描述
    try:
        # 构建时间信息
        date_str = f"On {event['date']}, " if event['date'] else ""
        
        # 构建参与者信息
        actor1_name = event['actor1']['name']
        actor1_location = ""
        if event['actor1']['geo']['full_name']:
            actor1_location = f" from {event['actor1']['geo']['full_name']}"
            
        actor2_name = event['actor2']['name']
        actor2_location = ""
        if event['actor2']['geo']['full_name']:
            actor2_location = f" from {event['actor2']['geo']['full_name']}"
            
        # 构建事件信息
        action_desc = event['action']['root_desc'].lower()
        
        # 构建地点信息
        location = ""
        if event['action']['geo']['full_name']:
            location = f" in {event['action']['geo']['full_name']}"
            
        # 构建情感基调信息
        tone = ""
        if event['metrics']['tone'] is not None:
            if event['metrics']['tone'] > 5:
                tone = " The event was reported with a positive tone."
            elif event['metrics']['tone'] < -5:
                tone = " The event was reported with a negative tone."
        
        # 组合完整描述
        description = f"{date_str}{actor1_name}{actor1_location} {action_desc} towards {actor2_name}{actor2_location}{location}.{tone}"
        
        # 添加媒体报道信息
        if event['metrics']['articles'] and event['metrics']['articles'] > 1:
            description += f" This event was mentioned in {event['metrics']['articles']} news articles."
        
        return description
    except Exception as e:
        logger.error(f"生成事件描述失败，错误: {e}")
        return "No description available."
"""
"""
def fetch_article_summary(url):
    #根据source_url从网页提取新闻文章摘要
    try:
        # 请求新闻网页
        response = requests.get(url, timeout=10)
        
        # 如果请求成功
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 假设文章内容在 <article> 标签内，可以根据网页的实际结构调整
            article_content = soup.find('article')
            if not article_content:
                # 如果找不到<article>标签，尝试寻找其他可能的内容标签
                article_content = soup.find('div', {'class': 'content'})
            
            if article_content:
                # 提取文本并简单截取前300个字符作为摘要
                summary = article_content.get_text(strip=True)[:300]  # 可根据需要调整字符数
                return summary
            else:
                logger.warning(f"未能在文章中找到内容: {url}")
                return "No content found."
        else:
            logger.error(f"请求失败，状态码: {response.status_code}，URL: {url}")
            return "Failed to fetch article."
    except Exception as e:
        logger.error(f"获取新闻文章失败，URL: {url}, 错误: {e}")
        return "Failed to fetch article."
"""
def generate_event_description(row, cameo_event_codes, quad_class_mapping):
    actor1 = row['Actor1Name'] or "an unknown actor"
    actor2 = row['Actor2Name'] or "another actor"
    action_code = str(row['EventRootCode']).zfill(2)
    action_desc = cameo_event_codes.get(action_code, row.get('EventRootCodeDesc', 'an unspecified action'))
    location = row['ActionGeo_FullName'] or row['ActionGeo_CountryCode'] or "an unspecified location"
    date = row['SQLDATE'].strftime('%Y-%m-%d') if pd.notnull(row['SQLDATE']) else "an unknown date"
    quad_class = int(float(row['QuadClass'])) if pd.notnull(row['QuadClass']) else None

    templates = [
        f"On {date}, {actor1} and {actor2} were involved in an event categorized as '{action_desc}' in {location}.",
        f"{actor1} and {actor2} engage in '{action_desc}' event in {location} on {date}.",
        f"A '{action_desc}' event involving {actor1} and {actor2} took place in {location} on {date}."
    ]

    if quad_class in [1, 2]:
        templates.append(f"As part of ongoing cooperation, {actor1} and {actor2} conducted a '{action_desc}' activity in {location} on {date}.")
    elif quad_class in [3, 4]:
        templates.append(f"Tensions rose as {actor1} and {actor2} were involved in a '{action_desc}' confrontation in {location} on {date}.")

    return random.choice(templates)

def generate_event_documents(df):
    #生成结构化事件文档
    logger.info("开始生成结构化事件文档...")
    
    events = []
    
    # 使用tqdm来显示进度条
    for _, row in tqdm(df.iterrows(), total=len(df), desc="生成事件文档"):
        try:
            # 获取事件的结构化信息
            event = {
                "event_id": str(row['GLOBALEVENTID']),  # 确保event_id为字符串类型
                "date": row['SQLDATE'].strftime('%Y-%m-%d') if pd.notnull(row['SQLDATE']) else None,
                "actor1": {
                    "name": row['Actor1Name'],
                    "country_code": row['Actor1CountryCode'],
                    "geo": {
                        "full_name": row['Actor1Geo_FullName'],
                        "country_code": row['Actor1Geo_CountryCode'],
                        "latitude": float(row['Actor1Geo_Lat']) if pd.notnull(row['Actor1Geo_Lat']) else None,
                        "longitude": float(row['Actor1Geo_Long']) if pd.notnull(row['Actor1Geo_Long']) else None
                    }
                },
                "actor2": {
                    "name": row['Actor2Name'],
                    "country_code": row['Actor2CountryCode'],
                    "geo": {
                        "full_name": row['Actor2Geo_FullName'],
                        "country_code": row['Actor2Geo_CountryCode'],
                        "latitude": float(row['Actor2Geo_Lat']) if pd.notnull(row['Actor2Geo_Lat']) else None,
                        "longitude": float(row['Actor2Geo_Long']) if pd.notnull(row['Actor2Geo_Long']) else None
                    }
                },
                "action": {
                    "code": row['EventCode'],
                    "base_code": row['EventBaseCode'],
                    "root_code": row['EventRootCode'],
                    "root_desc": row['EventRootCodeDesc'],
                    "quad_class": int(float(row['QuadClass'])) if pd.notnull(row['QuadClass']) and row['QuadClass'] != '' else None,
                    "quad_class_desc": row['QuadClassDesc'],
                    "goldstein_scale": float(row['GoldsteinScale']) if pd.notnull(row['GoldsteinScale']) else None,
                    "geo": {
                        "full_name": row['ActionGeo_FullName'],
                        "country_code": row['ActionGeo_CountryCode'],
                        "latitude": float(row['ActionGeo_Lat']) if pd.notnull(row['ActionGeo_Lat']) else None,
                        "longitude": float(row['ActionGeo_Long']) if pd.notnull(row['ActionGeo_Long']) else None
                    }
                },
                "metrics": {
                    "mentions": int(row['NumMentions']) if pd.notnull(row['NumMentions']) else None,
                    "sources": int(row['NumSources']) if pd.notnull(row['NumSources']) else None,
                    "articles": int(row['NumArticles']) if pd.notnull(row['NumArticles']) else None,
                    "tone": float(row['AvgTone']) if pd.notnull(row['AvgTone']) else None
                },
                "source_url": row['SOURCEURL']
            }
            
            event["description"] = generate_event_description(row, CAMEO_EVENT_CODES, QUAD_CLASS)

            events.append(event)
        
        except Exception as e:
            logger.error(f"生成事件文档失败，事件ID: {row.get('GLOBALEVENTID', 'Unknown')}, 错误: {e}")
    
    logger.info(f"成功生成{len(events)}个结构化事件文档")
    return events

def save_event_documents(events):
    ensure_dir(PROCESSED_DATA_DIR)
    
    output_file = PROCESSED_DATA_DIR / "event_documents_new.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(events, f, ensure_ascii=False, indent=2)
    
    logger.info(f"结构化事件文档已保存到: {output_file}")

def main():
    ensure_dir(PROCESSED_DATA_DIR)
    
    # 保存CAMEO事件代码
    save_cameo_codes()
    
    # 读取GDELT文件
    df = read_gdelt_zip_files()
    if df is None:
        return
    
    # 清洗数据
    clean_df = clean_data(df)
    
    # 生成事件文档
    events = generate_event_documents(clean_df)
    
    # 保存事件文档
    save_event_documents(events)
    
    # 保存清洗后的DataFrame以备后用
    clean_df.to_parquet(PROCESSED_DATA_DIR / "clean_events.parquet", index=False)
    logger.info(f"清洗后的事件数据已保存到: {PROCESSED_DATA_DIR / 'clean_events.parquet'}")
    
    logger.info("GDELT事件数据预处理完成")

if __name__ == "__main__":
    main()