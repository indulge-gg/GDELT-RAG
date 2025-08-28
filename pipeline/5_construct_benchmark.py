#python /root/pipeline/scripts/5_construct_benchmark.py

import json
import os
import pickle
import faiss
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 常量定义
PROCESSED_DATA_DIR = Path("/root/pipeline/data/processed")
EVENT_DOCUMENTS_FILE = PROCESSED_DATA_DIR / "event_documents_new.json"
QA_PAIRS_FILE = PROCESSED_DATA_DIR / "qa_pairs_2.json"
INDEX_FILE = PROCESSED_DATA_DIR / "event_index_bgem3.faiss"
DOCUMENT_IDS_FILE = PROCESSED_DATA_DIR / "document_ids_bgem3.pkl"
BENCHMARK_FILE = Path("/root/pipeline/data/benchmark.json")

# 检索参数
TOP_K = 5  # 检索前K个相关文档
LOCAL_MODEL_PATH = "/root/pipeline/models/bge-m3"  # 本地模型路径
EMBEDDING_MODEL = "bge-m3"  # 与构建索引时使用的模型相同

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def load_data():
    #加载数据：事件文档、问答对、索引和文档ID
    try:
        # 加载事件文档
        with open(EVENT_DOCUMENTS_FILE, 'r', encoding='utf-8') as f:
            events = json.load(f)
        logger.info(f"成功加载{len(events)}个事件文档")
        
        # 创建事件ID到事件的映射
        event_map = {event["event_id"]: event for event in events}
        
        # 加载问答对
        with open(QA_PAIRS_FILE, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)
        logger.info(f"成功加载{len(qa_pairs)}个问答对")
        
        # 加载FAISS索引
        index = faiss.read_index(str(INDEX_FILE))
        logger.info(f"成功加载FAISS索引，包含{index.ntotal}个向量")
        
        # 加载文档ID映射
        with open(DOCUMENT_IDS_FILE, 'rb') as f:
            document_ids = pickle.load(f)
        logger.info(f"成功加载{len(document_ids)}个文档ID映射")
        
        return events, event_map, qa_pairs, index, document_ids
    except Exception as e:
        logger.error(f"加载数据失败，错误: {e}")
        return None, None, None, None, None

def initialize_embedding_model():
    #初始化嵌入模型（尝试本地加载，失败则从网络加载）
    model = None
    
    # 第一种方法：直接尝试加载本地模型
    if os.path.exists(LOCAL_MODEL_PATH):
        try:
            logger.info(f"尝试直接加载本地模型: {LOCAL_MODEL_PATH}")
            model = SentenceTransformer(LOCAL_MODEL_PATH)
            logger.info("本地模型加载成功")
            return model
        except Exception as e:
            logger.warning(f"直接加载本地模型失败: {e}")
            logger.warning(traceback.format_exc())
    else:
        logger.warning(f"本地模型路径不存在: {LOCAL_MODEL_PATH}")
    
    try:
        logger.info(f"尝试加载模型: {MODEL_NAME}")
        # 设置环境变量，指定模型缓存目录
        cache_dir = os.path.abspath(LOCAL_MODEL_PATH)
        os.environ['TRANSFORMERS_CACHE'] = cache_dir
        os.environ['HF_HOME'] = cache_dir
        
        # 确保缓存目录存在
        ensure_dir(cache_dir)
        
        model = SentenceTransformer(MODEL_NAME, cache_folder=cache_dir)
        logger.info(f"模型 {MODEL_NAME} 加载成功")
        return model
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        logger.error(traceback.format_exc())
        
        # 提供进一步的诊断信息
        logger.info("诊断信息:")
        logger.info(f"Python版本: {sys.version}")
        logger.info(f"PyTorch版本: {torch.__version__ if 'torch' in sys.modules else '未导入'}")
        try:
            import torch
            logger.info(f"CUDA是否可用: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                logger.info(f"CUDA版本: {torch.version.cuda}")
        except:
            logger.info("无法检测CUDA状态")
        
        return None

def retrieve_documents(query, index, document_ids, event_map, model, top_k=5):
    #为查询检索相关文档
    try:
        # 创建查询嵌入向量
        query_embedding = model.encode([query], convert_to_numpy=True,show_progress_bar=False)
        faiss.normalize_L2(query_embedding)
        query_embedding = np.array(query_embedding).astype('float32')
        
        # 使用FAISS索引搜索相关文档
        distances, result_indices = index.search(query_embedding, top_k)
        
        # 获取检索结果
        retrieved_docs = []
        for i, idx in enumerate(result_indices[0]):
            if idx < len(document_ids):
                doc_id = document_ids[idx]
                if doc_id in event_map:
                    event = event_map[doc_id]
                    retrieved_docs.append({
                        "document_id": doc_id,
                        "text": event["description"],
                        "score": float(distances[0][i]),
                        "metadata": {
                            "date": event["date"],
                            "actor1": event["actor1"]["name"],
                            "actor2": event["actor2"]["name"],
                            "location": event["action"]["geo"]["full_name"],
                            "event_type": event["action"]["root_desc"]
                        }
                    })
        
        return retrieved_docs
    except Exception as e:
        logger.error(f"检索文档失败，错误: {e}")
        return []

def construct_benchmark(qa_pairs, index, document_ids, event_map, model):
    #构建基准测试数据集
    benchmark_data = []
    
    logger.info("开始构建基准测试数据集...")
    for qa_pair in tqdm(qa_pairs, desc="构建基准测试数据"):
        try:
            # 获取问题
            question = qa_pair["question"]
            
            # 检索相关文档
            retrieved_docs = retrieve_documents(
                question, index, document_ids, event_map, model, top_k=TOP_K
            )
            
            # 添加到基准测试数据集
            benchmark_item = {
                "id": qa_pair["id"],
                "question": question,
                "answer": qa_pair["answer"],
                "retrieved_documents": retrieved_docs,
                "ground_truth_document_id": qa_pair["event_id"],
                "type": qa_pair.get("type", "simple")
            }
            
            benchmark_data.append(benchmark_item)
        except Exception as e:
            logger.error(f"处理问答对失败，ID: {qa_pair.get('id', 'Unknown')}, 错误: {e}")
    
    logger.info(f"成功构建{len(benchmark_data)}个基准测试项")
    return benchmark_data

def save_benchmark(benchmark_data):
    #保存基准测试数据集
    ensure_dir(BENCHMARK_FILE.parent)
    
    try:
        with open(BENCHMARK_FILE, 'w', encoding='utf-8') as f:
            json.dump(benchmark_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"基准测试数据集已保存到: {BENCHMARK_FILE}")
        return True
    except Exception as e:
        logger.error(f"保存基准测试数据集失败，错误: {e}")
        return False

def analyze_benchmark(benchmark_data):
    logger.info("\n基准测试数据集分析")
    
    # 统计基准测试数据集大小
    total_items = len(benchmark_data)
    logger.info(f"基准测试项总数: {total_items}")
    
    # 统计不同类型的问题
    question_types = {}
    for item in benchmark_data:
        q_type = item.get("type", "unknown")
        question_types[q_type] = question_types.get(q_type, 0) + 1
    
    logger.info("问题类型分布:")
    for q_type, count in question_types.items():
        percentage = (count / total_items) * 100
        logger.info(f"  - {q_type}: {count} ({percentage:.2f}%)")
    
    # 统计检索性能
    ground_truth_in_top_1 = 0
    ground_truth_in_top_3 = 0
    ground_truth_in_top_k = 0
    
    for item in benchmark_data:
        ground_truth_id = item["ground_truth_document_id"]
        retrieved_ids = [doc["document_id"] for doc in item["retrieved_documents"]]
        
        if ground_truth_id in retrieved_ids:
            ground_truth_in_top_k += 1
            if retrieved_ids.index(ground_truth_id) < 3:
                ground_truth_in_top_3 += 1
                if retrieved_ids.index(ground_truth_id) == 0:
                    ground_truth_in_top_1 += 1
    
    logger.info("\n检索性能:")
    logger.info(f"  - Top-1 正确率: {(ground_truth_in_top_1 / total_items) * 100:.2f}%")
    logger.info(f"  - Top-3 正确率: {(ground_truth_in_top_3 / total_items) * 100:.2f}%")
    logger.info(f"  - Top-{TOP_K} 正确率: {(ground_truth_in_top_k / total_items) * 100:.2f}%")

def main():
    # 加载数据
    events, event_map, qa_pairs, index, document_ids = load_data()
    if None in (events, event_map, qa_pairs, index, document_ids):
        return
    
    # 初始化嵌入模型
    model = initialize_embedding_model()
    if model is None:
        return
    
    # 构建基准测试数据集
    benchmark_data = construct_benchmark(qa_pairs, index, document_ids, event_map, model)
    if not benchmark_data:
        return
    
    # 保存基准测试数据集
    save_success = save_benchmark(benchmark_data)
    if not save_success:
        return
    
    # 分析基准测试数据集
    analyze_benchmark(benchmark_data)
    
    logger.info("基准测试数据集构建完成")

if __name__ == "__main__":
    main()