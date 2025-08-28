

import json
import os
import pickle
import faiss
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import traceback
from sentence_transformers import SentenceTransformer

from hybrid_retrieval import HybridRetriever

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 常量定义
PROCESSED_DATA_DIR = Path("/root/pipeline/data/processed")
EVENT_DOCUMENTS_FILE = PROCESSED_DATA_DIR / "event_documents_new.json"
QA_PAIRS_FILE = PROCESSED_DATA_DIR / "qa_pairs_all.json"
INDEX_FILE = PROCESSED_DATA_DIR / "event_index_bgem3.faiss"
DOCUMENT_IDS_FILE = PROCESSED_DATA_DIR / "document_ids_bgem3.pkl"
BENCHMARK_ADVANCED_FILE = Path("/root/pipeline/data/benchmark_advanced.json")

# 检索参数
TOP_K = 10
from huggingface_hub import snapshot_download

LOCAL_MODEL_PATH = "/root/pipeline/models/bge-m3"

RETRIEVAL_METHODS = {
    "basic": "基本向量检索",
    "hybrid": "混合检索 (向量+BM25)"
}

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def load_data():
    try:
        with open(EVENT_DOCUMENTS_FILE, 'r', encoding='utf-8') as f:
            events = json.load(f)
        logger.info(f"成功加载{len(events)}个事件文档")

        event_map = {event["event_id"]: event for event in events}

        with open(QA_PAIRS_FILE, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)
        logger.info(f"成功加载{len(qa_pairs)}个问答对")

        index = faiss.read_index(str(INDEX_FILE))
        logger.info(f"成功加载FAISS索引，包含{index.ntotal}个向量")

        with open(DOCUMENT_IDS_FILE, 'rb') as f:
            document_ids = pickle.load(f)
        logger.info(f"成功加载{len(document_ids)}个文档ID映射")

        return events, event_map, qa_pairs, index, document_ids
    except Exception as e:
        logger.error(f"加载数据失败，错误: {e}")
        logger.error(traceback.format_exc())
        return None, None, None, None, None

def initialize_models():
    models = {}
    try:
        logger.info(f"初始化嵌入模型: {LOCAL_MODEL_PATH}")
        models["embedding"] = SentenceTransformer(LOCAL_MODEL_PATH)
        logger.info("模型初始化完成")
        return models
    except Exception as e:
        logger.error(f"模型初始化失败: {e}")
        logger.error(traceback.format_exc())
        return {}

def initialize_retrievers(models, index, document_ids, event_map):
    retrievers = {}

    def basic_retriever(query, top_k=TOP_K):
        query_embedding = models["embedding"].encode([query], show_progress_bar=False)
        query_embedding = np.array(query_embedding).astype('float32')
        distances, result_indices = index.search(query_embedding, top_k)
        retrieved_docs = []
        for i, idx in enumerate(result_indices[0]):
            if idx < len(document_ids):
                doc_id = document_ids[idx]
                if doc_id in event_map:
                    event = event_map[doc_id]
                    retrieved_docs.append({
                        "document_id": doc_id,
                        "text": event["description"],
                        "score": float(1.0 - distances[0][i]),
                        "retrieval_method": "basic",
                        "metadata": {
                            "date": event["date"],
                            "actor1": event["actor1"]["name"],
                            "actor2": event["actor2"]["name"],
                            "location": event["action"]["geo"]["full_name"],
                            "event_type": event["action"]["root_desc"]
                        }
                    })
        return retrieved_docs

    retrievers["basic"] = basic_retriever

    hybrid_retriever = HybridRetriever(index, document_ids, event_map, models["embedding"])
    retrievers["hybrid"] = hybrid_retriever.retrieve

    logger.info(f"成功初始化{len(retrievers)}个检索器")
    return retrievers

def construct_advanced_benchmark(qa_pairs, retrievers, event_map, filter_type=None, assign_type=None):
    benchmark_data = []
    logger.info(f"开始构建基准测试数据集{'（筛选类型: ' + filter_type + '）' if filter_type else ''}...")

    for qa_pair in tqdm(qa_pairs, desc="构建中"):
        try:
            q_type = qa_pair.get("type", "simple")
            if filter_type and q_type != filter_type:
                continue

            question = qa_pair["question"]
            qa_id = qa_pair["id"]
            retrieval_results = {}

            for method_name, retriever in retrievers.items():
                retrieved_docs = retriever(question, top_k=TOP_K)
                for doc in retrieved_docs:
                    doc["retrieval_method"] = method_name
                retrieval_results[method_name] = retrieved_docs

            benchmark_item = {
                "id": qa_id,
                "question": question,
                "answer": qa_pair["answer"],
                "retrieval_results": retrieval_results,
                "ground_truth_document_id": qa_pair["event_id"],
                "type": assign_type if assign_type else q_type
            }

            benchmark_data.append(benchmark_item)
        except Exception as e:
            logger.error(f"处理问答对失败，ID: {qa_pair.get('id', 'Unknown')}, 错误: {e}")

    logger.info(f"成功构建{len(benchmark_data)}个基准测试项")
    return benchmark_data

def analyze_advanced_benchmark(benchmark_data):
    logger.info("\n基准测试数据集分析")
    total_items = len(benchmark_data)
    logger.info(f"测试项总数: {total_items}")

    # 新增：按类型统计
    type_metrics = {}

    for item in benchmark_data:
        q_type = item.get("type", "unknown")
        if q_type not in type_metrics:
            type_metrics[q_type] = {method: {"top_1": 0, "top_3": 0, "top_5": 0, "top_k": 0, "total": 0}
                                    for method in RETRIEVAL_METHODS.keys()}
        ground_truth_id = item["ground_truth_document_id"]
        for method, results in item["retrieval_results"].items():
            retrieved_ids = [doc["document_id"] for doc in results]
            if ground_truth_id in retrieved_ids:
                pos = retrieved_ids.index(ground_truth_id)
                m = type_metrics[q_type][method]
                if pos == 0:
                    m["top_1"] += 1
                if pos < 3:
                    m["top_3"] += 1
                if pos < 5:
                    m["top_5"] += 1
                m["top_k"] += 1
            type_metrics[q_type][method]["total"] += 1

    logger.info("\n按问题类型统计检索性能：")
    for q_type, method_data in type_metrics.items():
        logger.info(f"\n== 类型: {q_type} ==")
        for method, m in method_data.items():
            total = m["total"]
            if total == 0:
                continue
            logger.info(f"{RETRIEVAL_METHODS[method]} ({method}):")
            logger.info(f"  - Top-1: {(m['top_1'] / total) * 100:.2f}%")
            logger.info(f"  - Top-3: {(m['top_3'] / total) * 100:.2f}%")
            logger.info(f"  - Top-5: {(m['top_5'] / total) * 100:.2f}%")
            logger.info(f"  - Top-{TOP_K}: {(m['top_k'] / total) * 100:.2f}%")

def save_benchmark(benchmark_data, file_path):
    ensure_dir(file_path.parent)
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(benchmark_data, f, ensure_ascii=False, indent=2)
        logger.info(f"基准测试数据集已保存到: {file_path}")
        return True
    except Exception as e:
        logger.error(f"保存失败: {e}")
        return False
        
def main():
    events, event_map, qa_pairs, index, document_ids = load_data()
    if None in (events, event_map, qa_pairs, index, document_ids):
        return

    models = initialize_models()
    if not models:
        return

    retrievers = initialize_retrievers(models, index, document_ids, event_map)
    if not retrievers:
        return

    # 构建 simple & complex 基准集（保留原始类型）
    benchmark_basic = construct_advanced_benchmark(qa_pairs, retrievers, event_map)

    # 构建 hybrid 专属数据：只用 hybrid 检索器，重赋类型为 hybrid
    hybrid_only_retriever = {"hybrid": retrievers["hybrid"]}
    benchmark_hybrid = construct_advanced_benchmark(qa_pairs, hybrid_only_retriever, event_map, assign_type="hybrid")

    # 合并所有 benchmark
    benchmark_data = benchmark_basic + benchmark_hybrid

    # 保存
    save_success = save_benchmark(benchmark_data, BENCHMARK_ADVANCED_FILE)
    if not save_success:
        return

    # 分析
    analyze_advanced_benchmark(benchmark_data)
    logger.info("基准测试数据集构建完成")

if __name__ == "__main__":
    main()