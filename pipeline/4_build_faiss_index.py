#/root/pipeline/scripts/4_build_faiss_index.py
import json
import os
import faiss
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
import pickle

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 常量定义
PROCESSED_DATA_DIR = Path("/root/pipeline/data/processed")
EVENT_DOCUMENTS_FILE = PROCESSED_DATA_DIR / "event_documents_new.json"
INDEX_FILE = PROCESSED_DATA_DIR / "event_index_multiqa.faiss"
DOCUMENT_IDS_FILE = PROCESSED_DATA_DIR / "document_ids_multiqa.pkl"
EMBEDDINGS_FILE = PROCESSED_DATA_DIR / "document_embeddings_multiqa.npy"

# 嵌入模型路径 - 修改为本地模型路径
LOCAL_EMBED_MODEL = "/root/pipeline/models/bge-m3"  # 指向本地模型目录
CROSS_ENCODER_MODEL = "/root/pipeline/models/ms-marco-MiniLM-L6-v2"

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="sentence-transformers/multi-qa-mpnet-base-dot-v1",
    local_dir="autodl-tmp/multiqa",  # 改为你自己的路径
    local_dir_use_symlinks=False        # 防止某些云盘/映射盘报错
)
from sentence_transformers import SentenceTransformer

model = "autodl-tmp/multiqa"


def get_openai_embedding(texts, model_name="text-embedding-ada-002"):
    if isinstance(texts, str):
        texts = [texts]
    response = openai.Embedding.create(
        input=texts,
        model=model_name
    )
    return np.array([r.embedding for r in response.data], dtype="float32")

def ensure_dir(directory):
    #确保目录存在，不存在则创建
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def load_event_documents():
    #加载事件文档
    try:
        with open(EVENT_DOCUMENTS_FILE, 'r', encoding='utf-8') as f:
            events = json.load(f)
        logger.info(f"成功加载{len(events)}个事件文档")
        return events
    except Exception as e:
        logger.error(f"加载事件文档失败，错误: {e}")
        return []

def initialize_models():
    try:
        embed_model = SentenceTransformer(model)
        rerank_model = CrossEncoder(CROSS_ENCODER_MODEL)
        logger.info("本地嵌入模型和 rerank 模型初始化完成")
        return embed_model, rerank_model
    except Exception as e:
        logger.error(f"模型初始化失败，错误: {e}")
        return None, None

    
def create_embeddings(events, model):
    if model is None:
        logger.error("嵌入模型未初始化，无法创建嵌入向量")
        return None, None
    logger.info("开始为事件文档创建嵌入向量...")
    document_texts = [event["description"] for event in events]
    document_ids = [event["event_id"] for event in events]
    embeddings = []
    batch_size = 32
    for i in tqdm(range(0, len(document_texts), batch_size), desc="创建嵌入向量"):
        batch = document_texts[i:i+batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=False)
        #batch_embeddings = model(batch)
        embeddings.extend(batch_embeddings)
    embeddings = np.array(embeddings).astype('float32')
    logger.info(f"成功创建{len(embeddings)}个嵌入向量，每个向量维度: {embeddings.shape[1]}")
    return embeddings, document_ids


def build_faiss_index(embeddings):
    if embeddings is None:
        logger.error("嵌入向量为空，无法构建FAISS索引")
        return None
    try:
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        logger.info(f"成功构建FAISS索引，包含{index.ntotal}个向量")
        return index
    except Exception as e:
        logger.error(f"构建FAISS索引失败，错误: {e}")
        return None

def save_index_and_metadata(index, document_ids, embeddings):
    #保存FAISS索引和元数据
    ensure_dir(PROCESSED_DATA_DIR)
    try:
        faiss.write_index(index, str(INDEX_FILE))
        with open(DOCUMENT_IDS_FILE, 'wb') as f:
            pickle.dump(document_ids, f)
        np.save(EMBEDDINGS_FILE, embeddings)
        logger.info("FAISS索引和元数据保存完成")
        return True
    except Exception as e:
        logger.error(f"保存失败，错误: {e}")
        return False

def test_index_with_rerank(index, document_ids, embeddings, embed_model, rerank_model, documents):
    if index is None or embed_model is None or rerank_model is None:
        logger.error("模型或索引未初始化，无法测试")
        return
    logger.info("测试带 rerank 的索引性能...")
    np.random.seed(42)
    query_indices = np.random.choice(len(document_ids), 5, replace=False)
    for idx in query_indices:
        query_text = documents[idx]["description"][:200]
        query_vec = embed_model.encode([query_text]).astype('float32')
        distances, indices = index.search(query_vec, 5)
        candidates = [documents[i]["description"] for i in indices[0]]
        pairs = [[query_text, c] for c in candidates]
        scores = rerank_model.predict(pairs)
        sorted_idx = np.argsort(scores)[::-1]
        logger.info(f"\n查询: {query_text[:80]}...")
        for rank, i in enumerate(sorted_idx):
            doc_id = document_ids[indices[0][i]]
            logger.info(f"  Top {rank+1} 文档ID: {doc_id}, rerank分数: {scores[i]:.4f}")
    logger.info("索引测试完成")

def main():
    # 加载事件文档
    events = load_event_documents()
    if not events:
        return
    
    # 初始化本地嵌入模型
    embed_model, rerank_model = initialize_models()
    if embed_model is None:
        return
    
    # 创建嵌入向量
    embeddings, document_ids = create_embeddings(events, embed_model)
    if embeddings is None:
        return
    
    # 构建FAISS索引
    index = build_faiss_index(embeddings)
    if index is None:
        return
    
    # 保存索引和元数据
    save_success = save_index_and_metadata(index, document_ids, embeddings)
    if not save_success:
        return
    
    # 构建上下文感知索引
    test_index_with_rerank(index, document_ids, embeddings, embed_model, rerank_model, events)
    logger.info("FAISS索引构建与 rerank 测试完成")

if __name__ == "__main__":
    main()
    
    
   