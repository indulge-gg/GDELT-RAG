from typing import List, Dict, Any
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import logging
import faiss

class ContextAwareEncoder:
    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2"):
        """
        初始化上下文感知编码器
        
        参数:
            model_name: 要使用的Transformer模型名称
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"上下文感知编码器初始化完成，使用设备: {self.device}")
    
    def _mean_pooling(self, model_output, attention_mask):
        """平均池化操作以获得句子嵌入"""
        token_embeddings = model_output[0]  # 获取最后一层的输出
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def encode_event(self, event: Dict[str, Any], with_context: bool = True) -> np.ndarray:
        """
        为事件生成上下文感知的嵌入
        
        参数:
            event: 事件数据字典
            with_context: 是否包含额外上下文信息
            
        返回:
            嵌入向量
        """
        if with_context:
            # 构建包含更多上下文的文本表示
            text = f"""事件描述: {event['description']}
                    事件类型: {event['action']['root_desc']}
                    参与者1: {event['actor1']['name']}
                    参与者2: {event['actor2']['name']}
                    地点: {event['action']['geo']['full_name']}
                    日期: {event['date']}"""
        else:
            # 只使用事件描述
            text = event['description']
        
        # 在特殊标记之间添加文本以引起模型对它的更多注意
        text = f"<context>{text}</context>"
        
        return self.encode_text(text)
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        为查询生成嵌入
        
        参数:
            query: 查询文本
            
        返回:
            嵌入向量
        """
        # 在特殊标记之间添加查询以保持格式一致性
        query = f"<query>{query}</query>"
        return self.encode_text(query)
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        对文本进行编码并返回嵌入
        
        参数:
            text: 要编码的文本
            
        返回:
            嵌入向量
        """
        try:
            # 对文本进行分词，并移到设备上
            encoded_input = self.tokenizer(
                text, 
                padding=True, 
                truncation=True, 
                max_length=512, 
                return_tensors='pt'
            ).to(self.device)
            
            # 不计算梯度，提高效率
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            
            # 平均池化以获得句子嵌入
            sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
            
            # 标准化嵌入向量
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            
            # 转换为numpy数组并返回到CPU
            return sentence_embeddings.cpu().numpy()
            
        except Exception as e:
            self.logger.error(f"文本编码失败: {e}")
            # 返回一个空的嵌入向量
            return np.zeros((1, self.model.config.hidden_size))


class ContextAwareRetriever:
    def __init__(self, encoder, index, document_ids, event_map):
        """
        初始化上下文感知检索器
        
        参数:
            encoder: 用于生成嵌入的编码器
            index: FAISS索引实例
            document_ids: 文档ID列表
            event_map: 事件ID到事件的映射
        """
        self.encoder = encoder
        self.index = index
        self.document_ids = document_ids
        self.event_map = event_map
        self.logger = logging.getLogger(__name__)
    
    def retrieve(self, query, top_k=5):
        """
        检索与查询相关的文档
        
        参数:
            query: 查询文本
            top_k: 要返回的结果数量
            
        返回:
            检索到的文档列表
        """
        try:
            # 生成查询的嵌入
            query_embedding = self.encoder.encode_query(query)
            
            # 执行FAISS搜索
            distances, result_indices = self.index.search(query_embedding, top_k)
            
            # 收集检索结果
            retrieved_docs = []
            for i, idx in enumerate(result_indices[0]):
                if idx < len(self.document_ids):
                    doc_id = self.document_ids[idx]
                    if doc_id in self.event_map:
                        event = self.event_map[doc_id]
                        similarity_score = 1.0 - float(distances[0][i])  # 转换距离为相似度
                        
                        retrieved_docs.append({
                            "document_id": doc_id,
                            "text": event["description"],
                            "score": similarity_score,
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
            self.logger.error(f"上下文感知检索失败: {e}")
            return []


# 重建索引的函数
def build_context_aware_index(events, encoder, index_path):
    """
    使用上下文感知编码器重建索引
    
    参数:
        events: 事件列表
        encoder: 上下文感知编码器
        index_path: 索引保存路径
        
    返回:
        (faiss索引, 文档ID列表)
    """
    logger = logging.getLogger(__name__)
    logger.info("开始构建上下文感知索引...")
    
    # 收集文档ID和嵌入
    document_ids = []
    embeddings = []
    
    for i, event in enumerate(events):
        if i % 100 == 0:
            logger.info(f"已处理 {i}/{len(events)} 个事件")
        
        doc_id = event["event_id"]
        embedding = encoder.encode_event(event)
        
        document_ids.append(doc_id)
        embeddings.append(embedding[0])  # 取第一个嵌入（因为encode_event返回形状为[1, dim]）
    
    # 转换为numpy数组
    embeddings_array = np.array(embeddings).astype('float32')
    dim = embeddings_array.shape[1]
    
    # 创建FAISS索引
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings_array)
    
    # 保存索引
    faiss.write_index(index, index_path)
    logger.info(f"索引已保存到 {index_path}, 包含 {len(document_ids)} 个文档")
    
    return index, document_ids
