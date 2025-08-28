import numpy as np
import faiss
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
import re
import time

# 确保NLTK资源可用
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
"""
class HybridRetriever:
    def __init__(self, index, document_ids, event_map, embedding_model, alpha=0.7):
        
        self.index = index
        self.document_ids = document_ids
        self.event_map = event_map
        self.embedding_model = embedding_model
        self.alpha = alpha
        
        # 为BM25准备语料库
        self.corpus = []
        self.doc_mapping = {}  # 映射语料库索引到document_id
        
        idx = 0
        for doc_id, event in event_map.items():
            if doc_id in document_ids:
                # 合并事件相关文本用于BM25检索
                text = f"{event['description']} {event['action']['root_desc']} {event['actor1']['name']} {event['actor2']['name']}"
                # 预处理文本
                text = self._preprocess_text(text)
                # 分词
                tokenized_text = word_tokenize(text)
                
                self.corpus.append(tokenized_text)
                self.doc_mapping[idx] = doc_id
                idx += 1
        
        # 初始化BM25模型（调整BM25参数）
        self.bm25 = BM25Okapi(self.corpus, k1=1.5, b=0.75)
        
        print(f"混合检索器初始化完成，包含{len(self.corpus)}个文档")
    
    def _preprocess_text(self, text):
        #简单的文本预处理
        # 转为小写
        text = text.lower()
        # 移除特殊字符
        text = re.sub(r'[^\w\s]', ' ', text)
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _calculate_adaptive_alpha(self, query, tokenized_query):
        #基于查询特征动态计算alpha值
        # 1. 基于查询长度调整
        query_length = len(tokenized_query)
        length_factor = min(1.0, query_length / 10)  # 较长查询可能更适合BM25
        
        # 2. 基于命名实体存在与否调整
        has_entities = any(token[0].isupper() for token in tokenized_query if len(token) > 1)
        entity_factor = 0.2 if has_entities else 0
        
        # 3. 基于查询类型调整(如果有疑问词，可能更语义化)
        question_words = {"什么", "谁", "哪里", "如何", "为什么", "when", "where", "how", "why", "what", "who"}
        is_question = any(word.lower() in question_words for word in tokenized_query)
        question_factor = 0.1 if is_question else 0
        
        # 计算自适应alpha: 越高越偏向向量检索
        base_alpha = self.alpha  # 默认权重 0.7
        adaptive_alpha = base_alpha + question_factor - entity_factor - (0.1 * (1 - length_factor))
        
        # 确保范围在[0.4, 0.9]之间
        return max(0.4, min(0.9, adaptive_alpha))
    
    def _enhance_query(self, query):
        #增强查询，提取关键词和短语
        processed_query = self._preprocess_text(query)
        
        # 基本词干提取和停用词过滤
        tokens = word_tokenize(processed_query)
        
        # 提取可能的短语（相邻名词组合）
        bigrams = []
        for i in range(len(tokens)-1):
            if tokens[i][0].isupper() and tokens[i+1][0].isupper():
                bigrams.append(f"{tokens[i]} {tokens[i+1]}")
        
        # 组合扩展查询
        enhanced_tokens = tokens.copy()
        if bigrams:
            enhanced_tokens.extend(bigrams)
        
        return " ".join(enhanced_tokens), tokens
    
    def _get_bm25l_scores(self, tokenized_query):
        #使用BM25L变体，对长文档有更好的处理
        # BM25L参数
        k1 = 1.5
        b = 0.75
        delta = 0.5  # BM25L特有参数
        
        # 计算平均文档长度
        avg_doc_len = sum(len(doc) for doc in self.corpus) / len(self.corpus)
        
        scores = np.zeros(len(self.corpus))
        for term in tokenized_query:
            df = sum(1 for doc in self.corpus if term in doc)
            if df == 0:
                continue
                
            idf = np.log((len(self.corpus) - df + 0.5) / (df + 0.5))
            
            for i, doc in enumerate(self.corpus):
                if term not in doc:
                    continue
                    
                tf = doc.count(term)
                doc_len = len(doc)
                
                # BM25L公式
                tf_factor = (tf * (k1 + 1)) / (k1 * ((1 - b) + b * (doc_len / avg_doc_len)) + tf + delta)
                scores[i] += idf * tf_factor
        
        return scores
    
    def _extract_query_features(self, query):
        #提取查询特征
        features = {
            "tokens": set(word_tokenize(self._preprocess_text(query))),
            "type": "factoid" if any(w in query.lower() for w in ["谁", "什么", "哪里", "何时"]) else "descriptive"
        }
        return features
    
    def _extract_document_features(self, text):
        #提取文档特征
        processed = self._preprocess_text(text)
        features = {
            "tokens": set(word_tokenize(processed)),
            "length": len(processed)
        }
        return features
    
    def _compute_feature_similarity(self, query_features, doc_features):
        #计算特征相似度
        # 计算词汇重叠率
        q_tokens = query_features["tokens"]
        d_tokens = doc_features["tokens"]
        
        if not q_tokens:
            return 0
        
        overlap = len(q_tokens.intersection(d_tokens)) / len(q_tokens)
        return overlap
    
    def _compute_metadata_relevance(self, query, metadata):
        #计算元数据相关性
        query_lower = query.lower()
        score = 0
        
        # 将所有元数据转换为字符串并进行比较
        if str(metadata["actor1"]).lower() in query_lower:
            score += 0.3
        if str(metadata["actor2"]).lower() in query_lower:
            score += 0.3
        if str(metadata["location"]).lower() in query_lower:
            score += 0.2
        if str(metadata["event_type"]).lower() in query_lower:
            score += 0.2
        
        return min(1.0, score)  # 上限为1.0
    
    def _rerank_results(self, query, candidate_docs, top_k):
        #对初步检索结果进行重排序
        if not candidate_docs:
            return []
            
        # 1. 提取更完整的查询特征
        query_features = self._extract_query_features(query)
        
        # 2. 计算更精细的相似度分数
        for doc in candidate_docs:
            # 提取文档特征
            doc_text = self.event_map[doc["document_id"]]["description"]
            doc_features = self._extract_document_features(doc_text)
            
            # 计算特征匹配分数
            feature_score = self._compute_feature_similarity(query_features, doc_features)
            
            # 元数据匹配加权
            metadata_score = self._compute_metadata_relevance(query, doc["metadata"])
            
            # 更新最终分数
            doc["rerank_score"] = (0.7 * doc["score"]) + (0.2 * feature_score) + (0.1 * metadata_score)
        
        # 3. 根据重排序分数返回结果
        return sorted(candidate_docs, key=lambda x: x.get("rerank_score", x["score"]), reverse=True)[:top_k]
    
    def retrieve(self, query, top_k=5, debug=False):
        #执行优化后的混合检索，带有可选的debug模式
        start_time = time.time()
        
        # 1. 查询分析与扩展
        enhanced_query, tokenized_query = self._enhance_query(query)
        
        # 2. 自适应权重计算
        adaptive_alpha = self._calculate_adaptive_alpha(query, tokenized_query)
        
        # 3. BM25检索 (获取更多候选以便融合)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        # 尝试BM25L变体并取较好的结果
        bm25l_scores = self._get_bm25l_scores(tokenized_query)
        # 取两种BM25变体中较好的分数
        bm25_scores = np.maximum(bm25_scores, bm25l_scores)
        
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k*3]  # 增加候选数量
        
        # 归一化BM25分数
        max_bm25_score = np.max(bm25_scores) if np.max(bm25_scores) > 0 else 1
        normalized_bm25_scores = {self.doc_mapping[idx]: bm25_scores[idx]/max_bm25_score 
                                 for idx in bm25_top_indices}
        
        # 4. 向量检索 (使用增强查询)
        query_embedding = self.embedding_model.encode([enhanced_query], show_progress_bar=False)
        query_embedding = np.array(query_embedding).astype('float32')
        
        distances, result_indices = self.index.search(query_embedding, top_k*3)  # 增加候选数量
        
        # 归一化向量分数
        vector_scores = {}
        for i, idx in enumerate(result_indices[0]):
            if idx < len(self.document_ids):
                doc_id = self.document_ids[idx]
                # 距离转换为相似度
                similarity = 1.0 - min(1.0, distances[0][i])
                vector_scores[doc_id] = similarity
        
        # 5. 融合检索结果
        all_doc_ids = set(normalized_bm25_scores.keys()).union(set(vector_scores.keys()))
        
        combined_scores = {}
        for doc_id in all_doc_ids:
            bm25_score = normalized_bm25_scores.get(doc_id, 0)
            vector_score = vector_scores.get(doc_id, 0)
            # 使用自适应权重融合
            combined_scores[doc_id] = (adaptive_alpha * vector_score) + ((1 - adaptive_alpha) * bm25_score)
        
        # 6. 创建初步结果列表
        sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k*2]
        
        candidate_docs = []
        for doc_id, score in sorted_docs:
            if doc_id in self.event_map:
                event = self.event_map[doc_id]
                candidate_docs.append({
                    "document_id": doc_id,
                    "text": event["description"],
                    "score": float(score),
                    "bm25_score": float(normalized_bm25_scores.get(doc_id, 0)),
                    "vector_score": float(vector_scores.get(doc_id, 0)),
                    "metadata": {
                        "date": event["date"],
                        "actor1": event["actor1"]["name"],
                        "actor2": event["actor2"]["name"],
                        "location": event["action"]["geo"]["full_name"],
                        "event_type": event["action"]["root_desc"]
                    }
                })
        
        # 7. 重排序获取最终结果
        final_results = self._rerank_results(query, candidate_docs, top_k)
        
        # 计算性能指标
        end_time = time.time()
        processing_time = end_time - start_time
        
        if debug:
            # 计算命中率
            bm25_hit_ids = set(normalized_bm25_scores.keys())
            vector_hit_ids = set(vector_scores.keys())
            final_result_ids = set(d['document_id'] for d in final_results)
            
            bm25_hit_rate = len(bm25_hit_ids.intersection(final_result_ids))/len(final_results) if final_results else 0
            vector_hit_rate = len(vector_hit_ids.intersection(final_result_ids))/len(final_results) if final_results else 0
            
            print(f"查询: {query}")
            print(f"处理时间: {processing_time:.4f}秒") 
            print(f"BM25命中率: {bm25_hit_rate:.2f}")
            print(f"向量检索命中率: {vector_hit_rate:.2f}")
            print(f"使用的alpha值: {adaptive_alpha:.2f}")
        
        return final_results
"""
class HybridRetriever:
    def __init__(self, index, document_ids, event_map, embedding_model, alpha=0.85):
        """
        初始化混合检索器
        
        参数:
            index: FAISS索引
            document_ids: 文档ID列表
            event_map: 事件ID到事件内容的映射
            embedding_model: 文本嵌入模型
            alpha: 向量检索得分权重 (0-1之间)
        """
        self.index = index
        self.document_ids = document_ids
        self.event_map = event_map
        self.embedding_model = embedding_model
        self.alpha = alpha
        
        # 为BM25准备语料库
        self.corpus = []
        self.doc_mapping = {}  # 映射语料库索引到document_id
        
        idx = 0
        for doc_id, event in event_map.items():
            if doc_id in document_ids:
                # 合并事件相关文本用于BM25检索
                text = f"{event['description']} {event['action']['root_desc']} {event['actor1']['name']} {event['actor2']['name']}"
                # 预处理文本
                text = self._preprocess_text(text)
                # 分词
                tokenized_text = word_tokenize(text)
                
                self.corpus.append(tokenized_text)
                self.doc_mapping[idx] = doc_id
                idx += 1
        
        # 初始化BM25模型
        self.bm25 = BM25Okapi(self.corpus)
        
        print(f"混合检索器初始化完成，包含{len(self.corpus)}个文档")
    
    def _preprocess_text(self, text):
        """简单的文本预处理"""
        # 转为小写
        text = text.lower()
        # 移除特殊字符
        text = re.sub(r'[^\w\s]', ' ', text)
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def retrieve(self, query, top_k=5):
        """执行混合检索"""
        # 预处理查询
        processed_query = self._preprocess_text(query)
        tokenized_query = word_tokenize(processed_query)
        
        # 1. BM25检索
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k*2]  # 获取更多结果以便后续融合
        
        # 将BM25分数归一化到0-1范围
        max_bm25_score = np.max(bm25_scores)
        if max_bm25_score > 0:
            normalized_bm25_scores = {self.doc_mapping[idx]: bm25_scores[idx]/max_bm25_score 
                                     for idx in bm25_top_indices}
        else:
            normalized_bm25_scores = {self.doc_mapping[idx]: 0 for idx in bm25_top_indices}
        
        # 2. 向量检索
        query_embedding = self.embedding_model.encode([query], show_progress_bar=False)
        query_embedding = np.array(query_embedding).astype('float32')
        
        distances, result_indices = self.index.search(query_embedding, top_k*2)
        
        # 将向量检索距离转换为相似度分数（1 - 归一化距离）
        max_dist = np.max(distances)
        if max_dist > 0:
            vector_scores = {self.document_ids[idx]: 1 - (distances[0][i] / max_dist)
                           for i, idx in enumerate(result_indices[0]) if idx < len(self.document_ids)}
        else:
            vector_scores = {self.document_ids[idx]: 1
                           for i, idx in enumerate(result_indices[0]) if idx < len(self.document_ids)}
        
        # 3. 融合两种检索结果
        all_doc_ids = set(normalized_bm25_scores.keys()).union(set(vector_scores.keys()))
        
        combined_scores = {}
        for doc_id in all_doc_ids:
            bm25_score = normalized_bm25_scores.get(doc_id, 0)
            vector_score = vector_scores.get(doc_id, 0)
            # 线性插值融合分数
            combined_scores[doc_id] = (self.alpha * vector_score) + ((1 - self.alpha) * bm25_score)
        
        # 4. 按融合后的分数排序并返回结果
        sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        retrieved_docs = []
        for doc_id, score in sorted_docs:
            if doc_id in self.event_map:
                event = self.event_map[doc_id]
                retrieved_docs.append({
                    "document_id": doc_id,
                    "text": event["description"],
                    "score": float(score),
                    "bm25_score": float(normalized_bm25_scores.get(doc_id, 0)),
                    "vector_score": float(vector_scores.get(doc_id, 0)),
                    "metadata": {
                        "date": event["date"],
                        "actor1": event["actor1"]["name"],
                        "actor2": event["actor2"]["name"],
                        "location": event["action"]["geo"]["full_name"],
                        "event_type": event["action"]["root_desc"]
                    }
                })
        
        return retrieved_docs