import openai
import os
import time
from typing import List, Dict, Any, Optional
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
"""
class QueryExpander:
    def __init__(self, api_key=None, base_url=None, model="gpt-3.5-turbo"):
        
        初始化查询扩展器
        
        参数:
            api_key: OpenAI API密钥
            base_url: OpenAI API基础URL（用于代理或镜像）
            model: 使用的OpenAI模型
        
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_API_BASE")  # 支持从环境变量读取

        if not self.api_key:
            raise ValueError("需要提供OpenAI API密钥")

        openai.api_key = self.api_key
        if self.base_url:
            openai.base_url = self.base_url

        self.model = model
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"QueryExpander 初始化完成，使用模型: {self.model}")
    
    def expand_query(self, original_query: str, max_retries: int = 3) -> List[str]:
        
        prompt = f"""#请帮我重写和扩展以下查询，以改善信息检索结果。
#原始查询: "{original_query}"

#请提供3个不同版本的查询，每个查询应该：
#1. 保留原始查询的核心意图
#2. 使用不同但相关的词汇和表达方式
#3. 添加可能相关的上下文或相关概念
#4. 格式化为简洁的搜索查询

#只返回重写后的查询，每行一个，不要添加任何解释或编号。
"""
        
        retries = 0
        while retries < max_retries:
            try:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个专业的查询重写和扩展助手。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=200
                )
                
                expanded_queries = response.choices[0].message.content.strip().split('\n')
                # 清理空行和多余的文本
                expanded_queries = [q.strip() for q in expanded_queries if q.strip()]
                
                # 始终包含原始查询
                if original_query not in expanded_queries:
                    expanded_queries.insert(0, original_query)
                    
                self.logger.info(f"原始查询: {original_query}")
                self.logger.info(f"扩展后的查询: {expanded_queries[1:]}")
                
                return expanded_queries
                
            except Exception as e:
                retries += 1
                self.logger.warning(f"查询扩展失败 (尝试 {retries}/{max_retries}): {e}")
                time.sleep(2)  # 等待一段时间后重试
        
        # 如果所有重试都失败，返回原始查询
        self.logger.error("查询扩展失败，返回原始查询")
        return [original_query]
"""
class QueryExpander:
    def __init__(self, model_path="/root/autodl-tmp/Llama-2-7b-chat-hf", max_new_tokens=50):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(model_path).to(self.device)
        self.max_new_tokens = max_new_tokens
        self.logger = logging.getLogger("query_expansion")

    def expand(self, query: str) -> str:
        """使用LLaMA模型扩展查询"""
        try:
            prompt = f"请将以下查询改写为更具体的查询：\n\n用户原始查询：{query}\n改写查询："
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id
            )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 截取改写后的部分
            rewritten = response.split("改写查询：")[-1].strip()
            return rewritten
        except Exception as e:
            self.logger.warning(f"查询扩展失败: {e}")
            return query  # 回退到原始查询

class QueryRewriteRetriever:
    def __init__(self, base_retriever, query_expander):
        """
        初始化查询重写检索器
        
        参数:
            base_retriever: 基础检索器 (如HybridRetriever)
            query_expander: 查询扩展器实例
        """
        self.base_retriever = base_retriever
        self.query_expander = query_expander
        self.logger = logging.getLogger(__name__)
    
    def retrieve(self, query, top_k=5):
        """
        使用查询扩展来改进检索结果
        
        参数:
            query: 原始查询
            top_k: 返回的文档数量
            
        返回:
            检索到的文档列表
        """
        # 获取扩展查询
        expanded_queries = self.query_expander.expand_query(query)
        
        # 用每个查询检索文档
        all_results = []
        seen_doc_ids = set()
        
        for exp_query in expanded_queries:
            results = self.base_retriever.retrieve(exp_query, top_k=top_k)
            
            # 融合结果，避免重复
            for doc in results:
                doc_id = doc["document_id"]
                if doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc_id)
                    # 添加这个查询版本的信息
                    doc["from_query"] = exp_query
                    all_results.append(doc)
        
        # 根据分数重新排序
        sorted_results = sorted(all_results, key=lambda x: x["score"], reverse=True)
        
        # 只保留前top_k个结果
        return sorted_results[:top_k]
