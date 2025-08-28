# /root/gdelt/convert_benchmark.py
# 将 benchmark_advanced.json 中 retrieval_results.hybrid 转换为 step1_data.json 用于 RAG 流程

import json
from pathlib import Path

ADVANCED_FILE = Path("/root/pipeline/data/benchmark.json")
OUTPUT_FILE = Path("gdelt/toy_data/step1_data_all.json")

with open(ADVANCED_FILE, encoding='utf-8') as f:
    benchmark = json.load(f)
"""
step1_format = []
for item in benchmark:
    question = item.get("question", "")
    answer = item.get("answer", "")
    qtype = item.get("type", "default")
    gold_id = item.get("ground_truth_document_id")
    retrieved_docs = item.get("retrieved_documents", [])

    retrieval_list = [{"text": doc.get("text", "")} for doc in retrieved_docs]

    step1_format.append({
        "query": question,
        "answer": answer,
        "question_type": qtype,
        "retrieval_list": retrieval_list,
        "gold_list": [gold_id] if gold_id else []
    })
"""
step1_format = []
for item in benchmark:
    question = item.get("question", "")
    answer = item.get("answer", "")
    qtype = item.get("type", "default")
    gold_id = item.get("ground_truth_document_id")
    retrieved_docs = item.get("retrieved_documents", [])

    retrieval_list = [{"text": doc.get("text", "")} for doc in retrieved_docs]

    step1_format.append({
        "query": question,
        "answer": answer,
        "question_type": qtype,
        "retrieval_list": retrieval_list,
        "gold_list": [gold_id] if gold_id else []
    })

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(step1_format, f, ensure_ascii=False, indent=2)

print(f"✅ 已转换 {len(step1_format)} 条 benchmark 样本，保存至: {OUTPUT_FILE}")
