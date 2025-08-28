# pipeline/scripts/false_negative_analysis.py
# 分析基准集中没有检索到 ground-truth 的 QA 对及其原因

import json
from pathlib import Path
import logging

BENCHMARK_FILE = Path("/root/pipeline/data/benchmark_2.json")
QA_PAIRS_FILE = Path("/root/pipeline/data/processed/qa_pairs_all.json")
EVENT_DOCUMENTS_FILE = Path("/root/pipeline/data/processed/event_documents_new.json")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("false_negative_analysis")

def load_data():
    benchmark = json.load(open(BENCHMARK_FILE, encoding='utf-8'))
    qa_pairs = {item["id"]: item for item in json.load(open(QA_PAIRS_FILE, encoding='utf-8'))}
    events = {item["event_id"]: item for item in json.load(open(EVENT_DOCUMENTS_FILE, encoding='utf-8'))}
    return benchmark, qa_pairs, events

def find_false_negatives(benchmark, qa_pairs, events):
    fn_cases = []
    for item in benchmark:
        gt_id = item["ground_truth_document_id"]
        retrieved_ids = [doc["document_id"] for doc in item["retrieved_documents"]]

        if gt_id not in retrieved_ids:
            qa = qa_pairs.get(item["id"], {})
            gt_doc = events.get(gt_id, {})
            fn_cases.append({
                "id": item["id"],
                "question": item["question"],
                "expected_doc_id": gt_id,
                "expected_doc_excerpt": gt_doc.get("description", "")[:300],
                "retrieved_doc_ids": retrieved_ids,
                "retrieved_excerpt_0": item["retrieved_documents"][0]["text"][:300] if item["retrieved_documents"] else "",
                "answer": item["answer"]
            })
    return fn_cases

def report_fn_summary(fn_cases):
    logger.info(f"❌ 未命中 ground-truth 的问答对数: {len(fn_cases)}")
    if fn_cases:
        logger.info("示例:")
        sample = fn_cases[0]
        print("\n🟡 问题:", sample["question"])
        print("🔹 正确答案文档节选:", sample["expected_doc_excerpt"]) #文段中选取最相近的
        print("🔸 实际检索Top-1文档节选:", sample["retrieved_excerpt_0"])
        print("📌 用户答案:", sample["answer"]) #ground truth

def save_fn_cases(fn_cases):
    path = BENCHMARK_FILE.parent / "false_negatives.json"
    json.dump(fn_cases, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    logger.info(f"已保存未召回样本到: {path}")

def main():
    benchmark, qa_pairs, events = load_data()
    fn_cases = find_false_negatives(benchmark, qa_pairs, events)
    report_fn_summary(fn_cases)
    save_fn_cases(fn_cases)

if __name__ == '__main__':
    main()
