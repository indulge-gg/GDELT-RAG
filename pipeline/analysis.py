import json
import faiss
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from sentence_transformers import SentenceTransformer, CrossEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi
import matplotlib
import matplotlib.font_manager as fm
import os
matplotlib.rcParams['axes.unicode_minus'] = False    # 解决负号 '-' 显示为方块的问题
os.makedirs("pipeline/outputs", exist_ok=True)

# ---------- 配置 ----------
EMBED_MODELS = {
    "mpnet": {
        "model_path": "autodl-tmp/mpnet-base",
        "index_path": "pipeline/data/processed/event_index_bge-mpnet.faiss",
        "emb_path": "pipeline/data/processed/document_embeddings_mpnet.npy"
    },
    "bgem3": {
        "model_path": "pipeline/models/bge-m3",
        "index_path": "pipeline/data/processed/event_index_bgem3.faiss",
        "emb_path": "pipeline/data/processed/document_embeddings_bgem3.npy"
    },
    "multiqa": {
        "model_path": "autodl-tmp/multiqa",
        "index_path": "pipeline/data/processed/event_index_multiqa.faiss",
        "emb_path": "pipeline/data/processed/document_embeddings_multiqa.npy"
    },
    "bge-large": {
        "model_path": "autodl-tmp/bge-large",
        "index_path": "pipeline/data/processed/event_index_bge-large.faiss",
        "emb_path": "pipeline/data/processed/document_embeddings_bge-large.npy"
    }
}

RERANKER_PATH = "/root/pipeline/models/ms-marco-MiniLM-L6-v2"
TOP_K = 5

# ---------- 加载数据 ----------
with open("pipeline/data/processed/qa_pairs_2.json", "r", encoding="utf-8") as f:
    test_data = json.load(f)

with open("pipeline/data/processed/event_documents_new.json", "r", encoding="utf-8") as f:
    docs = json.load(f)

doc_id_list = [doc["event_id"] for doc in docs]
doc_texts = [doc["description"] for doc in docs]

# ---------- 初始化 reranker ----------
reranker = CrossEncoder(RERANKER_PATH)

# ---------- 主评估循环 ----------
all_results = {}

for embed_name, paths in EMBED_MODELS.items():
    print(f"\n========= 模型: {embed_name} =========")
    embed_model = SentenceTransformer(paths["model_path"])
    index = faiss.read_index(paths["index_path"])
    doc_embeddings = np.load(paths["emb_path"])

    recall_hits = 0
    mrr_total = 0
    type_stats = defaultdict(lambda: {"hit": 0, "total": 0, "mrr": 0})

    for item in tqdm(test_data):
        query = item["question"]
        true_event = item["event_id"]
        qtype = item.get("type", "unknown")

        query_vec = embed_model.encode([query])
        D, I = index.search(query_vec, TOP_K)

        retrieved_ids = [doc_id_list[i] for i in I[0]]
        candidates = [doc_texts[i] for i in I[0]]

        # rerank
        pairs = [[query, text] for text in candidates]
        rerank_scores = reranker.predict(pairs)
        rerank_sorted_idx = np.argsort(rerank_scores)[::-1]
        reranked_ids = [retrieved_ids[i] for i in rerank_sorted_idx]

        # metrics
        hit = true_event in reranked_ids
        rank = reranked_ids.index(true_event) + 1 if hit else 0
        if hit:
            recall_hits += 1
            mrr_total += 1 / rank
            type_stats[qtype]["hit"] += 1
            type_stats[qtype]["mrr"] += 1 / rank
        type_stats[qtype]["total"] += 1

    recall = recall_hits / len(test_data)
    mrr = mrr_total / len(test_data)

    all_results[embed_name] = {
        "Recall@5": recall,
        "MRR": mrr,
        "by_type": {}
    }

    for qtype, stat in type_stats.items():
        hit, total, mrr_val = stat["hit"], stat["total"], stat["mrr"]
        r = hit / total if total else 0
        m = mrr_val / total if total else 0
        all_results[embed_name]["by_type"][qtype] = {"Recall@5": r, "MRR": m}

# ---------- 可视化 ----------

def plot_line_chart(all_results):
    labels = list(all_results.keys())
    recall_scores = [all_results[name]["Recall@5"] for name in labels]
    mrr_scores = [all_results[name]["MRR"] for name in labels]

    plt.figure(figsize=(10, 5))
    plt.plot(labels, recall_scores, marker='o', label="Recall@5")
    plt.plot(labels, mrr_scores, marker='o', label="MRR")
    plt.title("Overall Model Evaluation")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("pipeline/outputs/line_chart.png", dpi=300)
    plt.show()

def plot_bar_chart_by_type(all_results, metric="Recall@5"):
    import numpy as np
    import matplotlib.pyplot as plt

    query_types = list(next(iter(all_results.values()))["by_type"].keys())
    model_names = list(all_results.keys())
    num_models = len(model_names)
    bar_width = 0.15
    x = np.arange(len(query_types))

    plt.figure(figsize=(12, 6))

    for i, model in enumerate(model_names):
        values = [all_results[model]["by_type"].get(qtype, {}).get(metric, 0) for qtype in query_types]
        bars = plt.bar(x + i * bar_width, values, width=bar_width, label=model)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.01,
                f"{height:.2f}",
                ha='center',
                va='bottom',
                fontsize=8
            )

    plt.xticks(x + bar_width * (num_models - 1) / 2, query_types, fontsize=10)
    plt.ylim(0, 1.05)
    plt.ylabel(metric)
    plt.title(f"{metric} by Query Type")
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"pipeline/outputs/bar_chart_{metric}.png", dpi=300)
    plt.show()


plot_line_chart(all_results)
plot_bar_chart_by_type(all_results, metric="Recall@5")
plot_bar_chart_by_type(all_results, metric="MRR")

