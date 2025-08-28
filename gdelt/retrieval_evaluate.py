#python /root/gdelt/retrieval_evaluate.py --file /root/gdelt/output/bge-m3_retrieval_test_all.json
#python /root/gdelt/retrieval_evaluate.py --file gdelt/output/bge-reranker-large_retrieval_test_all.json
import os
import json
import glob
import argparse
import csv

def calculate_metrics(retrieved_lists, gold_lists):
    hits_at_10_count = 0
    hits_at_4_count = 0
    map_at_10_list = []
    mrr_list = []
    detailed_results = []

    for idx, (retrieved, gold) in enumerate(zip(retrieved_lists, gold_lists)):
        hits_at_10_flag = False
        hits_at_4_flag = False
        average_precision_sum = 0
        first_relevant_rank = None
        find_gold = []

        # 预处理去空格换行
        gold = [item.replace(" ", "").replace("\n", "") for item in gold]
        retrieved = [item.replace(" ", "").replace("\n", "") for item in retrieved]

        query_result = {
            "query_index": idx,
            "hits@10": False,
            "hits@4": False,
            "first_hit_rank": None,
            "retrieved": retrieved,
            "gold": gold,
        }

        for rank, retrieved_item in enumerate(retrieved[:10], start=1):
            if any(gold_item in retrieved_item for gold_item in gold):
                if first_relevant_rank is None:
                    first_relevant_rank = rank
                    query_result["first_hit_rank"] = rank
                if rank <= 10:
                    hits_at_10_flag = True
                    query_result["hits@10"] = True
                if rank <= 4:
                    hits_at_4_flag = True
                    query_result["hits@4"] = True
                count = 0
                for gold_item in gold:
                    if gold_item in retrieved_item and gold_item not in find_gold:
                        count += 1
                        find_gold.append(gold_item)
                precision_at_rank = count / rank
                average_precision_sum += precision_at_rank

        # 更新统计
        hits_at_10_count += int(hits_at_10_flag)
        hits_at_4_count += int(hits_at_4_flag)
        map_at_10_list.append(average_precision_sum / min(len(gold), 10))
        mrr_list.append(1 / first_relevant_rank if first_relevant_rank else 0)
        detailed_results.append(query_result)

    # 总体指标
    hits_at_10 = hits_at_10_count / len(gold_lists)
    hits_at_4 = hits_at_4_count / len(gold_lists)
    map_at_10 = sum(map_at_10_list) / len(gold_lists)
    mrr_at_10 = sum(mrr_list) / len(gold_lists)

    return {
        'Hits@10': hits_at_10,
        'Hits@4': hits_at_4,
        'MAP@10': map_at_10,
        'MRR@10': mrr_at_10,
    }, detailed_results

def main_eval(file_name):
    print(f'For file: {file_name}')
    with open(file_name, 'r') as file:
        data = json.load(file)

    retrieved_lists = []
    gold_lists  = []
    for d in data:
        if d.get('question_type') == 'null_query':
            continue
        retrieved = [m['event_id'] if 'event_id' in m else m['text'] for m in d['retrieval_list']]
        gold = d['gold_list']
        retrieved_lists.append(retrieved)
        gold_lists.append(gold)

    metrics, details = calculate_metrics(retrieved_lists, gold_lists)

    # 打印评估结果
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    print('-' * 20)

    # 保存详细错误文件
    detail_save_path = file_name.replace('.json', '_detailed_eval.json')
    with open(detail_save_path, "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)
    print(f"Detailed results saved to: {detail_save_path}")

    return os.path.basename(file_name), metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluation script for retrieval outputs.")
    parser.add_argument('--file', type=str, required=False, help='Specific file path')
    parser.add_argument('--path', type=str, required=False, default="output", help='Folder path')
    args = parser.parse_args()

    all_results = []

    if args.file:
        print(f"Evaluate single file: {args.file}")
        fname, metrics = main_eval(args.file)
        all_results.append((fname, metrics))
    else:
        path = args.path
        json_files = glob.glob(os.path.join(path, '*.json'))
        print(f"Evaluate all JSON files in folder: {path}")
        for file in json_files:
            fname, metrics = main_eval(file)
            all_results.append((fname, metrics))

    # 保存总评估到CSV
    if all_results:
        csv_save_path = os.path.join(args.path, "/root/gdelt/output/retrieval_eval_summary.csv")
        with open(csv_save_path, "w", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Filename", "Hits@10", "Hits@4", "MAP@10", "MRR@10"])
            for fname, metrics in all_results:
                writer.writerow([fname, metrics["Hits@10"], metrics["Hits@4"], metrics["MAP@10"], metrics["MRR@10"]])
        print(f"✅ All results saved to {csv_save_path}")
