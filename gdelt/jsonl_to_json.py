#/root/gdelt/jsonl_to_json.py
import json
import jsonlines

input_file = "/root/gdelt/qa_output/llama_all.jsonl"
output_file = "/root/gdelt/qa_output/llama_all.json"

data = []

with jsonlines.open(input_file) as reader:
    for obj in reader:
        data.append(obj)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"✅ 已保存为标准 JSON 文件：{output_file}")
