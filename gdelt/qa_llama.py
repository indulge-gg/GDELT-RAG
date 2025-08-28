#/root/gdelt/qa_llama.py
import json
import jsonlines
import torch
import os
from util import rm_file,save_list_to_json
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer,GenerationConfig
torch.set_default_dtype(torch.float32) 

model_name = "/root/autodl-tmp/Llama-3-8B-Instruct"
save_file = f'gdelt/qa_output/llama_all.jsonl'

model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

prefix = "Below is a question followed by some context from different sources. Please answer the question based on the context. The answer to the question is a word or entity. If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation."

# toy_data/voyage-02_rerank_retrieval_test.json is a file saved the last step (retrieve).
with open('/root/gdelt/toy_data/step1_data_all.json', 'r') as file:
    doc_data = json.load(file)

def query_bot(
        messages,
        temperature=0.2,
        max_new_tokens=256,
        summarize=False,
        **kwargs,
):
    tokenizer.pad_token = tokenizer.eos_token

    # 生成 token 和 attention_mask
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": messages}],
        return_tensors="pt",
        return_dict=True,
        padding=True  
    )

    input_ids = tokens.input_ids.to(model.device)
    attention_mask = tokens.attention_mask.to(model.device)
    generation_config = GenerationConfig(
        do_sample=True,
        temperature=temperature,
        **kwargs,
    )

    with torch.no_grad():
        generation_output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
            max_new_tokens=max_new_tokens,
        )

    output = tokenizer.decode(generation_output.sequences[0], skip_special_tokens=True)
    response = output.split("[/INST]")[-1].strip()

    if summarize:
        summary_prompt = (
            f"{full_response}\n\n"
                    "In just a few words, what is the main answer to the question above?"
                    " Avoid repeating the date and location unless essential."
        )
        return query_bot(summary_prompt, summarize=False, temperature=0.3)

    return response


save_list = []
fail_list = []
prefix_map = {
    "hybrid": "You are a multi-hop reasoner. Read multiple documents and synthesize a coherent answer.",
    "simple": "You are an assistant answering event-based questions concisely.",
    "complex": "You are a helpful assistant answering user questions.",
    "default": "You are an assistant answering user questions concisely."  
}

# 读取之前生成的结果
existing_queries = set()
if os.path.exists(save_file):
    with jsonlines.open(save_file, mode='r') as reader:
        for obj in reader:
            existing_queries.add(obj['query'])

# 开始处理
with jsonlines.open(save_file, mode='a') as writer:  
    for idx, d in enumerate(tqdm(doc_data)):
        if d['query'] in existing_queries:
            continue  # 跳过已处理

        try:
            qtype = d.get("question_type", "default")
            prefix = prefix_map.get(qtype, prefix_map["default"])

            retrieval_list = d.get("retrieval_list", [])
            context = "\n".join(e.get("text", "") for e in retrieval_list)

            prompt = (
                f"{prefix}\n\n"
                f"Question: {d['query']}\n\n"
                f"Context:\n\n{context}\n\n"
                "Answer concisely and naturally. If the answer is unclear, say 'Insufficient information'."
            )

             # 生成 Prompt

            prompt = (
                f"The user asked: {d['query']}\n\n"
                f"The context is:\n{context}\n\n"
                "From the above, extract the most relevant event that answers the user's question. "
                "Summarize it in two to three concise sentences, answering: when, where, what happened, and the emotional tone. "
                "Follow this example format:\n\n"
                "\"On [date], [actor1] from [country1] [action] towards [actor2] from [country2] in [location]. "
                "The event carried a [tone] tone.\"\n\n"
                "Only return the rewritten sentence."
            )

            # 获取模型输出
            model_response = query_bot(prompt, summarize=False, temperature=0.3)
            final_answer = model_response.split("\n")[-1].strip().strip("\"")

            result = {
                "query": d['query'],
                "prompt": prompt,
                "model_answer": final_answer, 
                "gold_answer": d['answer'],
                "question_type": qtype,
                "gold_list": d.get("gold_list", [])
            }

            writer.write(result)

        except Exception as e:
            print(f"❌ [Q#{idx}] 出错: {e}")
            fail_list.append({
                "index": idx,
                "query": d.get("query", ""),
                "error": str(e)
            })

# 失败日志
fail_log = save_file.replace(".jsonl", "_failures.json")
if fail_list:
    with open(fail_log, "w", encoding="utf-8") as f:
        json.dump(fail_list, f, ensure_ascii=False, indent=2)
    print(f" 有 {len(fail_list)} 条失败，记录至 {fail_log}")

print(f"全部完成，已增量写入 {save_file}")