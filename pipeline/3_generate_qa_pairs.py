#python /root/pipeline/scripts/3_generate_qa_pairs.py
import json
import os
import random
from pathlib import Path
import logging
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import openai  # 确保你安装了 openai 包，并设置了 API Key
import anthropic
openai.api_key = os.getenv("OPENAI_API_KEY")  
openai.api_base = "https://api.lqqq.ltd/v1"
# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 常量定义
PROCESSED_DATA_DIR = Path("/root/pipeline/data/processed")
EVENT_DOCUMENTS_FILE = PROCESSED_DATA_DIR / "event_documents_new.json"
QA_PAIRS_FILE = PROCESSED_DATA_DIR / "qa_pairs_2.json"
SAMPLE_SIZE = 1200  # 生成问答对的样本数量
LOCAL_MODEL_PATH = "/root/pipeline/models/flan-t5-large"

QUESTION_TEMPLATES = [
    "What happened between {actor1} and {actor2} on {date} in {location}?",
    "What was the {action_desc} between {actor1} and {actor2} in {location} on {date}?",
    "Describe the event on {date} in {location} involving {actor1} and {actor2}.",
    "How did {actor1} interact with {actor2} on {date} in {location}?"
]

COMPLEX_QUESTION_TEMPLATES = [
    "What were the geopolitical implications of the event between {actor1} and {actor2} on {date} in {location}?",
    "Why might {actor1} have chosen to take the action against {actor2} in {location} on {date}?",
    "What does the event on {date} in {location} suggest about the relationship between {actor1} and {actor2}?",
    "What are possible motivations behind the actions of {actor1} during the event with {actor2} in {location}?",
    "What could be inferred about the strategic goals of {actor1} in this event involving {actor2} on {date}?"
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def load_event_documents():
    try:
        with open(EVENT_DOCUMENTS_FILE, 'r', encoding='utf-8') as f:
            events = json.load(f)
        logger.info(f"成功加载{len(events)}个事件文档")
        return events
    except Exception as e:
        logger.error(f"加载事件文档失败，错误: {e}")
        return []

def initialize_model():
    try:
        logger.info(f"从本地路径初始化T5模型: {LOCAL_MODEL_PATH}")

        if not os.path.exists(LOCAL_MODEL_PATH):
            logger.warning("本地模型路径不存在，开始下载...")
            ensure_dir(LOCAL_MODEL_PATH)
            tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
            model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")
            tokenizer.save_pretrained(LOCAL_MODEL_PATH)
            model.save_pretrained(LOCAL_MODEL_PATH)
            logger.info("模型下载并保存完成")
        else:
            tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
            model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_MODEL_PATH)
            logger.info("模型已从本地加载")

        return pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_length=512)
    except Exception as e:
        logger.error(f"初始化模型失败: {e}")
        return None

def generate_simple_qa_pairs(events, num_samples):
    logger.info("生成结构化简单问答对...")
    sampled = random.sample(events, min(num_samples, len(events)))
    qa_pairs = []
    for event in tqdm(sampled, desc="生成问答对"):
        try:
            props = {
                "actor1": event["actor1"]["name"],
                "actor2": event["actor2"]["name"],
                "date": event.get("date", "unknown date"),
                "action": event["action"]["root_desc"].lower(),
                "action_desc": event["action"]["root_desc"],
                "location": event["action"]["geo"].get("full_name", "an unknown location")
            }
            question = random.choice(QUESTION_TEMPLATES).format(**props)
            qa_pairs.append({
                "id": f"simple-{event['event_id']}",
                "question": question,
                "answer": event["description"],
                "event_id": event["event_id"],
                "source_url": event["source_url"],
                "document": event["description"],
                "type": "simple"
            })
        except Exception as e:
            logger.warning(f"跳过事件 {event.get('event_id', 'N/A')}，错误: {e}")
    return qa_pairs

def generate_complex_qa_pairs(events, qa_pipeline_unused, num_samples):
    logger.info("使用 GPT API 生成复杂问答对...")
    sampled = random.sample(events, min(num_samples, len(events)))
    qa_pairs = []

    for event in tqdm(sampled, desc="GPT生成复杂问答对"):
        try:
            props = {
                "actor1": event["actor1"]["name"],
                "actor2": event["actor2"]["name"],
                "date": event.get("date", "unknown date"),
                "action": event["action"]["root_desc"].lower(),
                "action_desc": event["action"]["root_desc"],
                "location": event["action"]["geo"].get("full_name", "an unknown location")
            }

            question = random.choice(COMPLEX_QUESTION_TEMPLATES).format(**props)

            system_prompt = (
                "You are a geopolitical analyst. Given a summary of a news event, "
                "provide a thoughtful, well-reasoned answer to the question. "
                "Avoid generic summaries and don't repeat the event description."
            )

            user_prompt = f"""Event Summary:
            {event['description']}

            Metadata:
            - Date: {props['date']}
            - Location: {props['location']}
            - Actor 1: {props['actor1']}
            - Actor 2: {props['actor2']}
            - Action: {props['action_desc']}

            Question:
            {question}

            Instructions:
            - Do not just restate the event.
            - Avoid vague answers like "This event has geopolitical significance."
            - Provide a meaningful, insightful answer about the summary in 2-4 sentences to enrich the summary.
            """

            # 调用 OpenAI Chat Completion
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",  # 或 gpt-3.5-turbo
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.6,
                max_tokens=300
            )

            answer = response["choices"][0]["message"]["content"].strip()

            if len(answer) < 10 or answer.lower() in event["description"].lower():
                logger.warning(f"跳过事件 {event['event_id']}，生成回答无效：{answer}")
                continue

            qa_pairs.append({
                "id": f"complex-{event['event_id']}",
                "question": question,
                "answer": answer,
                "event_id": event["event_id"],
                "source_url": event["source_url"],
                "document": event["description"],
                "type": "complex"
            })

        except Exception as e:
            logger.warning(f"跳过事件 {event.get('event_id', 'N/A')}，GPT生成失败，错误: {e}")

    return qa_pairs


def save_qa_pairs(qa_pairs):
    #保存问答对到JSON文件
    ensure_dir(PROCESSED_DATA_DIR)

    with open(QA_PAIRS_FILE, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    logger.info(f"问答对已保存到: {QA_PAIRS_FILE}")


def main():
    events = load_event_documents()
    if not events:
        return
    qa_pipeline = initialize_model()

    simple_qa_pairs = generate_simple_qa_pairs(events, SAMPLE_SIZE)
    complex_qa_pairs = generate_complex_qa_pairs(events, qa_pipeline, SAMPLE_SIZE )
    all_qa_pairs = simple_qa_pairs + complex_qa_pairs
    
    save_qa_pairs(all_qa_pairs)
    
    logger.info(f"问答对生成完成，共{len(all_qa_pairs)}对")

if __name__ == "__main__":
    main()