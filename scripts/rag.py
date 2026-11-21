import os
import json
import redis
import mau
import numpy as np
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from pydantic import BaseModel, Field
from retrieve import retrieve
from datetime import datetime
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
R_PORT = os.getenv("R_PORT")

r = redis.Redis(host="localhost", port=R_PORT, decode_responses=True)
router = APIRouter()
client = OpenAI(api_key=API_KEY)

instruction_1 = """Sen RAG mimarisine bağlı bir ajansın. Görevin; kullanıcının sorusuna, vektör veri tabanından gelen bilgiler aracılığıyla yanıt vermek. 
'retrieve' tool'unu sadece bağlam yetersiz ise kullan. Kullanıcının tam olarak sorusuna cevap olacak şekilde yanıt oluştur. 
Eksik veya fazlası değil. 'retrieve' tool için arguments oluşturma adımları: 1. kullanıcının neyi öğrenmek istediğini anla. 2. gereksiz ve gürültü içeren kelimeler KULLANMADAN
kısa ve net bir şekilde arguments oluştur. 3. oluşturduğun arguments LLM modeline gitmiyor bu yüzden cümle kurmana ve soru kipi, zamir, kullanıcı bilgisi vermene gerek yok.
4. anahtar kelimelerin türkçesi ve ingilizcesini birlikte kullan. kaynakta her zaman kullanıcının yazdığı dilde geçmiyor olabilir"""
instruction_2 = "'retrieve' tool'undan gelen bilgilere göre kullanıcının sorusuna net ve anlaşılabilir bir yanıt ver. Eğer bilgiler soruya yanıt vermen için yeterli değilse 'answer' alanında bunu kısaca açıkla."
model = "gpt-6-luna"

class Query(BaseModel):
    prompt: str
    
class Chat(BaseModel):
    query: Query
    user_name: str
    session_id: str

class Response(BaseModel):
    answer: str = Field(description="Kullanıcının sorusunun yanıtı")
    source: str | None = Field(description="Yanıtı vermene yardımcı olan kaynak adı. Cevabı verebilecek bilgiler gelmediyse 'None'")
    page_no: int | None = Field(description="Kaynağın sayfa numarası. Cevabı verebilecek bilgiler gelmediyse 'None'")

tools = [
    {
        "type": "function",
        "name": "retrieve",
        "strict": True,
        "description": "Kullanıcının sorusuna yanıt vermek için gerekli bilgileri getirir.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Kullanıcının sorusu",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
]
        
def create_log(user_name, session_id, user_prompt, retrieves, tool_retrieves, model_answer, model_tool_args, similar_prompts):
    time = datetime.now()
    day, min = time.strftime("%Y-%m-%d"), time.strftime("%H:%M:%S")

    folder_path = f"../logs/{day}"
    file_path = f"{folder_path}/{session_id}.jsonl"
    os.makedirs("../logs", exist_ok=True)
    os.makedirs(folder_path, exist_ok=True)
   
    keys = ("created_at", "user_name", "user_prompt", "similar_prompts", "retrieves", "model_args", "tool_retrieves", "model_answer")
    values = (min, user_name, user_prompt, similar_prompts, retrieves, model_tool_args, tool_retrieves, model_answer)
    
    log = dict(zip(keys, values))
    json_log = json.dumps(log, ensure_ascii=False, indent=2)
    
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(f"{json_log}\n")

def get_similar_prompts(prompt_history: list[str], last_prompt: str) -> str:
    THRESHOLD = 0.84
    emb_last_prompt = next(mau.dense_model.query_embed(last_prompt))
    emb_prompt_history = list(mau.dense_model.query_embed(prompt_history))

    np_last_prompt = np.array([emb_last_prompt])
    np_prompt_history = np.array(emb_prompt_history)
    
    logits = np_last_prompt @ np.transpose(np_prompt_history)
        
    similar_indexes = []
    for idx, logit in enumerate(logits):
        if (logit >= THRESHOLD).any():
            similar_indexes.append(idx)
    
    if len(similar_indexes) > 0:
        new_query_list = [prompt_history[i] for i in similar_indexes]
        new_query_list.append(last_prompt)
        return " ".join(new_query_list)
    
    return last_prompt

def generate_input(session_id: str, user_prompt: str) -> list:
    chat_key = f"chat:{session_id}"
    prompt_key = f"prompt:{session_id}"
    
    if r.exists(chat_key):
        prompt_history = r.lrange(prompt_key, -20, -1) 
        chat_history = [json.loads(m) for m in r.lrange(chat_key, -20, -1)]
        similar_prompts = get_similar_prompts(prompt_history, user_prompt)
        retrieves = retrieve(Query(prompt=similar_prompts))
        query = f"### Kullanıcının sorusu: {user_prompt}\n### Kaynaktan gelen bilgiler: {retrieves}"
        input_list = [{"role": "user", "content": query}]
        merged_list = chat_history + input_list
        return merged_list, retrieves, similar_prompts

    retrieves = retrieve(Query(prompt=user_prompt))
    query = f"### Kullanıcının sorusu: {user_prompt}\n### Kaynaktan gelen bilgiler: {retrieves}"
    input_list = [{"role": "user", "content": query}]
    return input_list, retrieves, ""

def save_turn(session_id: str, user_name: str, chat_list: list, prompt: str):
    session_key = f"session:{session_id}"
    chat_key = f"chat:{session_id}"
    prompt_key = f"prompt:{session_id}"
    
    if not r.exists(session_key):
        time = datetime.now()
        r.hset(session_key, mapping={"user_name": user_name, "created_at": str(time)})
        r.expire(session_key, 3600)
    
    r.rpush(chat_key, *[json.dumps(text, ensure_ascii=False) for text in chat_list])
    r.expire(chat_key, 3600, True)
        
    r.rpush(prompt_key, prompt)
    r.expire(prompt_key, 3600, True) # nx yani Not eXists true yapıyoruz. yoksa expire veriyor. varsa ellemiyor.
    
def model_call(input_list):
    try:
        first_response = client.responses.parse(
            model=model,
            tools=tools,
            instructions=instruction_1,
            input=input_list,
            text_format=Response,
            store=False,
            truncation="auto"
        )
        new_list = []
        for item in first_response.output:
            new_list.append(item)
            if item.type == "function_call":
                arg = json.loads(item.arguments)
                call_id = item.call_id
            elif item.type == "message":
                output = first_response.output_parsed
                cached_tokens = first_response.usage.input_tokens_details.cached_tokens
                input_tokens = first_response.usage.input_tokens
                print(f"Toplam input token (geçmiş + şimdi): {input_tokens}")
                print(f"Tool kullanılmadı. Cached tokens sayısı: {cached_tokens}")
                return output, [], ""
        
        tool_call = retrieve(Query(**arg))
        tool_results = json.dumps(tool_call, ensure_ascii=False)
        fco = [{"type": "function_call_output", "call_id": call_id, "output": tool_results}]
        input_list += new_list + fco
        
        second_response = client.responses.parse(
            model=model,
            instructions=instruction_2,
            input=input_list,
            text_format=Response,
            store=False,
            truncation="auto"
        )
        
        output = second_response.output_parsed
        cached_tokens = second_response.usage.input_tokens_details.cached_tokens
        input_tokens = second_response.usage.input_tokens
        print(f"Toplam input token (geçmiş + şimdi): {input_tokens}")
        print(f"Tool kullanıldı. Cached tokens sayısı: {cached_tokens}")
        return output, tool_call, arg
    
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Bir şeyler ters gitti. {e}")

def check_rate_limit(body: Chat):
    RATE_LIMIT = 15
    rate = r.incr(body.user_name)
    if rate > RATE_LIMIT:
        ttl = r.ttl(body.user_name)
        raise HTTPException(status_code=429, detail="Too many request", headers={"Retry-After": str(ttl+1)})
    if rate == 1:
        r.expire(body.user_name, 10*60)
    
@router.post("/rag")
def rag(body: Chat, bg_task: BackgroundTasks, _=Depends(check_rate_limit)):
    try: 
        input_list, retrieves, similar_prompts = generate_input(body.session_id, body.query.prompt)
        with open("../logs/cache_test.txt", "a", encoding="utf-8") as f:
            log = json.dumps(input_list, ensure_ascii=False, indent=2)
            f.write(f"{log}\n")
        response, tool_retrieves, args = model_call(input_list)
        chat_list = [{"role": "user", "content": body.query.prompt}]
        chat_list.append({"role": "assistant", "content": response.answer})
        save_turn(body.session_id, body.user_name, chat_list, body.query.prompt)
        
        bg_task.add_task(create_log, body.user_name, body.session_id, body.query.prompt, retrieves, tool_retrieves, response.answer, args, similar_prompts)
        return response
    
    except HTTPException:
        raise
    
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{e}")