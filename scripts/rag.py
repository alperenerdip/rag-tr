import os
import json
import redis
import logging
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field
from scripts.retrieval import retrieve
from datetime import datetime
from scripts.intent import get_intent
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

class Answer(BaseModel):
    answer: str = Field(description="Kullanıcının sorusunun yanıtı")
    source_infos: str | None = Field(description="Yanıtı vermene yardımcı olan kaynak adları ve başlıkları. Başlık yok ise sayfa numarası. Örneğin: 'file_name.pdf, 3' veya 'file_name, 3.1 Baslık Adı' şeklinde oluştur. Cevabı verebilecek bilgiler gelmediyse 'None'")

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
        
def create_log(user_name, session_id, user_prompt, retrieves, tool_retrieves, model_answer, model_tool_args, prompt_type, merged_prompt, input_tokens, output_tokens):
    time = datetime.now()
    day, min = time.strftime("%Y-%m-%d"), time.strftime("%H:%M:%S")

    folder_path = f"logs/{day}"
    file_path = f"{folder_path}/{session_id}.jsonl"
    os.makedirs("/logs", exist_ok=True)
    os.makedirs(folder_path, exist_ok=True)
   
    keys = ("created_at", "user_name", "user_prompt", "prompt_type", "merged_prompt", "input_tokens", "output_tokens", "retrieves", "model_args", "tool_retrieves", "model_answer")
    values = (min, user_name, user_prompt, prompt_type, merged_prompt, input_tokens, output_tokens, retrieves, model_tool_args, tool_retrieves, model_answer)
    
    log = dict(zip(keys, values))
    json_log = json.dumps(log, ensure_ascii=False, indent=2)
    
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(f"{json_log}\n")

def get_parent(retrieves: list):
    parent_ids = set([ret.get("parent_id") for ret in retrieves])
    parent_chunks = [r.hgetall(id) for id in parent_ids]
    
    return parent_chunks
    
def query_routing(user_prompt, prompt_key):
    prompt_type = get_intent(user_prompt)
    print(f"USER PROMPT: {user_prompt}\nINTENT: {prompt_type}")
    
    if not r.exists(prompt_key):
        prompt_type = "new_topic"
        
    match prompt_type:
        case "casual":
            input_list = [{"role": "user", "content": user_prompt}]
            return input_list, "casual", [], ""
        
        case "new_topic":
            retrieves = retrieve(Query(prompt=user_prompt))
            parent_retrieves = get_parent(retrieves)
            query = f"### Kullanıcının sorusu: {user_prompt}\n### Kaynaktan gelen bilgiler: {parent_retrieves}"
            input_list = [{"role": "user", "content": query}]
            return input_list, "new_topic", parent_retrieves, ""
        
        case "followup":
            history = r.lrange(prompt_key, 0, -1)
            topic_list = []
            for t in history:
                text = json.loads(t)
                if "new_topic" in text:
                    topic_list.append(text.get("new_topic"))
                    
            last_topic = topic_list[-1]
            new_prompt = last_topic + " " + user_prompt
            retrieves = retrieve(Query(prompt=new_prompt))
            parent_retrieves = get_parent(retrieves)
            query = f"### Kullanıcının sorusu: {user_prompt}\n### Kaynaktan gelen bilgiler: {parent_retrieves}"
            input_list = [{"role": "user", "content": query}]
            return input_list, "followup", parent_retrieves, new_prompt
                
def final_input(session_id: str, input_list: list):
    chat_key = f"chat:{session_id}"
    
    if r.exists(chat_key):
        chat_history = [json.loads(m) for m in r.lrange(chat_key, 0, -1)]
        merged_list = chat_history + input_list
        return merged_list
    
    return input_list

def save_turn(session_id: str, user_name: str, chat_list: list, prompt: str, prompt_type: str):
    session_key = f"session:{session_id}"
    chat_key = f"chat:{session_id}"
    prompt_key = f"prompt:{session_id}"
    
    if not r.exists(session_key):
        time = datetime.now()
        r.hset(session_key, mapping={"user_name": user_name, "created_at": str(time)})
        r.expire(session_key, 3600)
    
    r.rpush(chat_key, *[json.dumps(text, ensure_ascii=False) for text in chat_list])
    r.expire(chat_key, 3600, True)
    
    prompt_n_type = json.dumps({prompt_type: prompt}, ensure_ascii=False)
    r.rpush(prompt_key, prompt_n_type)
    r.expire(prompt_key, 3600, True)
    
def model_call(input_list):
    arg, tool_call = "", []
    try:
        with client.responses.stream(
            model=model,
            tools=tools,
            instructions=instruction_1,
            input=input_list,
            text_format=Answer,
            store=False,
            truncation="auto"
        ) as stream:
            new_list = [] 
            for event in stream:
                if event.type == "response.refusal.delta":
                    yield event.delta, "error"
                elif event.type == "error":
                    raise RuntimeError(event.message)
                elif event.type == "response.output_text.delta":
                    tool_needed = False
                    yield event.delta, "delta"
                if event.type == "response.function_call_arguments.done":
                    response = stream.get_final_response().output
                    for item in response:
                        new_list.append(item)
                        if item.type == "function_call":
                            tool_needed = True
                            call_id = item.call_id
                            arg = json.loads(item.arguments)
                            tool_call = get_parent(retrieve(Query(**arg)))
                            tool_result = json.dumps(tool_call, ensure_ascii=False)
                            fco = [{"type": "function_call_output", "call_id": call_id, "output": tool_result}]
                    input_list += new_list + fco
                    
        if tool_needed:
            with client.responses.stream(
                model=model,
                instructions=instruction_2,
                input=input_list,
                text_format=Answer,
                store=False,
                truncation="auto"
                ) as stream:
                    for event in stream:
                        if event.type == "response.output_text.delta":
                            yield event.delta, "delta"
                        elif event.type == "response.refusal.delta":
                            yield event.delta, "error"
                        elif event.type == "error":
                            raise RuntimeError(event.message)
                            
        final_response = stream.get_final_response()
        yield final_response, "final", arg, tool_call
                
    except Exception as e:
        yield str(e), "error"

def check_rate_limit(body: Chat):
    RATE_LIMIT = 15
    rate = r.incr(body.user_name)
    if rate > RATE_LIMIT:
        ttl = r.ttl(body.user_name)
        raise HTTPException(status_code=429, detail="Too many request", headers={"Retry-After": str(ttl+1)})
    if rate == 1:
        r.expire(body.user_name, 10*60)
    
@router.post("/rag", response_class=EventSourceResponse)
def rag(body: Chat, _=Depends(check_rate_limit)):
    prompt_key = f"prompt:{body.session_id}"
    try:
        input_list, prompt_type, retrieves, merged_prompt = query_routing(body.query.prompt, prompt_key)
        input = final_input(body.session_id, input_list)
        model_response = model_call(input)
        for rs in model_response:
            if "delta" in rs:
                event, _ = rs
                yield ServerSentEvent(raw_data=event, event="token")
            elif "final" in rs:
                final_response, _, arg, tool_retrieves = rs
                final_answer = final_response.output_parsed
                yield ServerSentEvent(data=final_answer, event="final")
            elif "error" in rs:
                err, _ = rs
                yield ServerSentEvent(raw_data=err, event="error")
            
        yield ServerSentEvent(raw_data="[DONE]", event="done")
                
    except Exception as e:
        yield ServerSentEvent(raw_data=str(e), event="error")
    
    finally:
        try:
            input_tokens = final_response.usage.input_tokens
            output_tokens = final_response.usage.output_tokens
            fans = final_answer.model_dump()
            chat_list = [{"role": "user", "content": body.query.prompt}]
            chat_list.append({"role": "assistant", "content": final_answer.answer})
            save_turn(body.session_id, body.user_name, chat_list, body.query.prompt, prompt_type)
            create_log(body.user_name, body.session_id, body.query.prompt, retrieves, tool_retrieves, fans, arg, prompt_type, merged_prompt, input_tokens, output_tokens)
            
        except Exception as e:
            logging.exception(e)