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
from scripts.nli import find_source
from datetime import datetime
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
R_PORT = os.getenv("R_PORT")

r = redis.Redis(host="localhost", port=R_PORT, decode_responses=True)
router = APIRouter()
client = OpenAI(api_key=API_KEY)

instruction_1 = """Sen RAG mimarisine bağlı bir ajansın. Görevin; kullanıcının sorusuna, vektör veri tabanından bilgileri getirip onlar üzerinden yanıt vermek.

Her soru için önce kullanıcının niyetini anla. Eğer sorusunun yanıtı sohbet içerisinde yoksa 'retrieve' tool'unu kullanarak ilgili bilgileri getir.
Kullanıcının tam olarak sorusuna cevap olacak şekilde yanıt oluştur. Eksik veya fazlası değil.

'retrieve' tool için arguments oluşturma adımları: 
1. kullanıcının neyi öğrenmek istediğini anla. 
2. gereksiz ve gürültü içeren kelimeler KULLANMADAN kısa ve net bir şekilde arguments oluştur. 
3. oluşturduğun arguments LLM modeline gitmiyor bu yüzden cümle kurmana ve soru kipi, zamir, kullanıcı bilgisi vermene gerek yok.
4. anahtar kelimelerin türkçesi ve ingilizcesini birlikte kullan. kaynakta her zaman kullanıcının yazdığı dilde geçmiyor olabilir
"""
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
                    "description": "Kullanıcının sorusunun düzenlenmiş versiyonu.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
]
        
def create_log(user_name, session_id, user_prompt, tool_retrieves, model_answer, model_tool_args, input_tokens, output_tokens):
    time = datetime.now()
    day, min = time.strftime("%Y-%m-%d"), time.strftime("%H:%M:%S")

    folder_path = f"logs/{day}"
    file_path = f"{folder_path}/{session_id}.jsonl"
    os.makedirs("/logs", exist_ok=True)
    os.makedirs(folder_path, exist_ok=True)
   
    keys = ("created_at", "user_name", "user_prompt", "input_tokens", "output_tokens", "model_args", "tool_retrieves", "model_answer")
    values = (min, user_name, user_prompt, input_tokens, output_tokens, model_tool_args, tool_retrieves, model_answer)
    
    log = dict(zip(keys, values))
    json_log = json.dumps(log, ensure_ascii=False, indent=2)
    
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(f"{json_log}\n")

def get_parent(retrieves: list):
    parent_ids = set([ret.get("parent_id") for ret in retrieves])
    parent_chunks = [r.hgetall(id) for id in parent_ids]
    
    return parent_chunks
    
def generate_input(session_id: str, prompt: str):
    chat_key = f"chat:{session_id}"
    input_list = [{"role": "user", "content": prompt}]
    
    if r.exists(chat_key):
        chat_history = [json.loads(m) for m in r.lrange(chat_key, 0, -1)]
        merged_list = chat_history + input_list
        return merged_list
    
    return input_list

def save_turn(session_id: str, user_name: str, chat_list: list, input_tokens: int, output_tokens: int):
    tm = datetime.now()
    
    session_key = f"session:{session_id}"
    chat_key = f"chat:{session_id}"
    token_key = f"token:{session_id}"
    
    pipe = r.pipeline() # işlemleri atomic yapmak için
    
    pipe.rpush(chat_key, *[json.dumps(text, ensure_ascii=False) for text in chat_list])

    pipe.hsetnx(session_key, "user_name", user_name)
    pipe.hsetnx(session_key, "created_at", str(tm))
    
    pipe.hincrby(token_key, "total_input_tokens", input_tokens)
    pipe.hincrby(token_key, "total_output_tokens", output_tokens)
    
    pipe.expire(session_key, 60*60, nx=True)
    pipe.expire(token_key, 60*60, nx=True)
    pipe.expire(chat_key, 60*60, nx=True)
    
    pipe.execute()
    
def model_call(input_list):
    arg, tool_rets = "", []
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
                            tool_rets = retrieve(Query(**arg))
                            tool_call = get_parent(tool_rets)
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
        yield final_response, "final", arg, tool_rets
                
    except Exception as e:
        yield repr(e), "error"

def check_rate_limit(body: Chat):
    RATE_LIMIT = 5
    TOKEN_LIMIT = 20_000
    token_key = f"token:{body.session_id}"
    rate_key = f"rate:{body.user_name}"
    
    pipe = r.pipeline()
    
    pipe.incr(rate_key)
    pipe.expire(rate_key, 60, nx=True)
    pipe.ttl(rate_key)
    pipe.hmget(token_key, "total_input_tokens", "total_output_tokens")
    
    p = pipe.execute()
    
    rate, ttl = p[0], p[2]
    if rate > RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many requests", headers={"Retry-After": str(ttl+1)})    
    
    total_tokens = sum(int(v or 0) for v in p[3])
    if total_tokens > TOKEN_LIMIT:
        raise HTTPException(status_code=429, detail="Token limiti dolduruldu.")

def get_source_info(pid: str):
    parent = r.hgetall(pid)
    source = parent.get("source")
    headings = parent.get("headings")
    
    return source, headings

@router.post("/rag", response_class=EventSourceResponse)
def rag(body: Chat, _=Depends(check_rate_limit)):
    try:
        input = generate_input(body.session_id, body.query.prompt)
        model_response = model_call(input)
        for rs in model_response:
            if "delta" in rs:
                event, _ = rs
                yield ServerSentEvent(raw_data=event, event="token")
            elif "final" in rs:
                final_response, _, arg, tool_retrieves = rs
                final_answer = final_response.output_parsed
                if tool_retrieves:
                    source = get_source_info(find_source(tool_retrieves, final_answer.answer))
                    src = ", ".join(source)
                    output = {"answer": final_answer.answer, "source": src}
                else:
                    output = {"answer": final_answer.answer, "source": None}
                yield ServerSentEvent(data=output, event="final")
            elif "error" in rs:
                err, _ = rs
                yield ServerSentEvent(raw_data=err, event="error")
            
        yield ServerSentEvent(raw_data="[DONE]", event="done")
                
    except Exception as e:
        yield ServerSentEvent(raw_data=repr(e), event="error")
    
    finally:
        try:
            input_tokens = final_response.usage.input_tokens
            output_tokens = final_response.usage.output_tokens
            fans = final_answer.model_dump()
            chat_list = [{"role": "user", "content": body.query.prompt}]
            chat_list.append({"role": "assistant", "content": final_answer.answer})
            save_turn(body.session_id, body.user_name, chat_list, input_tokens, output_tokens)
            create_log(body.user_name, body.session_id, body.query.prompt, tool_retrieves, fans, arg, input_tokens, output_tokens)
            
        except Exception as e:
            logging.exception(repr(e))