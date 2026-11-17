import os
import json
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from retrieve import retrieve
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

router = APIRouter()
client = OpenAI(api_key=API_KEY)
instruction_1 = "Sen RAG mimarisine bağlı bir ajansın. Görevin; kullanıcının sorusuna, vektör veri tabanından gelen bilgilere dayanarak yanıt vermek. 'retrieve' tool'unu sadece bağlam yetersiz ise kullan. Kullanıcının tam olarak sorusuna cevap olacak şekilde yanıt oluştur. Eksik veya fazlası değil."
instruction_2 = "'retrieve' tool'undan gelen bilgilere göre kullanıcının sorusuna net ve anlaşılabilir bir yanıt ver. Eğer bilgiler soruya yanıt vermen için yeterli değilse 'answer' alanında bunu kısaca açıkla."
model = "gpt-6-luna"

class Query(BaseModel):
    prompt: str
    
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

def get_log(user_prompt, is_tool_used: bool, model_answer, model_tool_args, retrieves):
    time = datetime.now()
    day, min = time.strftime("%Y-%m-%d"), time.strftime("%H_%M")

    folder_path = f"../logs/{day}"
    file_path = f"{folder_path}/{min}.json"
    os.makedirs("../logs", exist_ok=True)
    os.makedirs(folder_path, exist_ok=True)
   
    keys_1 = ("user_prompt", "retrieves", "model_answer")
    keys_2 = ("user_prompt", "first_retrieves", "arguments", "second_retrieves", "final_answer")
    
    if is_tool_used is False:
        values_1 = (user_prompt, retrieves, model_answer)
        log = dict(zip(keys_1, values_1))
        json_log = json.dumps(log, ensure_ascii=False, indent=2)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(json_log)
        return
    
    values_2 = (user_prompt, retrieves[:2], model_tool_args, retrieves[-2:], model_answer)
    log = dict(zip(keys_2, values_2))
    json_log = json.dumps(log, ensure_ascii=False, indent=2)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(json_log)
        
    
@router.post("/rag")
def rag(body: Query, bg_tasks: BackgroundTasks):
    retrieves = retrieve(body)
    
    query = f"### Kullanıcının sorusu:\n{body.prompt}\n### Veri tabanından dönen sonuçlar:\n{retrieves}"
    input_list = [{"role": "user", "content": query}]
    
    try:
        response = client.responses.parse(
            model=model,
            tools=tools,
            instructions=instruction_1,
            input=input_list,
            text_format=Response
        )
            
        for tool_call in response.output:
            if tool_call.type == "message":
                bg_tasks.add_task(get_log, body.prompt, False, response.output_parsed.answer, None, retrieves)
                return response.output_parsed
                
            if tool_call.type == "function_call":
                args = json.loads(tool_call.arguments)
                second_retrieves = retrieve(Query(**args))
                tool_output = json.dumps(second_retrieves, ensure_ascii=False)
                call_id = tool_call.call_id
                break

        response = client.responses.parse(
            model=model,
            previous_response_id=response.id,
            input=[{"type": "function_call_output", "call_id": call_id, "output": tool_output}],
            instructions=instruction_2,
            text_format=Response
        )

        output = response.output_parsed
        
        total_retrieves = retrieves + second_retrieves
        
        bg_tasks.add_task(get_log, body.prompt, True, output.answer, args["prompt"], total_retrieves)
        return output
    
    except Exception as e:
        raise HTTPException(status_code=502, detail=e)