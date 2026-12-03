import httpx
import random
from pydantic import BaseModel
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from pydantic_core import from_json
from httpx_sse import connect_sse

timeout = httpx.Timeout(read=30.0, connect=5.0, write=None, pool=None)

class Query(BaseModel):
    prompt: str
    
class Chat(BaseModel):
    query: Query
    user_name: str
    session_id: str

def req(body): 
    with httpx.Client(timeout=timeout) as client:
        with connect_sse(client, "POST", "http://localhost:8989/rag", json=body) as event_source:
            with Live() as l:
                t = ""
                for sse in event_source.iter_sse():
                    match sse.event:
                        
                        case "error":
                            print(sse.data, end="")
                    
                        case "done":
                            break
                    
                        case "token":
                            t += sse.data
                            text = from_json(t, allow_partial="trailing-strings")
                            try:
                                ans = text["answer"]
                                p = Panel(Markdown(ans))
                                l.update(p)
                            except:
                                continue
                        
                        case "final":
                            final = from_json(sse.data)
                            a = final.get("answer")
                            s = final.get("source")
                            p = Panel(Markdown(a), subtitle=s, subtitle_align="right")
                            l.update(p)
                            
def inference():
    session_id = str(random.randint(10**(5-1), 10**5 - 1))
    user_name = input("Kullanıcı adı: ")
    while True:
        prompt = input(">> ")
        if prompt == "exit":
            break
        keys = ("query", "user_name", "session_id")
        values = (dict(prompt=prompt), user_name, session_id)
        obj = dict(zip(keys, values))
        body = Chat.model_validate(obj).model_dump()
        req(body)
        
if __name__ == "__main__":
    inference()