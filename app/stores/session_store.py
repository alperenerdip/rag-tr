import json
from datetime import datetime
from app.config import Settings
from redis import Redis
from dataclasses import dataclass

@dataclass
class Usage:
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    
class SessionStore:
    def __init__(self, config: Settings, r: Redis):
        self.r = r
        self.config = config
    
    def add_tokens(self, session_id: str, input_tokens: int, output_tokens: int):
        token_key = f"token:{session_id}"
        p = self.r.pipeline()
        
        p.hincrby(token_key, "total_input_tokens", input_tokens)
        p.hincrby(token_key, "total_output_tokens", output_tokens)
        p.expire(token_key, self.config.session_ttl_seconds, nx=True)
        
        p.execute()
        
    def get_token_usage(self, session_id: str) -> Usage:
        token_key = f"token:{session_id}"
        
        if not self.r.exists(token_key):
            return Usage(0,0,0)
        
        result = self.r.hmget(token_key, "total_input_tokens", "total_output_tokens")
        total_input_tokens, total_output_tokens = result
        total_usage = sum(int(v) for v in result)
        
        token_count = Usage(total_input_tokens=int(total_input_tokens), total_output_tokens=int(total_output_tokens), total_tokens=total_usage)
        
        return token_count

    def save_chat(self, session_id: str, user_prompt: str, model_answer: str):
        chat_key = f"chat:{session_id}"
        chat_list = [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": model_answer}]
        
        p = self.r.pipeline()
        
        p.rpush(chat_key, *[json.dumps(t, ensure_ascii=False) for t in chat_list])
        p.expire(chat_key, self.config.session_ttl_seconds, nx=True)
        p.execute()
    
    def get_chat_history(self, session_id: str) -> list[dict] | None:
        chat_key = f"chat:{session_id}"
        if self.r.exists(chat_key):
            return [json.loads(t) for t in self.r.lrange(chat_key, 0, -1)]
        return None
        
    def save_session(self, session_id: str, user_name: str):
        session_key = f"session:{session_id}"
        tm = datetime.now()
        
        p = self.r.pipeline()
        
        p.hsetnx(session_key, "user_name", user_name)
        p.hsetnx(session_key, "created_at", str(tm))
        p.expire(session_key, self.config.session_ttl_seconds, nx=True)
        
        p.execute()