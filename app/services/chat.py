import json
import logging
from datetime import datetime
from openai import OpenAI
from app.prompts import chat
from app.config import Settings
from app.domain import  Source, Child, Log
from app.services.nli import NLIService
from dataclasses import dataclass, asdict
from app.services.retrieval import Retriever
from app.stores.rate_limiter import RateLimiter
from app.stores.parent_store import ParentStore
from app.stores.session_store import SessionStore
from app.stores.log_store import LogStore

@dataclass
class TokenEvent:
    delta: str
    
@dataclass
class ErrorEvent:
    message: str
    
@dataclass
class FinalEvent:
    answer: str
    source: Source | None = None

@dataclass
class ModelResult:
    answer: str
    input_token: int
    output_token: int
    tool_children: list[Child] | None = None
    tool_arg: dict | None = None

class ChatService:
    def __init__(self, config: Settings, client: OpenAI, ps: ParentStore, ss: SessionStore, retriever: Retriever, nlis: NLIService, rl: RateLimiter, ls: LogStore):
        self.config = config
        self.client = client
        self.parent_store = ps
        self.session_store = ss
        self.retriever = retriever
        self.nlis = nlis
        self.rate_limiter = rl
        self.log_store = ls
        
    def _generate_input(self, session_id: str, prompt: str) -> list[dict]:
        input = [{"role": "user", "content": prompt}]
        
        chat_history = self.session_store.get_chat_history(session_id)
        
        if chat_history:
            return chat_history + input
        
        return input
            
    def _model_call(self, input_list):
        tool_rets, fco = [], []
        arg = None
        final_response = None
        tool_needed = False
        try:
            with self.client.responses.stream(
                model=self.config.llm_model,
                tools=chat.tools,
                instructions=chat.instruction_1,
                input=input_list,
                text_format=chat.Answer,
                store=False,
                truncation="auto"
            ) as stream:
                new_list = []
                for event in stream:
                    match event.type:
                        case "response.refusal.delta":
                            yield ErrorEvent(event.delta)

                        case "error":
                            yield ErrorEvent(event.message)

                        case "response.output_text.delta":
                            tool_needed = False
                            yield TokenEvent(event.delta)
                            
                        case "response.function_call_arguments.done":
                            response = stream.get_final_response().output
                            for item in response:
                                new_list.append(item)
                                if item.type == "function_call":
                                    tool_needed = True
                                    call_id = item.call_id
                                    arg = json.loads(item.arguments)
                                    tool_rets = self.retriever.retrieve(**arg)
                                    parent_ids = [c.parent_id for c in tool_rets]
                                    tool_parents = self.parent_store.get_parents(parent_ids)
                                    tool_results = json.dumps([asdict(tp) for tp in tool_parents], ensure_ascii=False)
                                    fco = [{"type": "function_call_output", "call_id": call_id, "output": tool_results}]
                            input_list += new_list + fco
                            
            final_response = stream.get_final_response()
            if tool_needed:
                with self.client.responses.stream(
                    model=self.config.llm_model,
                    instructions=chat.instruction_2,
                    input=input_list,
                    text_format=chat.Answer,
                    store=False,
                    truncation="auto"
                    ) as stream:
                        for event in stream:
                            match event.type:
                                case "response.output_text.delta":
                                    yield TokenEvent(event.delta)

                                case "response.refusal.delta":
                                    yield ErrorEvent(event.delta)

                                case "error":
                                    yield ErrorEvent(event.message)

                        final_response = stream.get_final_response()
            
            yield ModelResult(
                answer=final_response.output_parsed.answer,
                input_token=final_response.usage.input_tokens,
                output_token=final_response.usage.output_tokens,
                tool_children=tool_rets,
                tool_arg=arg
            )

        except Exception:
            logging.exception("Model call esnasında hata")
            yield ErrorEvent("Hata meydana geldi")

    def check_rate_limit(self, user_name) -> tuple[bool, int]:
        return self.rate_limiter.rate(user_name)

    def check_token_usage(self, session_id: str) -> bool:
        usage = self.session_store.get_token_usage(session_id)
        
        return False if usage.total_tokens >= self.config.token_limit_per_session else True
    
    def chat(self, session_id: str, user_name: str, prompt: str):
        input_list = self._generate_input(session_id, prompt)
        arg, tool_rets, source = None, None, None
        response = self._model_call(input_list)
        for out in response:
            match out:
                case TokenEvent():
                    yield out
                        
                case ErrorEvent():
                    yield out
                        
                case ModelResult():
                    input_tokens, output_tokens = out.input_token, out.output_token
                    answer = out.answer
                    if out.tool_children:
                        arg = out.tool_arg
                        tool_rets = out.tool_children
                        pid = self.nlis.get_relevant_pid(tool_rets, answer)
                        relevant_parent = self.parent_store.get_parents([pid])[0]
                        source = Source(file_name=relevant_parent.source, headings=relevant_parent.headings)
                        yield FinalEvent(answer, source)
                    else:
                        yield FinalEvent(answer)
                        
        try:
            self.session_store.add_tokens(session_id, input_tokens, output_tokens)
            self.session_store.save_session(session_id, user_name)
            self.session_store.save_chat(session_id, prompt, answer)
            
        except Exception:
            logging.exception("tur sonu redis kaydetmeleri yaparken hata oluştu")
            
        try:
            tm = datetime.now().strftime("%H:%M:%S")
            log = Log(tm, session_id, user_name, prompt, input_tokens, output_tokens, answer, arg, tool_rets, source)
            self.log_store.save_log(log)
        
        except Exception:
            logging.exception("log kaydedilirken hata")