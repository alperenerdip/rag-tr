import re
import json
import logging
import unicodedata

from openai import OpenAI
from rapidfuzz import fuzz
from datetime import datetime
from dataclasses import dataclass, asdict

from app.prompts import chat
from app.config import Settings
from app.domain import  Source, Chunk, Log
from app.services.retrieval import Retriever
from app.stores.rate_limiter import RateLimiter
from app.stores.session_store import SessionStore
from app.stores.log_store import LogStore

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

FUZZY_SCORE_THRESHOLD = 92.0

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
    is_source: bool
    input_token: int
    output_token: int
    tool_outputs: list[Chunk] | None = None
    tool_arg: dict | None = None
    quotes: list[str] | None = None

_TR_CHARS = str.maketrans({"I": "ı", "İ": "i", "Â": "a", "â": "a", "Î": "i", "î": "i", "Û": "u", "û": "u"})

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*(\w)", r"\1\2", text)
    text = re.sub(r"(?m)^[ \t]*[-•*]+[ \t]+", " ", text)
    text = re.sub(r"[\"'“”‘’`#|*_]", " ", text)     
    text = text.translate(_TR_CHARS).lower()
    
    return re.sub(r"\s+", " ", text).strip()


def citation(quote: str, chunks: list[Chunk]) -> Source | None:
    norm_quote = normalize(quote)
    
    for chunk in chunks:
        norm_chunk_text = normalize(chunk.text)
        if norm_quote in norm_chunk_text:
            return Source(chunk.source, chunk.headings)

        fuzz_score = fuzz.partial_ratio_alignment(norm_quote, norm_chunk_text).score
        
        if fuzz_score >= FUZZY_SCORE_THRESHOLD:
            return Source(chunk.source, chunk.headings)
    
    return None
    

class ChatService:
    def __init__(self, config: Settings, client: OpenAI, ss: SessionStore, retriever: Retriever, rl: RateLimiter, ls: LogStore):
        self.config = config
        self.client = client
        self.session_store = ss
        self.retriever = retriever
        self.rate_limiter = rl
        self.log_store = ls

    def _generate_input(self, session_id: str, prompt: str) -> list[dict]:
        input = [{"role": "user", "content": prompt}]

        chat_history = self.session_store.get_chat_history(session_id)

        if chat_history:
            return chat_history + input

        return input

    @staticmethod
    def model_call(client: OpenAI, model: str, retriever: Retriever, input_list):
        tool_rets, fco = [], []
        arg = None
        final_response = None
        tool_needed = False
        try:
            with client.responses.stream(
                model=model,
                tools=chat.tools,
                instructions=chat.instruction_1,
                input=input_list,
                text_format=chat.Answer,
                store=False,
                reasoning={"effort": "none"},
                temperature=0.0,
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
                                    tool_rets = retriever.retrieve(**arg)
                                    tool_results = json.dumps([asdict(tr) for tr in tool_rets], ensure_ascii=False)
                                    fco = [{"type": "function_call_output", "call_id": call_id, "output": tool_results}]
                            input_list += new_list + fco

            final_response = stream.get_final_response()
            if tool_needed:
                with client.responses.stream(
                    model=model,
                    instructions=chat.instruction_2,
                    input=input_list,
                    text_format=chat.Answer,
                    store=False,
                    reasoning={"effort": "none"},
                    temperature=0.0,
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
                is_source=final_response.output_parsed.is_source,
                input_token=final_response.usage.input_tokens,
                output_token=final_response.usage.output_tokens,
                tool_outputs=tool_rets,
                tool_arg=arg,
                quotes=final_response.output_parsed.quotes
            )

        except Exception:
            logger.exception("Model call esnasında hata")
            yield ErrorEvent("Hata meydana geldi")

    def check_rate_limit(self, user_name) -> tuple[bool, int]:
        return self.rate_limiter.rate(user_name)

    def check_token_usage(self, session_id: str) -> bool:
        usage = self.session_store.get_token_usage(session_id)

        return False if usage.total_tokens >= self.config.token_limit_per_session else True

    def chat(self, session_id: str, user_name: str, prompt: str):
        input_list = self._generate_input(session_id, prompt)
        arg, tool_rets, source = None, None, None
        response = self.model_call(self.client, self.config.llm_model, self.retriever, input_list)
        for out in response:
            match out:
                case TokenEvent():
                    yield out

                case ErrorEvent():
                    yield out

                case ModelResult():
                    input_tokens, output_tokens = out.input_token, out.output_token
                    answer = out.answer
                    source = None
                    if out.tool_outputs:
                        arg = out.tool_arg
                        tool_rets = out.tool_outputs
                        for q in out.quotes:
                            source = citation(q, tool_rets)
                            if source:
                                break
                            
                        yield FinalEvent(answer, source)
                        
                    else:
                        yield FinalEvent(answer)

        try:
            self.session_store.add_tokens(session_id, input_tokens, output_tokens)
            self.session_store.save_session(session_id, user_name)
            self.session_store.save_chat(session_id, prompt, answer)

        except Exception:
            logger.exception("tur sonu redis kaydetmeleri yaparken hata oluştu")

        try:
            tm = datetime.now().strftime("%H:%M:%S")
            log = Log(tm, session_id, user_name, prompt, input_tokens, output_tokens, answer, arg, tool_rets, source)
            self.log_store.save_log(log)

        except Exception:
            logger.exception("log kaydedilirken hata")
