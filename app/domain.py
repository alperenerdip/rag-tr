from typing import Literal
from dataclasses import dataclass

@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    headings: list[str]
    source: str
    chunk_no: int
    
@dataclass
class Source:
    file_name: str
    headings: list[str]
    
@dataclass(frozen=True)
class Log:
    status: Literal["success", "warning", "error"]
    created_at: str
    session_id: str
    user_name: str
    user_prompt: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_answer: str | None = None
    model_arg: str | None = None
    tool_retrieves: list | None = None
    source: Source | None = None

@dataclass
class RetrieveConfig:
    embed_dim: int
    dense_id: str
    sparse_id: str
    reranker_id: str
    dense_limit: int
    sparse_limit: int
    query_limit: int
    return_limit: int
    parent_max_tokens: int
    child_max_tokens: int
    