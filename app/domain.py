from dataclasses import dataclass

@dataclass(frozen=True)
class Parent:
    id: str
    text: str
    headings: list[str]
    source: str
    chunk_no: int

@dataclass
class Child:
    parent_id: str
    text: str
    source: str
    chunk_no: int
    
@dataclass
class Source:
    file_name: str
    headings: list[str]
    
@dataclass(frozen=True)
class Log:
    created_at: str
    session_id: str
    user_name: str
    user_prompt: str
    input_tokens: int
    output_tokens: int
    model_answer: str
    model_arg: str | None = None
    tool_retrieves: list | None = None
    source: Source | None = None
