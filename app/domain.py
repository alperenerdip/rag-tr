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