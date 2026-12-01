from dataclasses import dataclass
from redis import Redis

@dataclass(frozen=True)
class Parent:
    id: str
    text: str
    headings: list[str]
    source: str
    chunk_no: int

class ParentStore:
    def __init__(self, r: Redis):
        self.r = r
    
    def _key(self, parent_id: str) -> str:
        return f"parent:{parent_id}"
        
    def save_parent(self, parent: Parent):
        key = self._key(parent.id)
        head = " | ".join(parent.headings)
        
        self.r.hset(key, mapping={"text": parent.text, "headings": head, "source": parent.source, "chunk_no": parent.chunk_no})
    
    def get_parent(self, parent_id: str) -> Parent | None:
        key = self._key(parent_id)
        args = self.r.hgetall(key)
        if not args:
            return None
        
        text = args["text"]
        headings = args["headings"]
        source = args["source"]
        chunk_no = args["chunk_no"]
        
        heads = headings.split(" | ")        
        
        parent = Parent(id=parent_id, text=text, headings=heads, source=source, chunk_no=int(chunk_no))
        
        return parent
