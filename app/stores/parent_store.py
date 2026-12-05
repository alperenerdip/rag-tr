import logging
from app.domain import Parent
from redis import Redis
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class ParentStore:
    def __init__(self, r: Redis):
        self.r = r
    
    def _key(self, parent_id: str) -> str:
        return f"parent:{parent_id}"
        
    def save_parent(self, parents: list[Parent]) -> None:
        p = self.r.pipeline()
        
        for parent in parents:
            key = self._key(parent.id)
            head = " | ".join(parent.headings)
            p.hset(key, mapping={"text": parent.text, "headings": head, "source": parent.source, "chunk_no": parent.chunk_no})
    
        pe = p.execute()
        logger.info("%d adet parent Redis'e eklendi.", len(pe))
        
    def get_parents(self, parent_ids: list[str]) -> list[Parent] | None:
        unique_ids = dict.fromkeys(parent_ids)
        
        keys = [self._key(i) for i in unique_ids]
        args = [self.r.hgetall(key) for key in keys]
        
        parent_list = []
        for arg, pid in zip(args, unique_ids):
            heads = str(arg.get("headings", []))
            headings = heads.split(" | ") if heads else []
            parent_list.append(Parent(id=pid, text=str(arg["text"]), headings=headings, source=str(arg["source"]), chunk_no=int(arg["chunk_no"])))
        
        return parent_list
    