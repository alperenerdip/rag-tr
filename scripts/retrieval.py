from fastapi import APIRouter
from pydantic import BaseModel
from qdrant_client import models
import scripts.mau as mau
import scripts.collection as collection

router = APIRouter()

class Query(BaseModel):
    prompt: str

@router.post("/retrieve")
def retrieve(body: Query):
    query = f"query: {body.prompt}"
    d_query = next(mau.dense_model.query_embed(query))
    s_embed = next(mau.sparse_model.query_embed(body.prompt))
    s_query = models.SparseVector(indices=s_embed.indices.tolist(), values=s_embed.values.tolist())
    
    query = collection.client.query_points(
        collection_name=collection.COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=d_query, using="dense", limit=10),
            models.Prefetch(query=s_query, using="sparse", limit=10)
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        with_payload=True,
        limit=7
    )
    
    results, chunk_numbers, file_names, parent_ids = [], [], [], [] # burası saçmalıktan ibaret
    for p in query.points:
        results.append(p.payload["text"])
        file_names.append(p.payload["file_name"])
        chunk_numbers.append(p.payload["chunk_no"])
        parent_ids.append(p.payload["parent_id"])
        
    new_scores = list(mau.reranker_model.rerank(query=body.prompt, documents=results))
    
    output = list(zip(results, new_scores, file_names, chunk_numbers, parent_ids))
    output.sort(key=lambda x: x[1], reverse=True)

    results = tuple(output)[:3]
    
    keys = ("text", "score", "source", "chunk_no", "parent_id")
    final_results = []
    for tupl in results:
        final_results.append(dict(zip(keys, tupl)))
    
    return final_results
