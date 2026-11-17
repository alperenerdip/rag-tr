from fastapi import APIRouter
from pydantic import BaseModel
from qdrant_client import models
import mau
import collection

router = APIRouter()

class Query(BaseModel):
    prompt: str

@router.post("/retrieve")
def retrieve(body: Query):
    d_query = next(mau.dense_model.query_embed(body.prompt))
    s_embed = next(mau.sparse_model.query_embed(body.prompt))
    s_query = models.SparseVector(indices=s_embed.indices.tolist(), values=s_embed.values.tolist())
    
    query = collection.client.query_points(
        collection_name=collection.COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=d_query, using="dense", limit=3),
            models.Prefetch(query=s_query, using="sparse", limit=3)
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        with_payload=True,
        limit=3
    )
    
    results = []
    file_names = []
    page_numbers = []
    for p in query.points:
        results.append(p.payload["text"])
        file_names.append(p.payload["file_name"])
        page_numbers.append(p.payload["page_no"])

    new_scores = list(mau.reranker_model.rerank(query=body.prompt, documents=results))
    
    output = list(zip(results, new_scores, file_names, page_numbers))
    output.sort(key=lambda x: x[1], reverse=True)

    results = tuple(output)[:2]
    
    keys = ("text", "score", "source", "page_no")
    final_results = []
    for tupl in results:
        final_results.append(dict(zip(keys, tupl)))
    
    return final_results
