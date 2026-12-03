from qdrant_client import models
from app.ml.models import MLModels
from qdrant_client import QdrantClient
from app.domain import Child

class Retriever:
    def __init__(self, models: MLModels, q_client: QdrantClient, collection_name: str):
        self.collection_name = collection_name
        self.dense_model = models.dense_model
        self.sparse_model = models.sparse_model
        self.reranker_model = models.reranker_model
        self.client = q_client
        
    def retrieve(self, prompt: str) -> list[Child]:
        query = f"query: {prompt}"
        d_query = next(self.dense_model.query_embed(query))
        s_embed = next(self.sparse_model.query_embed(prompt))
        s_query = models.SparseVector(indices=s_embed.indices.tolist(), values=s_embed.values.tolist())

        query = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=d_query, using="dense", limit=10),
                models.Prefetch(query=s_query, using="sparse", limit=10)
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=7
        )

        children, documents = [], []
        for p in query.points:
            children.append(Child(parent_id=p.payload["parent_id"], text=p.payload["text"], source=p.payload["file_name"], chunk_no=p.payload["chunk_no"]))
            documents.append(p.payload["text"])
        
        new_scores = list(self.reranker_model.rerank(query=prompt, documents=documents))

        output = list(zip(new_scores, children))
        output.sort(key=lambda x: x[0], reverse=True)

        results = []
        for t in output:
            results.append(t[1])
            
        return results[:3]
