from qdrant_client import models
from scripts.ml_models import MLModels
from qdrant_client import QdrantClient

class Retriever:
    def __init__(self, models: MLModels, q_client: QdrantClient, collection_name: str):
        self.collection_name = collection_name
        self.dense_model = models.dense_model
        self.sparse_model = models.sparse_model
        self.reranker_model = models.reranker_model
        self.client = q_client
        
    def retrieve(self, prompt: str) -> list[dict]:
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

        results, chunk_numbers, file_names, parent_ids = [], [], [], []
        for p in query.points:
            results.append(p.payload["text"])
            file_names.append(p.payload["file_name"])
            chunk_numbers.append(p.payload["chunk_no"])
            parent_ids.append(p.payload["parent_id"])

        new_scores = list(self.reranker_model.rerank(query=prompt, documents=results))

        output = list(zip(results, new_scores, file_names, chunk_numbers, parent_ids))
        output.sort(key=lambda x: x[1], reverse=True)

        results = tuple(output)[:3]

        keys = ("text", "score", "source", "chunk_no", "parent_id")
        final_results = []
        for tupl in results:
            final_results.append(dict(zip(keys, tupl)))

        return final_results
