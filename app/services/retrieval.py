from app.domain import Chunk
from app.config import Settings
from qdrant_client import models
from app.ml.models import MLModels
from app.domain import RetrieveConfig
from qdrant_client import QdrantClient

class Retriever:
    def __init__(self, config: Settings, models: MLModels, q_client: QdrantClient):
        self.config = config
        self.dense_model = models.dense_model
        self.sparse_model = models.sparse_model
        self.reranker_model = models.reranker_model
        self.client = q_client

    def get_config(self) -> RetrieveConfig:
        return RetrieveConfig(
            self.config.embed_dim,
            self.config.dense_model_id,
            self.config.sparse_model_id,
            self.config.reranker_model_id,
            self.config.dense_limit,
            self.config.sparse_limit,
            self.config.query_limit,
            self.config.return_limit,
            self.config.parent_max_tokens,
            self.config.child_max_tokens
        )
        
    def retrieve(self, prompt: str) -> list[Chunk]:
        query = f"query: {prompt}"
        d_query = next(self.dense_model.query_embed(query))
        s_embed = next(self.sparse_model.query_embed(prompt))
        s_query = models.SparseVector(indices=s_embed.indices.tolist(), values=s_embed.values.tolist())

        query = self.client.query_points(
            collection_name=self.config.collection_name,
            prefetch=[
                models.Prefetch(query=d_query, using="dense", limit=self.config.dense_limit),
                models.Prefetch(query=s_query, using="sparse", limit=self.config.sparse_limit)
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=self.config.query_limit
        )

        chunks, documents = [], []
        for p in query.points:
            chunks.append(Chunk(id=p.id, text=p.payload["text"], headings=p.payload["headings"], source=p.payload["file_name"], chunk_no=p.payload["chunk_no"]))
            documents.append(p.payload["text"])

        new_scores = list(self.reranker_model.rerank(query=prompt, documents=documents))

        output = list(zip(new_scores, chunks))
        output.sort(key=lambda x: x[0], reverse=True)

        results = []
        for t in output:
            results.append(t[1])
        
        n = self.config.return_limit
        return results[:n]
