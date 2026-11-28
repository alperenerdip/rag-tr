import os
from uuid import uuid4
from scripts.mau import dense_model
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from datas.intent_data import casual, followup, new_topic
load_dotenv()

URL = os.getenv("URL")
COLLECTION_NAME = os.getenv("QRW_COL_NAME")

client = QdrantClient(url=URL)


keys = ("casual", "followup", "new_topic") # 67 61 96 örnek
values = [casual, followup, new_topic]

def create_intent_col():
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        }
    )
    
    print(f"{COLLECTION_NAME} koleksiyonu oluşturuldu")
    
def ingest_intent():
    if not client.collection_exists(COLLECTION_NAME):
        create_intent_col()
        
    points, datas = [], []
    for i, texts in enumerate(values):
        for text in texts:
            datas.append((keys[i], text))        
    
    for tupl in datas:
        passage = f"passage: {tupl[1]}"
        vector = next(dense_model.embed(passage))
        
        points.append(
            models.PointStruct(
                id=str(uuid4()),
                vector={
                    "dense": vector.tolist()
                },
                payload={
                    "text": tupl[1],
                    "type": tupl[0]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    
    print(f"{len(datas)} adet point eklendi")
    
def get_intent(prompt: str) -> str:
    if client.collection_exists(COLLECTION_NAME):
        if client.count(COLLECTION_NAME).count == 0:
            ingest_intent()
    else:
        ingest_intent()
        
    q = f"query: {prompt}"
    d_query = next(dense_model.query_embed(q))
    
    query = client.query_points(
        collection_name=COLLECTION_NAME,
        query=d_query,
        using="dense",
        limit=1,
        with_payload=True
    ).points
    
    out = query[0].payload["type"]
    
    return out

if __name__ == "__main__":
    ingest_intent()