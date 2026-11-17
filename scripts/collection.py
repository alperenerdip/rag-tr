import os
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
load_dotenv()

URL = os.getenv("URL")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

client = QdrantClient(url=URL)

def create_collection():
    if client.collection_exists(COLLECTION_NAME):
        print(f"{COLLECTION_NAME} already exists")
        return
        
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }
    )
    
    print(f"{COLLECTION_NAME} has been created succesfully.")
    
if __name__ == "__main__":
    create_collection()