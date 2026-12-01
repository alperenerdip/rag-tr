from fastapi import APIRouter, Depends
from pydantic import BaseModel
from scripts.deps import get_retriever
from scripts.services.retriever import Retriever

router = APIRouter()

class Query(BaseModel):
    prompt: str

@router.post("/retrieve")
def retrieve_endpoint(body: Query, retriever: Retriever = Depends(get_retriever)):
    results = retriever.retrieve(body.prompt)
    
    return results