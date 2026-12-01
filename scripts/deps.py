from scripts.container import Container
from scripts.services.retriever import Retriever
from scripts.services.nli import NLIService
from scripts.services.ingest import IngestionService
from fastapi import Request, Depends

def get_container(request: Request) -> Container:
    return request.app.state.container

def get_retriever(container: Container = Depends(get_container)) -> Retriever:
    return container.retriever

def get_nli(container: Container = Depends(get_container)) -> NLIService:
    return container.nli_service

def get_ingestion_service(container: Container = Depends(get_container)) -> IngestionService:
    return container.ingestion_service
