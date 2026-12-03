from fastapi import Request, Depends, HTTPException
from app.api.schemas import Chat
from app.container import Container
from app.services.retrieval import Retriever
from app.services.chat import ChatService
from app.services.nli import NLIService
from app.services.ingest import IngestionService
    
def get_container(request: Request) -> Container:
    return request.app.state.container

def get_retriever(container: Container = Depends(get_container)) -> Retriever:
    return container.retriever

def get_nli(container: Container = Depends(get_container)) -> NLIService:
    return container.nli_service

def get_ingestion_service(container: Container = Depends(get_container)) -> IngestionService:
    return container.ingestion_service

def get_chat_service(container: Container = Depends(get_container)) -> ChatService:
    return container.chat_service

def limit_control(body: Chat, chat_service: ChatService = Depends(get_chat_service)) -> None:
    is_ok, ttl = chat_service.check_rate_limit(body.user_name)
    
    if not is_ok:
        raise HTTPException(status_code=429, detail="Too many requests", headers={"Retry-After": str(ttl+1)})
    
    if not chat_service.check_token_usage(body.session_id):
        raise HTTPException(status_code=429, detail="Token limit aşımı")
 