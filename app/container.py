import logging
import app.ml.models as mlm
from redis import Redis
from openai import OpenAI
from app.config import Settings
from phoenix.otel import register
from contextlib import ExitStack
from dataclasses import dataclass
from qdrant_client import QdrantClient
from app.services.nli import NLIService
from app.stores.log_store import LogStore
from app.services.chat import ChatService
from app.services.retrieval import Retriever
from app.stores.rate_limiter import RateLimiter
from app.stores.parent_store import ParentStore
from app.services.ingest import IngestionService
from app.stores.session_store import SessionStore
from docling.document_converter import DocumentConverter

@dataclass(frozen=True)
class Container:
    config: Settings
    r: Redis
    q_client: QdrantClient
    llm_client: OpenAI
    retriever: Retriever
    parent_store: ParentStore
    converter: DocumentConverter
    ingestion_service: IngestionService
    models: mlm.MLModels
    chunkings: mlm.Chunkings
    nli: mlm.NLIModel
    nli_service: NLIService
    session_store: SessionStore
    rate_limiter: RateLimiter
    chat_service: ChatService

def build_container(config: Settings, stack: ExitStack) -> Container:
    if config.tracing_enabled:
        provider = register(
            project_name="rag-tr",
            auto_instrument=True,
            endpoint=config.phoenix_collector_endpoint
        )
        stack.callback(provider.shutdown)
        
    logging.basicConfig(format='%(asctime)s %(name)s %(levelname)s: %(message)s', datefmt="%Y-%m-%d %H:%M")

    r = stack.enter_context(Redis.from_url(config.r_url, decode_responses=True))
    
    q_client = QdrantClient(url=config.q_url)
    stack.callback(q_client.close)
    
    llm_client = stack.enter_context(OpenAI(api_key=config.openai_api_key.get_secret_value()))
    
    models = mlm.build_models(config)
    chunkings = mlm.build_chunkings(config)
    nli = mlm.build_nli(config)
    
    retriever = Retriever(config=config, models=models, q_client=q_client)
    parent_store = ParentStore(r)
    converter = DocumentConverter(show_progress=True)
    ingestion_service = IngestionService(config=config, models=models, chunkings=chunkings, client=q_client, converter=converter, ps=parent_store)
    ingestion_service.ensure_collection()
    
    nli_service = NLIService(nli)
    
    session_store = SessionStore(config=config, r=r)
    rate_limiter = RateLimiter(config=config, r=r)
    log_store = LogStore(config)
    chat_service = ChatService(config=config, client=llm_client, ps=parent_store, ss=session_store, retriever=retriever, nlis=nli_service, rl=rate_limiter, ls=log_store)
    
    return Container(
        config=config,
        r=r,
        q_client=q_client,
        llm_client=llm_client,
        retriever=retriever,
        parent_store=parent_store,
        converter=converter,
        ingestion_service=ingestion_service,
        models=models,
        chunkings=chunkings,
        nli=nli,
        nli_service=nli_service,
        session_store=session_store,
        rate_limiter=rate_limiter,
        chat_service=chat_service
    )