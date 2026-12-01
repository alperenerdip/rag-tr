from dataclasses import dataclass
from redis import Redis
from contextlib import ExitStack
from qdrant_client import QdrantClient
from openai import OpenAI
from scripts.config import Settings
import scripts.ml_models as mlm
from scripts.services.retriever import Retriever
from scripts.parent_handler import ParentStore
from scripts.services.ingest import IngestionService
from scripts.services.nli import NLIService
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
    
def build_container(config: Settings, stack: ExitStack) -> Container:
    
    r = stack.enter_context(Redis.from_url(config.r_url, decode_responses=True))
    
    q_client = QdrantClient(url=config.q_url)
    stack.callback(q_client.close)
    
    llm_client = stack.enter_context(OpenAI(api_key=config.openai_api_key.get_secret_value()))
    
    models = mlm.build_models(config)
    chunkings = mlm.build_chunkings(config)
    nli = mlm.build_nli(config)
    
    retriever = Retriever(models=models, q_client=q_client, collection_name=config.collection_name)
    parent_store = ParentStore(r)
    converter = DocumentConverter(show_progress=True)
    ingestion_service = IngestionService(config=config, models=models, chunkings=chunkings, client=q_client, converter=converter, ps=parent_store)
    ingestion_service.ensure_collection()
    
    nli_service = NLIService(nli)
    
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
        nli_service=nli_service
    )