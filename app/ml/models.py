import torch
import logging
from dataclasses import dataclass
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from transformers import AutoTokenizer, AutoModelForSequenceClassification, PreTrainedModel, PreTrainedTokenizerBase
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from semchunk import semchunk, Chunker
from app.config import Settings
from fastembed.common.model_description import PoolingType, ModelSource
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

@dataclass(frozen=True)
class MLModels:
    dense_model: TextEmbedding
    sparse_model: SparseTextEmbedding
    reranker_model: TextCrossEncoder
    
@dataclass(frozen=True)
class Chunkings:
    tokenizer: PreTrainedTokenizerBase
    parent_tokenizer: HuggingFaceTokenizer
    parent_chunker: HybridChunker
    child_chunker: Chunker

@dataclass(frozen=True)
class NLIModel:
    device: torch.device
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    
def check_embed_model(config: Settings) -> bool:
    model_list = TextEmbedding.list_supported_models()
    for d in model_list:
        if d["model"].lower() == config.dense_model_id:
            return True
        
    return False
    
def build_models(config: Settings) -> MLModels:
    if not check_embed_model(config):
        TextEmbedding.add_custom_model(
            model=config.dense_model_id,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=config.dense_model_id),
            dim=config.embed_dim,
            model_file="onnx/model.onnx",
        )

    dense_model = TextEmbedding(config.dense_model_id)
    sparse_model = SparseTextEmbedding(config.sparse_model_id)
    reranker_model = TextCrossEncoder(config.reranker_model_id)
        
    return MLModels(dense_model=dense_model, sparse_model=sparse_model, reranker_model=reranker_model)

def build_chunkings(config: Settings) -> Chunkings:
    tokenizer = AutoTokenizer.from_pretrained(config.dense_model_id)
    parent_tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=config.parent_max_tokens)
    parent_chunker = HybridChunker(tokenizer=parent_tokenizer)
    child_chunker = semchunk.chunkerify(tokenizer, config.child_max_tokens)

    return Chunkings(tokenizer=tokenizer, parent_tokenizer=parent_tokenizer, parent_chunker=parent_chunker, child_chunker=child_chunker)

def build_nli(config: Settings) -> NLIModel:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = str(device)
    logger.info("Device: %s", dev)
    
    model = AutoModelForSequenceClassification.from_pretrained(config.nli_model_id).to(device)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(config.nli_model_id)
    
    return NLIModel(device=device, model=model, tokenizer=tokenizer)