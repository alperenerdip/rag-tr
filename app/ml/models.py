import torch
import logging
from dataclasses import dataclass
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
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
    tokenizer_model: PreTrainedTokenizerBase
    tokenizer: HuggingFaceTokenizer
    chunker: HybridChunker

    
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
    tokenizer_model = AutoTokenizer.from_pretrained(config.dense_model_id)
    tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer_model, max_tokens=config.max_tokens)
    chunker = HybridChunker(tokenizer=tokenizer)
    return Chunkings(tokenizer_model=tokenizer_model, tokenizer=tokenizer, chunker=chunker)
