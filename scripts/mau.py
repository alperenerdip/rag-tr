from docling.chunking import HybridChunker, HierarchicalChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fastembed.common.model_description import PoolingType, ModelSource
import semchunk

DENSE_MODEL_ID = "intfloat/multilingual-e5-small"
SPARSE_MODEL_ID = "Qdrant/bm25"
RERANKER_MODEL_ID = "jinaai/jina-reranker-v2-base-multilingual"

TextEmbedding.add_custom_model(
    model=DENSE_MODEL_ID,
    pooling=PoolingType.MEAN,
    normalization=True,
    sources=ModelSource(hf=DENSE_MODEL_ID),
    dim=384,
    model_file="onnx/model.onnx",
)

tokenizer_model = AutoTokenizer.from_pretrained(DENSE_MODEL_ID)
dense_model = TextEmbedding(DENSE_MODEL_ID)
sparse_model = SparseTextEmbedding(SPARSE_MODEL_ID)
reranker_model = TextCrossEncoder(RERANKER_MODEL_ID)

tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer_model, max_tokens=1024)
chunker = HybridChunker(tokenizer=tokenizer)


child_tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer_model, max_tokens=316)
child_chunker = semchunk.semchunk