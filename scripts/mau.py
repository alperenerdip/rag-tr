import semchunk
import torch
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fastembed.common.model_description import PoolingType, ModelSource
from transformers import AutoTokenizer, AutoModelForSequenceClassification
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

DENSE_MODEL_ID = "intfloat/multilingual-e5-small"
SPARSE_MODEL_ID = "Qdrant/bm25"
RERANKER_MODEL_ID = "jinaai/jina-reranker-v2-base-multilingual"
NLI_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

TextEmbedding.add_custom_model(
    model=DENSE_MODEL_ID,
    pooling=PoolingType.MEAN,
    normalization=True,
    sources=ModelSource(hf=DENSE_MODEL_ID),
    dim=384,
    model_file="onnx/model.onnx",
)

n_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
n_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID).to(device)
n_model.eval()

tokenizer_model = AutoTokenizer.from_pretrained(DENSE_MODEL_ID)
dense_model = TextEmbedding(DENSE_MODEL_ID)
sparse_model = SparseTextEmbedding(SPARSE_MODEL_ID)
reranker_model = TextCrossEncoder(RERANKER_MODEL_ID)

tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer_model, max_tokens=1024)
chunker = HybridChunker(tokenizer=tokenizer)


child_tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer_model, max_tokens=316)
child_chunker = semchunk.semchunk