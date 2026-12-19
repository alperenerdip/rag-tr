import os
import uuid
import logging
from io import BytesIO
from typing import BinaryIO
from dataclasses import dataclass
from app.domain import Chunk
from app.config import Settings
from qdrant_client import QdrantClient, models
from app.ml.models import MLModels, Chunkings
from app.stores.parent_store import ParentStore
from docling_core.types.io import DocumentStream
from docling.document_converter import DocumentConverter
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

@dataclass
class FFile:
    name: str
    data: BinaryIO

@dataclass
class Rejected:
    name: str
    reason: str

@dataclass
class ValidationResult:
    accepted: list[FFile]
    rejected: list[Rejected]

@dataclass
class Failed:
    name: str
    detail: str

@dataclass
class IngestResult:
    succeeded: list[str]
    failed: list[Failed]
    rejected: list[Rejected]

class IngestValidationError(Exception):
    pass

class IngestionService:
    def __init__(self, config: Settings, models: MLModels, chunkings: Chunkings, client: QdrantClient, converter: DocumentConverter, ps: ParentStore):
        self.config = config
        self.converter = converter
        self.client = client
        self.dense_model = models.dense_model
        self.sparse_model = models.sparse_model
        self.tokenizer_model = chunkings.tokenizer_model
        self.tokenizer = chunkings.tokenizer
        self.chunker = chunkings.chunker
        self.ps = ps

    def ensure_collection(self):
        if not self.client.collection_exists(self.config.collection_name):
            self.client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.config.embed_dim,
                        distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                }
            )

    def _save_chunks(self, chunk_list: list[Chunk], file_name: str) -> None:
        os.makedirs(self.config.chunk_dir, exist_ok=True)
        file_path = f"{self.config.chunk_dir}/{file_name}.txt"
        
        with open(file_path, "a", encoding="utf-8") as f:
            for chunk in chunk_list:
                tokens = self.tokenizer_model(chunk.text)
                token_len = len(tokens["input_ids"])
                
                f.write(f"################# CHUNK_NO: {chunk.chunk_no} -- Token Len: {token_len} -- ID: {chunk.id} #################\n")
                f.write(chunk.text)
                f.write("\n")
                f.write("\n")
                
    def _validate(self, files: list[FFile]) -> ValidationResult:
        if len(files) > self.config.max_file_number:
            raise IngestValidationError(f"Bir istekte maksimum {self.config.max_file_number} adet dosya gönderilmeli!")

        rejected, accepted = [], []
        
        for file in files:
            file_extension = os.path.splitext(file.name)[1]
            
            file.data.seek(0,2)
            file_size = file.data.tell()
            file.data.seek(0)
            
            if (int(file_size / (1024*1024))) >= self.config.max_file_size_mb:
                rejected.append(Rejected(name=file.name, reason=f"{self.config.max_file_size_mb}MB ve üzeri dosya boyutu."))
                file.data.close()

            elif (file_extension.lower()) not in self.config.supported_files:
                rejected.append(Rejected(name=file.name, reason="Desteklenmeyen dosya türü."))
                file.data.close()

            else:
                accepted.append(file)

        return ValidationResult(accepted, rejected)

    def _ingest_file(self, file: FFile):
        data = self._convert(file)
        chunk_list = self._chunk(data, file.name)
        if self.config.save_chunks:
            self._save_chunks(chunk_list, file.name)
        points = self._embed(chunk_list)
        self._store(points)

    def _convert(self, file: FFile):
            byte_data = BytesIO(file.data.read())
            doc = DocumentStream(name=file.name, stream=byte_data)
            data = self.converter.convert(doc).document
            return data

    def _chunk(self, data, file_name) -> list[Chunk]:
        chunks = list(self.chunker.chunk(data))
        chunk_list = []
        for i, chunk in enumerate(chunks):
            chunk_no = i+1
            headings = chunk.meta.headings
            text = self.chunker.contextualize(chunk)
            namespace = str(chunk_no)
            uid = str(uuid.uuid3(uuid.NAMESPACE_DNS, namespace))
            chunk_list.append(Chunk(id=uid, text=text, headings=headings, source=file_name, chunk_no=chunk_no))

        return chunk_list

    def _embed(self, chunks: list[Chunk]) -> list:
        passage = f"passage: "
        texts = [chunk.text for chunk in chunks]
        passage_texts = [passage+text for text in texts]
        embeddings = list(self.dense_model.embed(passage_texts))
        sparse_embeddings = list(self.sparse_model.embed(texts))

        points = []
        for embed, s_embed, chunk in zip(embeddings, sparse_embeddings, chunks):
            points.append(
                models.PointStruct(
                    id=chunk.id,
                    vector={
                        "dense": embed.tolist(),
                        "sparse": models.SparseVector(
                            indices=s_embed.indices.tolist(),
                            values=s_embed.values.tolist()
                        )
                    },
                    payload={
                        "text": chunk.text,
                        "file_name": chunk.source,
                        "headings": chunk.headings,
                        "chunk_no": chunk.chunk_no
                    }
                )
            )

        return points

    def _store(self, points: list) -> None:
        self.client.upsert(
            collection_name=self.config.collection_name,
            points=points
        )

    def ingest(self, files: list[FFile]) -> IngestResult:
        ffiles = self._validate(files)
        succeeded, failed = [], []
        for f in ffiles.accepted:
            try:
                self._ingest_file(f)
                succeeded.append(f.name)

            except Exception:
                logger.exception(f" === {f.name} adlı dosya işlenirken hata === ")
                fail = Failed(name=f.name, detail="Dosya işlenirken hata meydana geldi")
                failed.append(fail)
                continue

        return IngestResult(succeeded=succeeded, failed=failed, rejected=ffiles.rejected)
