import os
import uuid
import logging
from io import BytesIO
from typing import BinaryIO
from dataclasses import dataclass
from app.domain import Parent, Child
from app.config import Settings
from qdrant_client import QdrantClient, models
from app.ml.models import MLModels, Chunkings
from app.stores.parent_store import ParentStore
from docling.document_converter import DocumentConverter, DocumentStream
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
        self.tokenizer = chunkings.tokenizer
        self.parent_tokenizer = chunkings.parent_tokenizer
        self.parent_chunker = chunkings.parent_chunker
        self.child_chunker = chunkings.child_chunker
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
        parents, children = self._chunk(data, file.name)
        points = self._embed(children)
        self._store(parents, points)

    def _convert(self, file: FFile):
        try:
            byte_data = BytesIO(file.data.read())
            doc = DocumentStream(name=file.name, stream=byte_data)
            data = self.converter.convert(doc).document
            return data
        
        finally:
            byte_data.close()

    def _chunk(self, data, source):
        parents, children = [], []
        chunks = list(self.parent_chunker.chunk(data))
        for i, chunk in enumerate(chunks):
            chunk_no = i+1
            headings = chunk.meta.headings
            text = self.parent_chunker.contextualize(chunk)
            namespace = source + str(chunk_no)
            uid = str(uuid.uuid3(uuid.NAMESPACE_DNS, namespace))
            parents.append(Parent(id=uid, text=text, headings=headings, source=source, chunk_no=chunk_no))

        for parent in parents:
            child_chunks = self.child_chunker(parent.text)
            children.extend(Child(parent_id=parent.id, text=cc, source=parent.source, chunk_no=i+1) for i, cc in enumerate(child_chunks))

        return parents, children

    def _embed(self, children: list[Child]) -> list:
        passage = f"passage: "
        texts = [child.text for child in children]
        passage_texts = [passage+text for text in texts]
        embeddings = list(self.dense_model.embed(passage_texts))
        sparse_embeddings = list(self.sparse_model.embed(texts))

        points = []
        for embed, s_embed, child in zip(embeddings, sparse_embeddings, children):
            namespace = str(child.parent_id) + str(child.chunk_no)
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid3(uuid.NAMESPACE_DNS, namespace)),
                    vector={
                        "dense": embed.tolist(),
                        "sparse": models.SparseVector(
                            indices=s_embed.indices.tolist(),
                            values=s_embed.values.tolist()
                        )
                    },
                    payload={
                        "parent_id": child.parent_id,
                        "text": child.text,
                        "file_name": child.source,
                        "chunk_no": child.chunk_no
                    }
                )
            )

        return points

    def _store(self, parents: list[Parent], points: list) -> None:
        
        self.ps.save_parent(parents)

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
