""" parent-child stratejisi denemesi """

import os
import uuid
import redis
import scripts.mau as mau
from io import BytesIO
from typing import Annotated
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from qdrant_client import models
from scripts.collection import client, create_collection
from docling.document_converter import DocumentConverter, DocumentStream
from dotenv import load_dotenv
load_dotenv()

router = APIRouter()
COLLECTION_NAME = os.getenv("PC_COLLECTION_NAME")
R_PORT = os.getenv("R_PORT")
r = redis.Redis(host="localhost", port=R_PORT, decode_responses=True)

@router.post("/pc-ingest")
def ingest(files: Annotated[list[UploadFile], File()], page_level: bool = Form()):
    """
    Uzun metin, makale, kitap gibi dosyalarda 'page_level=false' kullanılmalı. Ders konu anlatım dosyaları gibi her sayfanın başlık + içerik formatında olduğu
    durumlarda ise 'page_level=true' kullanmak daha verimli olacaktır.
    """
    assert len(files) <= 10, HTTPException(status_code=502, detail="Tek seferde en fazla 10 adet dosya yüklenebilir.")
    
    rejected = []
    processed = []
    
    for file in files:
        file_extension = os.path.splitext(file.filename)[1]
        
        if (int(file.size / (1024*1024))) >= 10:
            rejected.append({"file_name": file.filename, "reason": "10MB ve üzeri dosya boyutu."})
        
        elif (file_extension.lower()) not in (".pdf", ".docx", ".xlsx", ".pptx"):
            rejected.append({"file_name": file.filename, "reason": "Desteklenmeyen dosya türü."})
        
        else:
            processed.append(file)
        
    try:
        if len(processed) < 1:
            detail = {
                "status": "failed",
                "detail": "İşlenmeye uygun dosya bulunamadı",
                "rejected_files": rejected
            }
            raise HTTPException(status_code=400, detail=detail)
        
        if not client.collection_exists(COLLECTION_NAME):
            create_collection()
            
        converter = DocumentConverter(show_progress=True)
        for file in processed:
            bytes = BytesIO(file.file.read())
            doc = DocumentStream(name=file.filename, stream=bytes)
            data = converter.convert(doc).document
            
            parents = []
            if page_level:
                for i in range(data.num_pages()):
                    chunk = data.export_to_markdown(page_no=i+1)
                    parents.append((chunk, str(uuid.uuid4()), "", i+1))
                    
            else:
                chunks = list(mau.chunker.chunk(data))
                for i, chunk in enumerate(chunks):
                    text = mau.chunker.contextualize(chunk)
                    parents.append((text, str(uuid.uuid4()), chunk.meta.headings, i+1))
            
            children = []
            for t in parents:
                text, id, headings, chunk_no = t
                head = " | ".join(headings)
                r.hset(id, mapping={"text": text, "headings": head, "chunk_no": chunk_no, "source": file.filename})
                r.expire(id, 3600)
                chunker = mau.child_chunker.chunkerify(mau.tokenizer_model, 316)
                child_chunks = chunker(text)
                for c in child_chunks:
                    children.append((c, id))
                
            tokens = [mau.tokenizer_model.encode(m[0]) for m in children]
            
            file_name = os.path.splitext(file.filename)[0]
            parent_path = f"scripts/chunks/{file_name}-P.txt"
            child_path = f"scripts/chunks/{file_name}-C.txt"
            
            with open(parent_path, "w", encoding="utf-8") as f:
                for idx, p in enumerate(parents):
                    f.write(f"================== CHUNK {idx+1} ID {p[1]} ==================\n")
                    f.write(f"{p[0]}\n\n")
            
            texts = []       
            with open(child_path, "w", encoding="utf-8") as f:
                for idx, (c, token) in enumerate(zip(children, tokens)):
                    texts.append(c[0])
                    f.write(f"================== CHUNK {idx+1} TOKEN LEN {len(token)} ID {c[1]} ==================\n")
                    f.write(f"{c[0]}\n\n")
            
            embeddings = list(mau.dense_model.embed(texts))
            sparse_embeddings = list(mau.sparse_model.embed(texts))
            
            points = []
            for idx, (embed, s_embed, c) in enumerate(zip(embeddings, sparse_embeddings, children)):
                points.append(
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector={
                            "dense": embed.tolist(),
                            "sparse": models.SparseVector(
                                indices=s_embed.indices.tolist(),
                                values=s_embed.values.tolist()
                            )
                        },
                        payload={
                            "parent_id": c[1],
                            "text": c[0],
                            "file_name": file.filename,
                            "chunk_no": idx+1
                        }
                    )
                )
                
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            
            print(f"===== {file.filename} ({len(points)} chunk) adlı dosya {COLLECTION_NAME} koleksiyonuna başarıyla eklendi. ===== ")
        
        if len(rejected) > 0:
            return {
                "status": "warning",
                "detail": f"{len(rejected)} adet dosya işlenemedi. -- {len(processed)} adet dosya başarılı bir şekilde işlendi.",
                "rejected_files_info": rejected
            }
            
        return {
            "status": "success",
            "message": f"{len(processed)} adet dosya {COLLECTION_NAME} koleksiyonuna eklendi."
        }
        
    except HTTPException:
        raise
        
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Hata meydana geldi. {e}")
    