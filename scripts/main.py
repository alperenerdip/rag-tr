from fastapi import FastAPI
import scripts.ingest as ingest
import scripts.retrieval as retrieval
import scripts.rag as rag
import scripts.pc_ingest as pc

app = FastAPI()

app.include_router(ingest.router)
app.include_router(retrieval.router)
app.include_router(rag.router)
app.include_router(pc.router)