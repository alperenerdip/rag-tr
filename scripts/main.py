from fastapi import FastAPI
import scripts.ingest as ingest
import scripts.retrieval as retrieval
import scripts.rag as rag
import scripts.nli as nli

app = FastAPI()

app.include_router(ingest.router)
app.include_router(retrieval.router)
app.include_router(rag.router)
app.include_router(nli.router)
