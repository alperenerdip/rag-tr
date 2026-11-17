from fastapi import FastAPI
import ingest
import retrieve
import rag
import test

app = FastAPI()

app.include_router(ingest.router)
app.include_router(retrieve.router)
app.include_router(rag.router)
app.include_router(test.router)