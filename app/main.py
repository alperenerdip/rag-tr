import app.api.routes.retrieval as rt
import app.api.routes.ingest as ing
import app.api.routes.chat as chat
from fastapi import FastAPI
from app.config import Settings
from app.container import build_container
from contextlib import asynccontextmanager, ExitStack

@asynccontextmanager
async def lifespan(app: FastAPI):
    with ExitStack() as stack:
        app.state.container = build_container(Settings(), stack)
        yield

app = FastAPI(lifespan=lifespan)

app.include_router(rt.router)
app.include_router(ing.router)
app.include_router(chat.router)