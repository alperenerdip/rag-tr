import scripts.routes.retrieval as rt
import scripts.routes.ingest as ing
from fastapi import FastAPI
from scripts.config import Settings
from contextlib import asynccontextmanager, ExitStack
from scripts.container import build_container

@asynccontextmanager
async def lifespan(app: FastAPI):
    with ExitStack() as stack:
        app.state.container = build_container(Settings(), stack)
        yield
                
app = FastAPI(lifespan=lifespan)

app.include_router(rt.router)
app.include_router(ing.router)
