from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.controllers.face_controller import router as face_router
from app.core.config import settings
from app.services.face_service import face_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    face_service.initialize()
    yield


app = FastAPI(
    title=settings.app_title,
    description="Clean layered architecture PoC for facial detection and vector similarity search.",
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(face_router)