from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.controllers.face_controller import router as face_router
from app.core.config import settings
from app.services.face_service import face_service


# Inicializa os modelos e a conexão com o banco vetorial antes da API receber requisições
@asynccontextmanager
async def lifespan(_: FastAPI):
    face_service.initialize()
    yield


# Instancia a aplicação FastAPI com as configurações do projeto
app = FastAPI(
    title=settings.app_title,
    description="API para detecção facial e busca por similaridade vetorial utilizando FastAPI, InsightFace e Qdrant.",
    version=settings.app_version,
    lifespan=lifespan,
)

# Registra as rotas de cadastro, reconhecimento e remoção de rostos
app.include_router(face_router)