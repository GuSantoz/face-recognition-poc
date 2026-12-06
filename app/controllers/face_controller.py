from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.core.config import settings
from app.models.schemas import (
    DeleteResponse,
    DetectResponse,
    HealthResponse,
    RecognizeResponse,
    RegisterResponse,
)
from app.services.face_service import face_service

router = APIRouter(tags=["Reconhecimento Facial"])


# Verifica o status da API e qual provedor de hardware (CPU/GPU) está ativo
@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", provider=face_service.active_provider)


# Detecta rostos na imagem enviada e retorna as coordenadas e confiança
@router.post("/faces/detect", response_model=DetectResponse)
async def detect_faces(file: UploadFile = File(...)):
    try:
        faces = face_service.detect(await file.read())
        return DetectResponse(total=len(faces), faces=faces)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# Cadastra uma identidade gerando um vetor centroide a partir de 1 ou mais fotos
@router.post("/faces/register", response_model=RegisterResponse)
async def register_identity(
    identity: str = Form(..., description="Nome ou identificador único da pessoa"),
    files: list[UploadFile] = File(..., description="Uma ou mais fotos de referência"),
):
    try:
        images_bytes = [await f.read() for f in files]
        processed = face_service.register(identity=identity, images_bytes=images_bytes)
        return RegisterResponse(
            status="registered",
            identity=identity.strip(),
            samples_processed=processed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# Compara os rostos da foto enviada com os vetores salvos no banco vetorial
@router.post("/faces/recognize", response_model=RecognizeResponse)
async def recognize_faces(
    file: UploadFile = File(...),
    threshold: float = Form(settings.default_threshold, ge=0.0, le=1.0),
):
    try:
        matches = face_service.recognize(await file.read(), threshold=threshold)
        return RecognizeResponse(total=len(matches), matches=matches)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# Remove uma identidade cadastrada da coleção no Qdrant
@router.delete("/faces/{identity}", response_model=DeleteResponse)
def delete_identity(identity: str):
    if not face_service.delete(identity):
        raise HTTPException(status_code=404, detail=f"Identidade '{identity}' não encontrada.")
    return DeleteResponse(status="deleted", identity=identity.strip())