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

router = APIRouter(tags=["Facial Recognition"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", provider=face_service.active_provider)


@router.post("/faces/detect", response_model=DetectResponse)
async def detect_faces(file: UploadFile = File(...)):
    try:
        faces = face_service.detect(await file.read())
        return DetectResponse(total=len(faces), faces=faces)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/faces/register", response_model=RegisterResponse)
async def register_identity(
    identity: str = Form(..., description="Name or unique label of the person"),
    files: list[UploadFile] = File(..., description="One or more reference photos"),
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


@router.delete("/faces/{identity}", response_model=DeleteResponse)
def delete_identity(identity: str):
    if not face_service.delete(identity):
        raise HTTPException(status_code=404, detail=f"Identity '{identity}' not found.")
    return DeleteResponse(status="deleted", identity=identity.strip())