from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    provider: str


class DetectedFace(BaseModel):
    bbox: list[int] = Field(..., description="Bounding box [x1, y1, x2, y2]")
    confidence: float = Field(..., description="Detection confidence score")


class DetectResponse(BaseModel):
    total: int
    faces: list[DetectedFace]


class RegisterResponse(BaseModel):
    status: str
    identity: str
    samples_processed: int


class RecognizedFace(BaseModel):
    bbox: list[int]
    identity: str
    similarity: float


class RecognizeResponse(BaseModel):
    total: int
    matches: list[RecognizedFace]


class DeleteResponse(BaseModel):
    status: str
    identity: str