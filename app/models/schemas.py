from pydantic import BaseModel, Field


# Resposta da rota de verificação de saúde da API
class HealthResponse(BaseModel):
    status: str = "ok"
    provider: str


# Estrutura individual de cada rosto detectado na imagem
class DetectedFace(BaseModel):
    bbox: list[int] = Field(..., description="Coordenadas de delimitação [x1, y1, x2, y2]")
    confidence: float = Field(..., description="Confiança da detecção")


# Resposta da rota de detecção facial
class DetectResponse(BaseModel):
    total: int
    faces: list[DetectedFace]


# Resposta da rota de cadastro de identidade
class RegisterResponse(BaseModel):
    status: str
    identity: str
    samples_processed: int


# Estrutura individual de cada rosto identificado na busca vetorial
class RecognizedFace(BaseModel):
    bbox: list[int]
    identity: str
    similarity: float


# Resposta da rota de reconhecimento facial
class RecognizeResponse(BaseModel):
    total: int
    matches: list[RecognizedFace]


# Resposta da rota de remoção de identidade
class DeleteResponse(BaseModel):
    status: str
    identity: str