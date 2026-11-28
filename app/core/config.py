import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_title: str = "Face Recognition Vector Search PoC"
    app_version: str = "1.0.0"
    qdrant_host: str = os.getenv("QDRANT_HOST", "qdrant")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "faces_poc")
    insightface_model: str = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    insightface_root: str = os.getenv("INSIGHTFACE_ROOT", "/root/.insightface")
    default_threshold: float = float(os.getenv("DEFAULT_THRESHOLD", "0.45"))


settings = Settings()