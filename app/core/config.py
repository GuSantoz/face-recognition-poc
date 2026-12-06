import os
from dataclasses import dataclass


# Centraliza as configurações da aplicação, banco vetorial e modelos de IA via variáveis de ambiente
@dataclass(frozen=True)
class Settings:
    app_title: str = "API de Reconhecimento Facial e Busca Vetorial"
    app_version: str = "1.0.0"

    # Conexão e coleção do Qdrant
    qdrant_host: str = os.getenv("QDRANT_HOST", "qdrant")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "faces_poc")

    # Configurações do InsightFace e limiar padrão de similaridade
    insightface_model: str = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    insightface_root: str = os.getenv("INSIGHTFACE_ROOT", "/root/.insightface")
    default_threshold: float = float(os.getenv("DEFAULT_THRESHOLD", "0.45"))


# Instância global imutável das configurações
settings = Settings()