import time
import uuid
import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.core.config import settings


class FaceService:
    def __init__(self) -> None:
        self.analyzer: FaceAnalysis | None = None
        self.qdrant: QdrantClient | None = None
        self.active_provider: str = "CPUExecutionProvider"

    def initialize(self) -> None:
        available = ort.get_available_providers()
        use_gpu = "CUDAExecutionProvider" in available
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        ctx_id = 0 if use_gpu else -1

        self.active_provider = "CUDAExecutionProvider" if use_gpu else "CPUExecutionProvider"
        self.analyzer = FaceAnalysis(
            name=settings.insightface_model,
            root=settings.insightface_root,
            providers=providers,
        )
        self.analyzer.prepare(ctx_id=ctx_id, det_size=(640, 640))
        self.qdrant = self._connect_qdrant()

    def _connect_qdrant(self, retries: int = 10, delay: float = 1.5) -> QdrantClient:
        for attempt in range(1, retries + 1):
            try:
                client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
                collections = [c.name for c in client.get_collections().collections]
                if settings.qdrant_collection not in collections:
                    client.create_collection(
                        collection_name=settings.qdrant_collection,
                        vectors_config=models.VectorParams(
                            size=512,
                            distance=models.Distance.COSINE,
                        ),
                    )
                return client
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(delay)

    @staticmethod
    def _decode_and_pad(image_bytes: bytes, pad: int = 80) -> np.ndarray:
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid or corrupted image file.")
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    def detect(self, image_bytes: bytes) -> list[dict]:
        img = self._decode_and_pad(image_bytes)
        faces = self.analyzer.get(img)
        return [
            {
                "bbox": [max(0, int(coord) - 80) for coord in face.bbox],
                "confidence": round(float(face.det_score), 4),
            }
            for face in faces
        ]

    def register(self, identity: str, images_bytes: list[bytes]) -> int:
        embeddings = []
        for raw in images_bytes:
            img = self._decode_and_pad(raw)
            faces = self.analyzer.get(img)
            if not faces:
                continue
            largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            embeddings.append(largest_face.normed_embedding)

        if not embeddings:
            raise ValueError("No valid faces detected in the provided images.")

        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, identity.strip().lower()))

        self.qdrant.upsert(
            collection_name=settings.qdrant_collection,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=centroid.tolist(),
                    payload={"identity": identity.strip()},
                )
            ],
        )
        return len(embeddings)

    def recognize(self, image_bytes: bytes, threshold: float) -> list[dict]:
        img = self._decode_and_pad(image_bytes)
        faces = self.analyzer.get(img)
        matches = []

        for face in faces:
            hits = self.qdrant.search(
                collection_name=settings.qdrant_collection,
                query_vector=face.normed_embedding.tolist(),
                limit=1,
                score_threshold=threshold,
            )
            best_match = hits[0] if hits else None
            matches.append({
                "bbox": [max(0, int(coord) - 80) for coord in face.bbox],
                "identity": best_match.payload["identity"] if best_match else "unknown",
                "similarity": round(float(best_match.score), 4) if best_match else 0.0,
            })

        return matches

    def delete(self, identity: str) -> bool:
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, identity.strip().lower()))
        existing = self.qdrant.retrieve(collection_name=settings.qdrant_collection, ids=[point_id])
        if not existing:
            return False

        self.qdrant.delete(
            collection_name=settings.qdrant_collection,
            points_selector=models.PointIdsList(points=[point_id]),
        )
        return True


face_service = FaceService()