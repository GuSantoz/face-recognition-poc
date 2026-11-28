# Face Recognition & Vector Search PoC

Proof of Concept demonstrating real-time facial detection, 512-dimensional face embedding extraction, and cosine similarity search using **FastAPI**, **InsightFace (SCRFD + ArcFace)**, and **Qdrant**.

## Architecture

1. **Detection (`SCRFD`):** Locates faces and bounding boxes in uploaded images with border padding to preserve edge faces.
2. **Feature Extraction (`ArcFace`):** Generates L2-normalized 512D embeddings per face. Multiple reference photos of the same person are averaged into a single normalized **centroid vector** for deterministic storage.
3. **Vector Search (`Qdrant`):** Indexes centroids using Cosine Similarity (`512D`) for fast top-1 identity matching with configurable confidence thresholds.
4. **Hardware Agnostic:** Automatically selects `CUDAExecutionProvider` when an NVIDIA GPU is available or falls back seamlessly to `CPUExecutionProvider`.

## Quick Start

### Prerequisites
- Docker & Docker Compose (Windows Docker Desktop or Linux)

### Option 1: CPU Mode (Default — Works on any Windows/Mac/Linux machine)

```bash
git clone [https://github.com/](https://github.com/)<your-username>/face-recognition-poc.git
cd face-recognition-poc
docker compose up --build
```

### Option 2: NVIDIA GPU Mode (CUDA Acceleration)

Requires an NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

> **Note:** On the first startup, InsightFace will automatically download the `buffalo_l` model weights (~300 MB) and persist them in a Docker volume.

## Testing via Swagger UI

1. Open **http://localhost:8000/docs** in your browser.
2. **Register an identity (`POST /faces/register`):** Enter a name (e.g., `Ada Lovelace`) and upload 1 to 3 reference photos.
3. **Recognize faces (`POST /faces/recognize`):** Upload a test photo (solo or group) to identify registered people and inspect similarity scores.
4. **Delete an identity (`DELETE /faces/{identity}`):** Remove a registered vector from Qdrant.