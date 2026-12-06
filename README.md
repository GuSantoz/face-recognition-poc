# 🔍 Face Recognition & Vector Search PoC

Prova de Conceito que demonstra detecção facial em tempo real, extração de vetores faciais de **512 dimensões** e busca por similaridade de cosseno utilizando **FastAPI**, **InsightFace (SCRFD + ArcFace)** e **Qdrant**.

> **Nota:** Este repositório utiliza dados fictícios para demonstrar boas práticas de arquitetura em camadas, conteinerização com Docker (CPU/GPU) e busca vetorial em tempo real.

---

## 🏗️ Arquitetura do Projeto

O projeto segue uma arquitetura em camadas **(MVC / Services)** para desacoplar os endpoints HTTP, o motor de visão computacional e a persistência vetorial:

```text
face-recognition-poc/
├── app/
│   ├── __init__.py
│   ├── main.py                  # Inicializador FastAPI e configuração da aplicação
│   ├── api/
│   │   └── routes.py            # Camada de Controle (Endpoints HTTP / Upload)
│   ├── services/
│   │   └── vision_service.py    # Regra de Negócio (SCRFD + ArcFace + Centroides)
│   ├── repositories/
│   │   └── vector_repo.py       # Persistência e Busca (Qdrant - Cosine 512D)
│   └── schemas/
│       └── face_schema.py       # Contratos de entrada e saída (Pydantic)
├── Dockerfile
├── docker-compose.yml           # Ambiente padrão (CPU)
├── docker-compose.gpu.yml       # Sobrescrita para aceleração NVIDIA GPU (CUDA)
├── requirements.txt
├── .gitignore
└── README.md
```

### Pipeline Técnico
1. **Detecção (`SCRFD`):** Localiza rostos e caixas delimitadoras (*bounding boxes*) nas imagens enviadas, aplicando margem (**padding**) para preservar rostos próximos às bordas.
2. **Extração de Características (`ArcFace`):** Gera embeddings de **512D normalizados em L2** para cada rosto. Quando múltiplas fotos de referência da mesma pessoa são enviadas, o sistema calcula a média e gera um vetor único normalizado (**centroide**) para armazenamento determinístico.
3. **Busca Vetorial (`Qdrant`):** Indexa os centroides utilizando **Similaridade de Cosseno (512D)** para identificação rápida com limiares de confiança (**thresholds**) configuráveis.
4. **Adaptação a Hardware (`CPU / GPU`):** Seleciona automaticamente o `CUDAExecutionProvider` quando há uma GPU NVIDIA disponível ou alterna para o `CPUExecutionProvider`.

---

## 🚀 Como Clonar e Executar do Zero

### Pré-requisitos
- **Git** instalado
- **Docker & Docker Compose** (Docker Desktop no Windows/Mac ou Docker Engine no Linux)

### 1. Clone o repositório e acesse a pasta
```bash
git clone https://github.com/GuSantoz/face-recognition-poc.git
cd face-recognition-poc
```

### 2. Escolha o modo de execução

**Opção A: Modo CPU (Padrão — Funciona em qualquer máquina Windows, Mac ou Linux)**
```bash
docker compose up --build
```

**Opção B: Modo GPU NVIDIA (Aceleração CUDA)**  
*Requer uma GPU NVIDIA e o NVIDIA Container Toolkit instalados:*
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

> **Nota:** Na primeira inicialização, o InsightFace fará o download automático dos pesos do modelo `buffalo_l` (~300 MB) e os salvará de forma persistente em um volume Docker.

---

## 🧪 Testando a API via Swagger UI

Com os containers em execução, siga o passo a passo abaixo para validar todo o ciclo da aplicação:

1. Abra o navegador em: **`http://localhost:8000/docs`**
2. **Cadastrar uma identidade (`POST /faces/register`):**
   - Informe um nome (ex.: `Edson Arantes do Nascimento (Pelé)`) e faça o upload de **1 a 3 fotos de referência** da pessoa (o sistema calculará o vetor centroide).
3. **Reconhecer rostos (`POST /faces/recognize`):**
   - Envie uma foto de teste (individual ou em grupo) para identificar as pessoas cadastradas e inspecionar os **scores de similaridade**.
4. **Remover uma identidade (`DELETE /faces/{identity}`):**
   - Exclua um vetor cadastrado diretamente da coleção no Qdrant.
**VÍDEO DEMOSNTRATIVO:**

https://github.com/user-attachments/assets/700e829c-32f7-48e3-99cd-8dd79b8fb4ce


---

## 🛠️ Stack Tecnológica
- **Python & FastAPI** (API REST & Validação Pydantic)
- **InsightFace — SCRFD & ArcFace** (Detecção Facial & Embeddings 512D)
- **Qdrant** (Banco de Dados Vetorial & Cosine Similarity)
- **Docker & Docker Compose** (Suporte híbrido CPU / NVIDIA CUDA)
