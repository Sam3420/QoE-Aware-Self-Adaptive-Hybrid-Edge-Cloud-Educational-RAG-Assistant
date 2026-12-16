# One image with everything: React web app, FastAPI server, Ollama and its two models, speech libraries.
#   docker build -t qoe-assistant .
#   docker run --init --name qoe-assistant -p 127.0.0.1:8501:8501 -v "${PWD}/.env:/app/.env:ro" -v qoe-data:/app/data qoe-assistant

# The React app is built here; only the built files go into the final image.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Ollama without its GPU libraries (several GB): the container runs the local model on the CPU.
FROM ollama/ollama:0.40.19 AS ollama
RUN rm -rf /usr/lib/ollama/cuda* /usr/lib/ollama/rocm* /usr/lib/ollama/mlx* /usr/lib/ollama/vulkan*

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

# Outside /app/data, so the data volume never hides the models baked in here.
ENV OLLAMA_MODELS=/opt/ollama-models \
    HF_HOME=/app/data/huggingface \
    PYTHONUNBUFFERED=1
RUN ollama serve & until ollama list >/dev/null 2>&1; do sleep 1; done; \
    ollama pull gemma3:1b && ollama pull nomic-embed-text

WORKDIR /app
COPY requirements.txt requirements-speech.txt ./
# CPU torch first: the default Linux wheel pulls in the whole CUDA stack.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt -r requirements-speech.txt

COPY . .
COPY --from=web /web/dist frontend/dist

EXPOSE 8501
# The container stops if either process dies.
CMD ["bash", "-c", "ollama serve & until ollama list >/dev/null 2>&1; do sleep 1; done; python -m uvicorn webapi.main:app --host 0.0.0.0 --port 8501 & wait -n"]
