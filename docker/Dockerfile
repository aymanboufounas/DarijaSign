FROM node:22-bookworm-slim AS ui
WORKDIR /src
COPY frontend/package*.json ./
RUN --mount=type=secret,id=proxy_ca if [ -f /run/secrets/proxy_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/proxy_ca; fi; npm ci --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

FROM scratch AS bundle
COPY ai ai
COPY backend backend
COPY models models
COPY scripts scripts
COPY vision vision
COPY settings.py config.yaml ./
COPY --from=ui /src/dist frontend/dist

FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libportaudio2 libxrender1 libxext6 libsm6 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /app/backend/
RUN --mount=type=secret,id=proxy_ca if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; pip install --no-cache-dir -r backend/requirements.txt
FROM runtime AS pipeline
RUN --mount=type=secret,id=proxy_ca if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; pip install --no-cache-dir 'tensorflow[and-cuda]==2.18.1'
COPY --from=bundle / /app/
ENTRYPOINT ["python","-u","-m","scripts.pipeline","train"]

FROM runtime AS studio
COPY --from=bundle / /app/
CMD ["python","-m","uvicorn","backend.app:live_app","--host","0.0.0.0","--port","3000","--ws-max-size","4000000"]
