# Stage 1: Build frontend
FROM node:22-bookworm-slim AS frontend-builder
WORKDIR /app/frontend
COPY src/app/frontend/package.json src/app/frontend/package-lock.json* ./
RUN npm ci --legacy-peer-deps
COPY src/app/frontend/ ./
ENV NEXT_TELEMETRY_DISABLED=1
ENV NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
RUN npm run build

# Stage 2: Runtime (Python + Node.js for frontend server)
# Mirror the repository src/ layout under /app with PYTHONPATH=/app so
# `uvicorn src.engine.main:app` resolves src.engine, src.harness, and src.common.
FROM python:3.11-slim-bookworm
WORKDIR /app

# Install Node.js for frontend production server
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for layer caching
COPY src/app/backend/requirements.txt src/app/backend/pyproject.toml src/app/backend/
RUN pip install --no-cache-dir -r src/app/backend/requirements.txt

# Copy full src/ tree (src/engine, src/harness, src/common, src/app/backend/alembic.ini,
# src/app/backend/migrations/, desktop orb assets, etc.; .dockerignore strips build artifacts)
COPY src/ src/

# Copy frontend build output
COPY --from=frontend-builder /app/frontend/.next/ /app/src/app/frontend/.next/
COPY --from=frontend-builder /app/frontend/package.json /app/src/app/frontend/package.json
COPY --from=frontend-builder /app/frontend/node_modules /app/src/app/frontend/node_modules
COPY src/app/frontend/next.config.ts /app/src/app/frontend/next.config.ts

# OTLP receiver endpoint (backend listens directly, no OTel Collector needed)
EXPOSE 8000
# Frontend
EXPOSE 3000

ENV PYTHONPATH=/app
ENV TOKEN_TOOL_DATA_DIR=/data
ENV NEXT_TELEMETRY_DISABLED=1
ENV PYTHONUNBUFFERED=1

COPY src/app/docker/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

VOLUME ["/data"]
ENTRYPOINT ["/app/entrypoint.sh"]
