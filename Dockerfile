FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc

WORKDIR /app

# Dépendances système minimales (curl pour le healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY LICENSE ./
COPY app/ ./app/

# Non-root user, persistent SQLite WAL directory, and Prometheus multiprocess directory
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /data /tmp/prometheus_multiproc \
    && chown -R appuser:appuser /app /data /tmp/prometheus_multiproc

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/v1/health || exit 1

ENTRYPOINT ["/bin/sh", "-c", "rm -rf /tmp/prometheus_multiproc/* && exec \"$@\"", "--"]

# --no-access-log : une ligne par requête garderait la position demandée dans le journal du conteneur (les compteurs sont dans /metrics).
# --timeout-keep-alive 75 : uvicorn ferme sinon une connexion inactive après 5 s, comme le client httpx de Vigie API la garde 5 s ;
# à ~94 ms d'aller-retour, une requête partie entre 4,9 et 5 s de repos tombait sur la fermeture (« Server disconnected without
# sending a response », mesuré le 24/11/2026). Le serveur doit garder une connexion plus longtemps que ses clients.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--timeout-keep-alive", "75", "--no-access-log"]
