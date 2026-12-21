# Container for CADGEN (Docker runtime).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# runtime shared libraries required by trimesh, scipy, shapely
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install deps first for layer caching
COPY requirements.txt requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

# copy application code
COPY . .

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "gunicorn cadgen.server:app --bind 0.0.0.0:${PORT} --timeout 300 --workers 2"]
