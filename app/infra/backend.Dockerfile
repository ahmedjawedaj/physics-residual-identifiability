# Build from physics-residual-identifiability:  docker compose -f app/compose.yaml build backend
# The context is cut down by /.dockerignore (a whitelist). app/scripts/stage_container_tree.py proves that slim tree boots the API.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv/project
# CPU-only PyTorch keeps the image small. The checkpoints are tiny graph networks and run on CPU.
RUN pip install --default-timeout=180 --retries 8 --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3,<3' \
 && pip install --default-timeout=180 --retries 8 'numpy>=1.26,<3' 'scipy>=1.12,<2' 'fastapi>=0.115,<1' 'uvicorn>=0.30,<1' 'pydantic>=2,<3'
COPY . /srv/project
RUN useradd --system --no-create-home physcope && mkdir -p /srv/runs && chown physcope /srv/runs
USER physcope
ENV PHYSCOPE_RUNS_DIR=/srv/runs
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
