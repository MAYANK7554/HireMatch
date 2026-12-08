FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
RUN useradd -m -u 1000 appuser
COPY requirements.txt ./
RUN grep -v '^sentence-transformers' requirements.txt > /tmp/requirements-render.txt && pip install -r /tmp/requirements-render.txt
COPY --chown=appuser:appuser . .
RUN chown appuser:appuser /app
USER appuser
ENV HF_HOME=/home/appuser/.cache/huggingface
ENV CORS_ORIGINS=https://hirematch-two.vercel.app
RUN python -m hirematch build --csv data/naukri_jobs.csv --extractor rules --embedder lsa
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn hirematch.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
