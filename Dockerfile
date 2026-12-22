FROM python:3.13-slim AS model
WORKDIR /app
COPY search_techniques.py .
RUN python - <<'PY'
from urllib.request import urlretrieve
from hashlib import file_digest
from search_techniques import MODEL_ID, MODEL_REVISION, MODEL_DIR, MODEL_FILE, MODEL_SHA256

MODEL_DIR.mkdir(parents=True)
for path in (MODEL_FILE, MODEL_DIR / "tokenizer.json"):
    urlretrieve(f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{path.name}", path)
with MODEL_FILE.open("rb") as model:
    if file_digest(model, "sha256").hexdigest() != MODEL_SHA256:
        raise SystemExit("Unexpected model checksum")
PY

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
COPY requirements.txt .
RUN grep -E '^(numpy|onnxruntime|tokenizers)==' requirements.txt > web.txt && pip install --no-cache-dir -r web.txt
COPY --from=model /app/models ./models
COPY . .
USER 10001:10001
EXPOSE 8000
CMD ["python", "server.py", "--host", "0.0.0.0"]
