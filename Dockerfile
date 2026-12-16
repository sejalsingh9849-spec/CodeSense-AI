FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY codesense ./codesense
COPY tests ./tests

EXPOSE 8000

CMD ["python", "-m", "codesense", "--host", "0.0.0.0", "--port", "8000"]
