FROM python:3.12-slim

WORKDIR /app

# Hugging Face Spaces run as a non-root user; cache models under a writable path
ENV HF_HOME=/tmp/hf_cache \
    PYTHONUNBUFFERED=1 \
    PORT=7860

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 7860

# Single worker avoids loading the BERT model multiple times into RAM
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
