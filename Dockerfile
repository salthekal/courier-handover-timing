FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir numpy lightgbm fastapi uvicorn
COPY service service
# mount the trained files at run time: docker run -v $PWD/models:/app/models -p 8000:8000 handover
ENV MODEL_DIR=/app/models
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
