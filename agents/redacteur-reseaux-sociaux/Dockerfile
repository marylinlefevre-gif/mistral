FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir "mistralai-agents==1.1.0" pandas

WORKDIR /app
COPY . .

CMD ["agents", "run-worker"]
