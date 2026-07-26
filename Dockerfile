FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY static/ static/
COPY vectorstore/ vectorstore/

ENV PORT=8080
EXPOSE 8080

CMD exec uvicorn src.app:app --host 0.0.0.0 --port ${PORT}
