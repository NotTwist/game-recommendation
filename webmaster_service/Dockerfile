FROM python:3.11-slim

WORKDIR /app

COPY app.py .
COPY config.json .

RUN pip install fastapi uvicorn[standard] pydantic requests

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
