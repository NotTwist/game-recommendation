FROM python:3.11-slim

WORKDIR /app

COPY app.py .
COPY config.json .
COPY templates ./templates

RUN pip install flask requests

ENV FLASK_APP=app.py

CMD ["python", "app.py"]
