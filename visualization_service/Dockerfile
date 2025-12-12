FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y curl

COPY app.py .
COPY config.json .
COPY templates ./templates

RUN pip install flask requests

ENV FLASK_APP=app.py

CMD ["python", "app.py"]
