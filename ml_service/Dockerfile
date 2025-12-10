FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .

RUN pip install -r requirements.txt

COPY app.py .
COPY train.py .
COPY recommend.py .
COPY config.json .


CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8003"]
