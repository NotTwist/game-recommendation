from fastapi import FastAPI
import requests

app = FastAPI()

COLLECTOR = "http://collector:8001"
STORAGE = "http://storage:8002"
ML = "http://ml:8003"


@app.get("/")
def index():
    return {"service": "API Gateway"}


@app.get("/get_batch")
def get_batch(start: int = 0):
    return requests.get(f"{COLLECTOR}/batch?start={start}").json()


@app.post("/train")
def train_model():
    return requests.post(f"{ML}/train").json()


@app.post("/recommend")
def recommend(games: list):
    return requests.post(f"{ML}/recommend", json={"games": games}).json()
