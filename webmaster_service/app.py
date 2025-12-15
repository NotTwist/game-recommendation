from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import requests


class Config(BaseModel):
    collector_url: str
    storage_url: str
    ml_url: str


with open("config.json", "r", encoding="utf-8") as f:
    CONFIG = Config(**json.load(f))

app = FastAPI(title="WebMaster Gateway")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/collector/batch")
def collector_batch(start: int = 0, size: int = 100):
    r = requests.get(f"{CONFIG.collector_url}/batch",
                     params={"start": start, "size": size})
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Collector error")
    return r.json()


@app.get("/collector/next_batch")
def collector_next_batch(size: int = 100):
    r = requests.get(f"{CONFIG.collector_url}/batch/next",
                     params={"size": size})
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Collector error")
    return r.json()


@app.get("/collector/batch_state")
def collector_batch_state():
    r = requests.get(f"{CONFIG.collector_url}/batch/state")
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Collector error")
    return r.json()


@app.post("/collector/reset")
def collector_reset():
    r = requests.get(f"{CONFIG.collector_url}/batch/reset")
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Collector error")
    return r.json()


@app.post("/ml/train")
def ml_train():
    r = requests.post(f"{CONFIG.ml_url}/train")
    return r.json()


class RecommendRequest(BaseModel):
    games: list[str]
    top_n: int = 10


@app.post("/ml/recommend")
def ml_recommend(req: RecommendRequest):
    r = requests.post(f"{CONFIG.ml_url}/recommend", json=req.dict())
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="ML error")
    return r.json()


@app.get("/ml/model_report")
def ml_model_report():
    r = requests.get(f"{CONFIG.ml_url}/model_report")
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="ML error")
    return r.json()


@app.post("/dataset/append_batch")
def dataset_append_batch(batch: dict):
    r = requests.post(
        f"{CONFIG.storage_url}/incremental_dataset/append", json=batch)
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Storage error")
    return r.json()


@app.get("/dataset/current")
def dataset_current():
    r = requests.get(f"{CONFIG.storage_url}/incremental_dataset/current")
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Storage error")
    return r.json()


@app.post("/dataset/reset")
def dataset_reset():
    r = requests.post(f"{CONFIG.storage_url}/incremental_dataset/reset")
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Storage error")
    return r.json()


@app.post("/collector/set_index")
def collector_set_index(index: int):
    r = requests.post(f"{CONFIG.collector_url}/batch/set_index",
                      params={"index": index})
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Collector error")
    return r.json()


@app.post("/collector/prefill_dataset")
def collector_prefill_dataset(index: int):
    r = requests.post(f"{CONFIG.collector_url}/batch/prefill",
                      params={"index": index})
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="Collector error")
    return r.json()
