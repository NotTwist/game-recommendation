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


@app.get("/ml/feature_importance")
def ml_feature_importance():
    r = requests.get(f"{CONFIG.ml_url}/feature_importance")
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="ML error")
    return r.json()
