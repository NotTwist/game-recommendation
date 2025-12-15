# ml_service/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import os
import pickle
from datetime import datetime

from train import train_features
from recommend import recommend, model_report

import requests  # чтобы слать логи в Storage

app = FastAPI(title="ML Service")

CONFIG_PATH = "config.json"


class Config(BaseModel):
    data_path: str
    model_path: str
    storage_url: str | None = None


def load_config() -> Config:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return Config(**json.load(f))


CONFIG = load_config()

ARTIFACTS = None


def load_artifacts():
    global ARTIFACTS
    if not os.path.exists(CONFIG.model_path):
        ARTIFACTS = None
        return
    with open(CONFIG.model_path, "rb") as f:
        ARTIFACTS = pickle.load(f)


load_artifacts()


class TrainResponse(BaseModel):
    status: str
    games: int


class RecommendRequest(BaseModel):
    games: list[str]
    top_n: int = 10


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": ARTIFACTS is not None
    }


@app.post("/train", response_model=TrainResponse)
def train():
    global ARTIFACTS
    
    # Получаем текущий накопительный датасет из Storage
    try:
        r = requests.get(f"{CONFIG.storage_url}/incremental_dataset/current", timeout=5)
        if r.status_code == 200:
            incremental_data = r.json()
            games_dict = incremental_data.get("games", {})
        else:
            games_dict = {}
    except Exception as e:
        print("Warning: Could not fetch incremental dataset:", e)
        games_dict = {}
    
    # Если есть накопленные данные, используем их, иначе используем файл
    if games_dict:
        artifacts = train_features(games_dict, CONFIG.model_path)
    else:
        artifacts = train_features(CONFIG.data_path, CONFIG.model_path)
    
    ARTIFACTS = artifacts

    # логируем в Storage
    if CONFIG.storage_url:
        try:
            info = {
                "timestamp": datetime.utcnow().isoformat(),
                "num_games": len(artifacts["df"])
            }
            requests.post(f"{CONFIG.storage_url}/training_log",
                          json=info, timeout=2)
        except Exception as e:
            print("Failed to log training:", e)

    return {"status": "ok", "games": len(ARTIFACTS["df"])}


@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    if ARTIFACTS is None:
        raise HTTPException(status_code=400, detail="Model not trained yet")

    res = recommend(ARTIFACTS, req.games, top_n=req.top_n)
    return {"recommendations": res}


@app.get("/model_report")
def model_report_endpoint():
    if ARTIFACTS is None:
        raise HTTPException(status_code=400, detail="Model not trained yet")
    report = model_report(ARTIFACTS, CONFIG.storage_url)
    return report
