from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import json
from datetime import datetime, timezone

app = FastAPI(title="Storage Service")


class Config(BaseModel):
    storage_dir: str


def load_config() -> Config:
    with open("config.json", "r", encoding="utf-8") as f:
        return Config(**json.load(f))


CONFIG = load_config()
os.makedirs(CONFIG.storage_dir, exist_ok=True)


@app.get("/health")
def health():
    # files = os.listdir(CONFIG.storage_dir)
    return {"status": "ok"}


@app.post("/raw/{name}")
def store_raw(name: str, payload: dict):
    path = os.path.join(CONFIG.storage_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return {"status": "stored", "path": path}


@app.get("/raw/{name}")
def load_raw(name: str):
    path = os.path.join(CONFIG.storage_dir, f"{name}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Not found")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/training_log")
def training_log(info: dict):
    """
    Сохраняем запись об обучении модели.
    """
    ts = datetime.now(timezone.utc).isoformat()
    path = os.path.join(CONFIG.storage_dir, f"training_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return {"status": "logged", "file": path}


@app.get("/training_logs")
def get_training_logs():
    """
    Возвращает список всех сохраненных training logs.
    """
    files = [f for f in os.listdir(CONFIG.storage_dir) if f.startswith(
        "training_") and f.endswith(".json")]
    logs = []
    for f in files:
        path = os.path.join(CONFIG.storage_dir, f)
        with open(path, "r", encoding="utf-8") as file:
            logs.append(json.load(file))
    return {"logs": logs}
