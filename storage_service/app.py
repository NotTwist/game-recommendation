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


@app.post("/incremental_dataset/append")
def append_to_dataset(batch: dict):
    """
    Добавляет батч игр в накопительный датасет.
    batch = {"data": [...games...]}
    """
    dataset_path = os.path.join(CONFIG.storage_dir, "incremental_dataset.json")
    
    # Загружаем существующий датасет или создаем новый
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    else:
        dataset = {"total_batches": 0, "games": {}}
    
    # Добавляем новые игры
    for item in batch.get("data", []):
        app_id = str(item["app_id"])
        dataset["games"][app_id] = item["game"]
    
    dataset["total_batches"] += 1
    dataset["last_batch_timestamp"] = datetime.now(timezone.utc).isoformat()
    
    # Сохраняем обновленный датасет
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    return {
        "status": "appended",
        "total_batches": dataset["total_batches"],
        "total_games": len(dataset["games"])
    }


@app.get("/incremental_dataset/current")
def get_current_dataset():
    """
    Возвращает текущий накопительный датасет.
    """
    dataset_path = os.path.join(CONFIG.storage_dir, "incremental_dataset.json")
    
    if not os.path.exists(dataset_path):
        return {
            "total_batches": 0,
            "total_games": 0,
            "games": {}
        }
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/incremental_dataset/reset")
def reset_dataset():
    """
    Сбрасывает накопительный датасет.
    """
    dataset_path = os.path.join(CONFIG.storage_dir, "incremental_dataset.json")
    if os.path.exists(dataset_path):
        os.remove(dataset_path)
    return {"status": "reset"}
