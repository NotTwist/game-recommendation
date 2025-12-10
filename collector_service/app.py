from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import os

app = FastAPI(title="Collector Service")


class Config(BaseModel):
    dataset_path: str
    batch_size: int


def load_config() -> Config:
    with open("config.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return Config(**data)


CONFIG = load_config()

if not os.path.exists(CONFIG.dataset_path):
    raise RuntimeError(f"Dataset not found at {CONFIG.dataset_path}")

with open(CONFIG.dataset_path, "r", encoding="utf-8") as f:
    raw = json.load(f)

# Преобразуем dict {app_id: game_info} → список пар
GAMES = list(raw.items())
TOTAL = len(GAMES)


@app.get("/health")
def health():
    return {"status": "ok", "total_games": TOTAL}


@app.get("/batch")
def get_batch(start: int = 0, size: int | None = None):
    """
    Возвращает батч игр из локального games.json.
    Это имитация загрузки данных из внешнего источника.
    """
    if size is None:
        size = CONFIG.batch_size

    if start < 0 or start >= TOTAL:
        raise HTTPException(status_code=400, detail="Invalid start index")

    end = min(start + size, TOTAL)
    batch = GAMES[start:end]
    # batch = [(app_id, game_info), ...]
    return {
        "start": start,
        "end": end,
        "total": TOTAL,
        "batch_size": size,
        "data": [
            {"app_id": app_id, "game": game}
            for app_id, game in batch
        ]
    }


@app.get("/game/{app_id}")
def get_game(app_id: str):
    """
    Возвращает одну игру по app_id.
    """
    if app_id not in raw:
        raise HTTPException(status_code=404, detail="Game not found")
    return {"app_id": app_id, "game": raw[app_id]}
