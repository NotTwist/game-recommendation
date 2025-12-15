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

# Глобальное состояние для отслеживания текущего батча
CURRENT_BATCH_INDEX = 0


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


@app.get("/batch/next")
def get_next_batch(size: int | None = None):
    """
    Возвращает следующий батч и увеличивает индекс.
    """
    global CURRENT_BATCH_INDEX

    if size is None:
        size = CONFIG.batch_size

    if CURRENT_BATCH_INDEX >= TOTAL:
        raise HTTPException(
            status_code=400, detail="No more batches available")

    start = CURRENT_BATCH_INDEX
    end = min(start + size, TOTAL)
    batch = GAMES[start:end]

    CURRENT_BATCH_INDEX = end

    return {
        "start": start,
        "end": end,
        "total": TOTAL,
        "batch_size": size,
        "batches_collected": (CURRENT_BATCH_INDEX + size - 1) // size,
        "data": [
            {"app_id": app_id, "game": game}
            for app_id, game in batch
        ]
    }


@app.get("/batch/reset")
def reset_batch_index():
    """
    Сбрасывает индекс батча.
    """
    global CURRENT_BATCH_INDEX
    CURRENT_BATCH_INDEX = 0
    return {"status": "reset", "current_index": CURRENT_BATCH_INDEX}


@app.get("/batch/state")
def get_batch_state():
    """
    Возвращает текущее состояние сбора данных.
    """
    return {
        "current_index": CURRENT_BATCH_INDEX,
        "total_games": TOTAL,
        "remaining": max(0, TOTAL - CURRENT_BATCH_INDEX)
    }


@app.post("/batch/set_index")
def set_batch_index(index: int):
    """
    Устанавливает текущий индекс батча с которого начинать сбор.
    """
    global CURRENT_BATCH_INDEX
    if index < 0 or index > TOTAL:
        raise HTTPException(status_code=400, detail="Invalid index")
    CURRENT_BATCH_INDEX = index
    return {"status": "set", "current_index": CURRENT_BATCH_INDEX, "total_games": TOTAL}


@app.post("/batch/prefill")
def prefill_dataset(index: int):
    """
    Предварительно заполняет датасет всеми батчами до указанного индекса.
    Затем начинает сбор со следующего батча.
    """
    global CURRENT_BATCH_INDEX
    if index < 0 or index > TOTAL:
        raise HTTPException(status_code=400, detail="Invalid index")

    # Устанавливаем индекс для следующего батча после префилла
    CURRENT_BATCH_INDEX = index

    # Возвращаем батчи для префилла
    batches = []
    for start in range(0, index, CONFIG.batch_size):
        end = min(start + CONFIG.batch_size, index)
        batch = GAMES[start:end]
        batches.append({
            "start": start,
            "end": end,
            "data": [
                {"app_id": app_id, "game": game}
                for app_id, game in batch
            ]
        })

    return {
        "status": "prefilled",
        "batches_prefilled": len(batches),
        "total_games_prefilled": index,
        "current_index": CURRENT_BATCH_INDEX,
        "batches": batches
    }
