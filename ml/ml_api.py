from fastapi import FastAPI
import pickle
import numpy as np
import os

from train import train_features
from recommend import recommend

app = FastAPI()


@app.post("/train")
def train_model():
    train_features()
    return {"status": "trained"}


@app.post("/recommend")
def recommend_games(games: list):
    res = recommend(games)
    return {"recommendations": res}
