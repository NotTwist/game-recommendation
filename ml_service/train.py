import pandas as pd
import numpy as np
import pickle
import os
import json

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer, MinMaxScaler
import torch


def create_df(json_data) -> pd.DataFrame:
    unnecessary_vars = [
        'packages', 'screenshots', 'movies', 'score_rank',
        'reviews', 'website', 'support_url', 'notes', 'support_email',
        'user_score', 'required_age', 'metacritic_score',
        'metacritic_url',  'detailed_description', 'about_the_game',
        'windows', 'mac', 'linux', 'achievements', 'full_audio_languages',
        'dlc_count', 'supported_languages', 'developers', 'publishers', 'discount'
    ]
    games = [{
        **{k: v for k, v in game_info.items() if k not in unnecessary_vars},
        'tags': list(tags.keys()) if isinstance((tags := game_info.get('tags', {})), dict) else [],
        'tag_frequencies': list(tags.values()) if isinstance(tags, dict) else [],
        'app_id': app_id
    } for app_id, game_info in json_data.items()]

    df = pd.DataFrame(games)
    return df


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~(
        (df['estimated_owners'] == "0 - 0") |
        (df['positive'] + df['negative'] == 0) |
        (df['categories'].str.len() == 0)
    )]

    df = df.copy()
    df[['min_owners', 'max_owners']] = df['estimated_owners'].str.split(
        ' - ', expand=True)

    df['min_owners'] = pd.to_numeric(
        df['min_owners'], errors='coerce').fillna(0)
    df['max_owners'] = pd.to_numeric(
        df['max_owners'], errors='coerce').fillna(0)

    df['positive_percent'] = df['positive'] / \
        (df['positive'] + df['negative']) * 100

    df["steam_url"] = "https://store.steampowered.com/app/" + \
        df["app_id"].astype(str) + "/"

    return df


def get_json_data(dataset_location: str | dict) -> dict:
    if isinstance(dataset_location, dict):
        return dataset_location
    if os.path.exists(dataset_location):
        with open(dataset_location, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
    else:
        raise FileNotFoundError(f"File {dataset_location} not found.")
    return json_data


def train_features(data_path: str | dict, model_path: str):
    """
    Главная функция обучения, поддерживает как путь к файлу, так и dict.
    """
    json_data = get_json_data(data_path)
    df = create_df(json_data)
    df = clean_df(df)

    df["genres_list"] = df["genres"]
    df["tags_list"] = df["tags"]
    df["categories_list"] = df["categories"]
    df = df.reset_index(drop=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    df.to_csv(os.path.join(os.path.dirname(model_path),
                           "games_cleaned.csv"), index=False)
    print("Games after cleaning:", len(df))

    # Текстовые эмбеддинги для описания игр
    df["full_text"] = (
        df["name"].astype(str)
        + " "
        + df["short_description"].astype(str)
        + " Genres: " + df["genres"].astype(str)
        + " Tags: " + df["tags"].astype(str)
    )

    print("Генерация текстовых эмбеддингов...")
    model_emb = SentenceTransformer(
        "all-MiniLM-L6-v2", device="cuda" if torch.cuda.is_available() else "cpu"
    )

    texts = df["full_text"].tolist()
    text_emb = model_emb.encode(
        texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    text_emb = np.array(text_emb)
    print("Text emb shape:", text_emb.shape)

    # Текстовые эмбеддинги для тегов, категорий и жанров
    print("Генерация эмбеддингов для тегов, категорий и жанров...")
    tags_texts = df["tags_list"].apply(lambda x: ", ".join(x)).tolist()
    categories_texts = df["categories_list"].apply(
        lambda x: ", ".join(x)).tolist()
    genres_texts = df["genres_list"].apply(lambda x: ", ".join(x)).tolist()

    tags_emb = model_emb.encode(
        tags_texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    categories_emb = model_emb.encode(
        categories_texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    genres_emb = model_emb.encode(
        genres_texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    tags_emb = np.array(tags_emb)
    categories_emb = np.array(categories_emb)
    genres_emb = np.array(genres_emb)

    print("Tags emb shape:", tags_emb.shape)
    print("Categories emb shape:", categories_emb.shape)
    print("Genres emb shape:", genres_emb.shape)

    # One-hot
    mlb_genres = MultiLabelBinarizer()
    genre_matrix = mlb_genres.fit_transform(df["genres_list"])

    def normalize_rows(mat):
        mat = mat.astype(np.float32)
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return mat / row_sums

    genre_matrix = normalize_rows(genre_matrix)

    print("Genres:", genre_matrix.shape)

    # Числовые признаки
    df["rating"] = df["positive"] / \
        (df["positive"] + df["negative"]).replace(0, np.nan)
    df["rating"] = df["rating"].fillna(0)

    num_features = df[["max_owners", "rating",
                       "average_playtime_forever"]].fillna(0).values

    num_scaler = MinMaxScaler()
    num_scaled = num_scaler.fit_transform(num_features)

    owners_norm = num_scaled[:, 0]
    rating_norm = num_scaled[:, 1]
    playtime_norm = num_scaled[:, 2]

    print("Numeric features scaled.")

    artifacts = {
        "df": df,
        "text_emb": text_emb,
        "tags_emb": tags_emb,
        "categories_emb": categories_emb,
        "genres_emb": genres_emb,
        "genre_matrix": genre_matrix,
        "owners_norm": owners_norm,
        "rating_norm": rating_norm,
        "playtime_norm": playtime_norm,
        "mlb_genres": mlb_genres,
        "num_scaler": num_scaler,
    }

    with open(model_path, "wb") as f:
        pickle.dump(artifacts, f)

    print(f"✅ Фичи сохранены в {model_path}")
    return artifacts


if __name__ == "__main__":
    DATA_PATH = "data/games.json"
    MODEL_PATH = "ml_service/model/recommender_blocks.pkl"
    train_features(DATA_PATH, MODEL_PATH)
