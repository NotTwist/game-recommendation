# train_features.py
import pandas as pd
import numpy as np
import pickle
import os
import json

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer, MinMaxScaler


# ================================
# 0. Загрузка JSON и подготовка df
# ================================
def create_df(json_data) -> pd.DataFrame:
    unnecessary_vars = [
        'packages', 'screenshots', 'movies', 'score_rank', 'header_image',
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
    # удаляем игры без владельцев / отзывов / категорий
    df = df[~(
        (df['estimated_owners'] == "0 - 0") |
        (df['positive'] + df['negative'] == 0) |
        (df['categories'].str.len() == 0)
    )]

    df = df.copy()
    # разбиваем владельцев на min/max
    df[['min_owners', 'max_owners']] = df['estimated_owners'].str.split(
        ' - ', expand=True)

    df['min_owners'] = pd.to_numeric(
        df['min_owners'], errors='coerce').fillna(0)
    df['max_owners'] = pd.to_numeric(
        df['max_owners'], errors='coerce').fillna(0)

    df['positive_percent'] = df['positive'] / \
        (df['positive'] + df['negative']) * 100

    return df


def get_json_data(dataset_location: str) -> dict:
    if os.path.exists(dataset_location):
        with open(dataset_location, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
    else:
        raise FileNotFoundError(f"File {dataset_location} not found.")
    return json_data


# ================================
# 1. Загружаем и чистим данные
# ================================
json_data = get_json_data('data/games.json')
df = create_df(json_data)
df = clean_df(df)

# гарантируем, что genres/tags/categories — списки
df["genres_list"] = df["genres"]
df["tags_list"] = df["tags"]
df["categories_list"] = df["categories"]
df = df.reset_index(drop=True)
df.to_csv('data/games_cleaned.csv', index=False)
print("Games after cleaning:", len(df))


# ================================
# 2. Текстовые эмбеддинги
# ================================
df["full_text"] = (
    df["name"].astype(str)
    + " "
    + df["short_description"].astype(str)
    + " Genres: " + df["genres"].astype(str)
    + " Tags: " + df["tags"].astype(str)
)

print("Генерация текстовых эмбеддингов...")
model_emb = SentenceTransformer("all-MiniLM-L6-v2")

texts = df["full_text"].tolist()
text_emb = model_emb.encode(
    texts,
    batch_size=128,
    show_progress_bar=True,
    normalize_embeddings=True
)
text_emb = np.array(text_emb)
print("Text emb shape:", text_emb.shape)


# ================================
# 3. One-hot для жанров/тегов/категорий
# ================================
mlb_genres = MultiLabelBinarizer()
mlb_tags = MultiLabelBinarizer()
mlb_cats = MultiLabelBinarizer()

genre_matrix = mlb_genres.fit_transform(df["genres_list"])
tag_matrix = mlb_tags.fit_transform(df["tags_list"])
cat_matrix = mlb_cats.fit_transform(df["categories_list"])

# нормализуем строки: сумма = 1 (чтобы не доминировали игры с 50 тегами)


def normalize_rows(mat):
    mat = mat.astype(np.float32)
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return mat / row_sums


genre_matrix = normalize_rows(genre_matrix)
tag_matrix = normalize_rows(tag_matrix)
cat_matrix = normalize_rows(cat_matrix)

print("Genres:", genre_matrix.shape)
print("Tags:", tag_matrix.shape)
print("Categories:", cat_matrix.shape)


# ================================
# 4. Числовые признаки (популярность/плейтайм/рейтинг)
# ================================
# сделаем популярность по комбинации владельцев и отзывов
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


# ================================
# 5. Сохраняем артефакты
# ================================
os.makedirs("model", exist_ok=True)

with open("model/recommender_blocks.pkl", "wb") as f:
    pickle.dump(
        {
            "df": df,
            "text_emb": text_emb,
            "genre_matrix": genre_matrix,
            "tag_matrix": tag_matrix,
            "cat_matrix": cat_matrix,
            "owners_norm": owners_norm,
            "rating_norm": rating_norm,
            "playtime_norm": playtime_norm,
            "mlb_genres": mlb_genres,
            "mlb_tags": mlb_tags,
            "mlb_cats": mlb_cats,
            "num_scaler": num_scaler,
        },
        f
    )

print("✅ Фичи сохранены в model/recommender_blocks.pkl")
