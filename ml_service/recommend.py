# ml_service/recommend.py
import numpy as np


def block_cosine(user_vec, mat):
    num = mat @ user_vec
    denom = (np.linalg.norm(user_vec) * np.linalg.norm(mat, axis=1) + 1e-8)
    return num / denom


def recommend(
    artifacts: dict,
    games: list[str],
    top_n: int = 10,
    w_text=0.3,
    w_tags=1.0,
    w_genres=0.1,
    w_cats=0.1,
    w_rating=0.1,
    w_owners=0.1,
    w_play=0.1,
    popularity_boost=0.1,
    min_popularity=0.01
):
    df = artifacts["df"]
    text_emb = artifacts["text_emb"]
    genre_matrix = artifacts["genre_matrix"]
    tag_matrix = artifacts["tag_matrix"]
    cat_matrix = artifacts["cat_matrix"]
    owners_norm = artifacts["owners_norm"]
    rating_norm = artifacts["rating_norm"]
    playtime_norm = artifacts["playtime_norm"]

    # 1. Индексы игр
    idxs = []
    for g in games:
        match = df.index[df["name"].str.lower() == g.lower()]
        if len(match):
            idxs.append(match[0])
        else:
            print(f"⚠️ Не нашёл игру: {g}")

    if not idxs:
        return []

    # 2. Профиль пользователя
    user_text = text_emb[idxs].mean(axis=0)
    user_genres = genre_matrix[idxs].mean(axis=0)
    user_tags = tag_matrix[idxs].mean(axis=0)
    user_cats = cat_matrix[idxs].mean(axis=0)

    sim_text = block_cosine(user_text,   text_emb)
    sim_genres = block_cosine(user_genres, genre_matrix)
    sim_tags = block_cosine(user_tags,   tag_matrix)
    sim_cats = block_cosine(user_cats,   cat_matrix)

    # 3. Аддитивный скор
    raw_score = (
        w_text * sim_text +
        w_tags * sim_tags +
        w_genres * sim_genres +
        w_cats * sim_cats +
        w_rating * rating_norm +
        w_owners * owners_norm +
        w_play * playtime_norm
    )

    popularity_score = owners_norm  # или комбинация

    # фильтр по популярности
    if min_popularity is not None:
        low_pop_mask = popularity_score < min_popularity
        raw_score[low_pop_mask] = -1e9

    final_score = raw_score * (1 + popularity_boost * popularity_score)

    for i in idxs:
        final_score[i] = -1e9

    top_idx = np.argsort(final_score)[::-1][:top_n]

    results = []
    for rank, idx in enumerate(top_idx):
        explanation = {
            "text_similarity": float(sim_text[idx]),
            "tag_similarity": float(sim_tags[idx]),
            "genre_similarity": float(sim_genres[idx]),
            "category_similarity": float(sim_cats[idx]),
            "rating_norm": float(rating_norm[idx]),
            "owners_norm": float(owners_norm[idx]),
            "playtime_norm": float(playtime_norm[idx]),
            "final_score": float(final_score[idx]),
        }


        results.append({
            "rank": rank + 1,
            "name": df.iloc[idx]["name"],
            "tags": df.iloc[idx]["tags"],
            "genres": df.iloc[idx]["genres"],
            "positive": int(df.iloc[idx]["positive"]),
            "negative": int(df.iloc[idx]["negative"]),
            "header_image": df.iloc[idx]["header_image"],
            "steam_url": df.iloc[idx]["steam_url"],
            "explanation": explanation
        })


    return results


def compute_feature_report(artifacts: dict, top_k: int = 20):
    """
    Простейший отчёт: топ тегов и жанров по частоте.
    Можно сделать HTML отчёт.
    """
    df = artifacts["df"]
    from collections import Counter

    tags_counter = Counter()
    genres_counter = Counter()

    for tags in df["tags"]:
        for t in tags:
            tags_counter[t] += 1

    for genres in df["genres"]:
        for g in genres:
            genres_counter[g] += 1

    top_tags = tags_counter.most_common(top_k)
    top_genres = genres_counter.most_common(top_k)

    return {
        "top_tags": top_tags,
        "top_genres": top_genres,
        "total_games": len(df)
    }
