# recommend_explainable.py
import pickle
import numpy as np

# ================================
# 1. Загружаем артефакты
# ================================
with open("model/recommender_blocks.pkl", "rb") as f:
    artifacts = pickle.load(f)

df = artifacts["df"]
text_emb = artifacts["text_emb"]
genre_matrix = artifacts["genre_matrix"]
tag_matrix = artifacts["tag_matrix"]
cat_matrix = artifacts["cat_matrix"]
owners_norm = artifacts["owners_norm"]
rating_norm = artifacts["rating_norm"]
playtime_norm = artifacts["playtime_norm"]


# ================================
# 2. Косинусы по блокам
# ================================
def block_cosine(user_vec, mat):
    num = mat @ user_vec
    denom = (np.linalg.norm(user_vec) * np.linalg.norm(mat, axis=1) + 1e-8)
    return num / denom


# ================================
# 3. Функция рекомендаций c объяснениями
# ================================
def recommend(
    games,
    top_n=10,
    w_text=0.3,
    w_tags=1,
    w_genres=0.1,
    w_cats=0.1,
    w_rating=0.1,
    w_owners=0.1,
    w_play=0.1,
    popularity_boost=0.1,
    min_popularity=0.01
):
    
    # -----------------------------
    # 1. Индексы игр
    # -----------------------------
    idxs = []
    for g in games:
        match = df.index[df["name"].str.lower() == g.lower()]
        if len(match):
            idxs.append(match[0])
        else:
            print(f"⚠️ Не нашёл игру: {g}")

    if not idxs:
        return "Не найдено ни одной игры."

    # -----------------------------
    # 2. Профиль пользователя
    # -----------------------------
    user_text = text_emb[idxs].mean(axis=0)
    user_genres = genre_matrix[idxs].mean(axis=0)
    user_tags = tag_matrix[idxs].mean(axis=0)
    user_cats = cat_matrix[idxs].mean(axis=0)

    sim_text = block_cosine(user_text,   text_emb)
    sim_genres = block_cosine(user_genres, genre_matrix)
    sim_tags = block_cosine(user_tags,   tag_matrix)
    sim_cats = block_cosine(user_cats,   cat_matrix)


    # -----------------------------
    # 3. Аддитивный скор (до буста)
    # -----------------------------
    # -----------------------------
    # 3. Аддитивный скор (до буста)
    # -----------------------------
    raw_score = (
        w_text * sim_text +
        w_tags * sim_tags +
        w_genres * sim_genres +
        w_cats * sim_cats +
        w_rating * rating_norm +
        w_owners * owners_norm +
        w_play * playtime_norm
    )

    # -----------------------------
    # 4. Популярность
    # -----------------------------
    popularity_score =  owners_norm
    debug_popularity_stats(popularity_score)
    num_total = len(popularity_score)
    num_pass = np.sum(popularity_score >= min_popularity)

    print(f"\n🎯 FILTER CHECK: min_popularity = {min_popularity}")
    print(f"   → осталось {num_pass} игр из {num_total}")

    if num_pass < 100:
        print("⚠️ ВНИМАНИЕ: слишком мало популярных игр — рекомендации будут повторяться!")

    # -----------------------------
    # ⭐ НОВОЕ: фильтр по популярности
    # -----------------------------
    if min_popularity is not None:
        low_pop_mask = popularity_score < min_popularity
        raw_score[low_pop_mask] = -1e9     # полностью исключаем игры


    # -----------------------------
    # 5. Пост-ранжировка
    # -----------------------------
    final_score = raw_score * (1 + popularity_boost * popularity_score)


    # исключаем исходные игры
    for i in idxs:
        final_score[i] = -1e9

    # -----------------------------
    # 5. Берём топ-N
    # -----------------------------
    top_idx = np.argsort(final_score)[::-1][:top_n]

    results = []
    for rank, idx in enumerate(top_idx):
        explanation = {
            "text_similarity":    float(sim_text[idx]),
            "tag_similarity":     float(sim_tags[idx]),
            "genre_similarity":   float(sim_genres[idx]),
            "category_similarity": float(sim_cats[idx]),
            "rating_norm":        float(rating_norm[idx]),
            "owners_norm":        float(owners_norm[idx]),
            "playtime_norm":      float(playtime_norm[idx]),
            "popularity_boost_multiplier":
            float(1 + popularity_boost * popularity_score[idx]),
            "final_score":        float(final_score[idx])
        }

        results.append({
            "rank": rank + 1,
            "name": df.iloc[idx]["name"],
            "tags": df.iloc[idx]["tags"],
            "genres": df.iloc[idx]["genres"],
            "positive": int(df.iloc[idx]["positive"]),
            "negative": int(df.iloc[idx]["negative"]),
            "explanation": explanation
        })

    return results


def debug_popularity_stats(popularity_score):
    print("\n📊 POPULARITY DEBUG INFO")
    print("- min:", float(popularity_score.min()))
    print("- max:", float(popularity_score.max()))
    print("- mean:", float(popularity_score.mean()))
    print("- median:", float(np.median(popularity_score)))
    print("- std:", float(popularity_score.std()))

# ================================
# 4. Тестовый запуск
# ================================
if __name__ == "__main__":
    query = ["Balatro"]

    res = recommend(query, top_n=10)

    for r in res:
        print("\n#", r["rank"], r["name"])
        for k, v in r["explanation"].items():
            print(f"   {k}: {v}")
