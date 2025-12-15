from flask import Flask, render_template, request, send_file, redirect, url_for
import json
import io
import requests

app = Flask(__name__)

with open("config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

GATEWAY = CONFIG["gateway_url"]


@app.route("/set_collector_index", methods=["POST"])
def set_collector_index():
    """
    Устанавливает начальный индекс и размер батча для коллектора.
    """
    data = request.get_json()
    start_index = data.get("start_index", 0)
    batch_size = data.get("batch_size", 20)

    try:
        r = requests.post(f"{GATEWAY}/collector/set_index",
                          params={"index": start_index})
        if r.status_code == 200:
            return {
                "status": "ok",
                "message": f"Индекс установлен на {start_index}",
                "batch_size": batch_size
            }
        else:
            return {"status": "error", "message": "Не удалось установить индекс"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.route("/", methods=["GET", "POST"])
def index():
    batch_data = None
    train_status = None
    recs = None
    message = None
    dataset_info = None
    batch_state = None
    rec_errors = None
    rec_message = None

    if request.method == "POST":
        action = request.form.get("action")
        batch_size = int(request.form.get("batch_size", 20))

        if action == "collect":
            # сценарий 1: сбор следующего батча и добавление в датасет
            try:
                r = requests.get(f"{GATEWAY}/collector/next_batch",
                                 params={"size": batch_size})
                if r.status_code == 200:
                    batch = r.json()
                    batch_data = batch

                    # Добавляем батч в накопительный датасет
                    append_r = requests.post(f"{GATEWAY}/dataset/append_batch",
                                             json={"data": batch.get("data", [])})

                    if append_r.status_code == 200:
                        dataset_info = append_r.json()

                    # Получаем состояние сбора
                    state_r = requests.get(f"{GATEWAY}/collector/batch_state")
                    if state_r.status_code == 200:
                        batch_state = state_r.json()
                else:
                    message = "Все батчи уже собраны. Нажмите 'Сбросить датасет' для сброса."
            except Exception as e:
                message = f"Ошибка при сборе батча: {str(e)}"

        elif action == "train":
            # сценарий 2: обучение/обновление модели на накопленном датасете
            try:
                r = requests.post(f"{GATEWAY}/ml/train")
                train_status = r.json()
            except Exception as e:
                message = f"Ошибка при обучении: {str(e)}"

        elif action == "recommend":
            # сценарий 3: рекомендация игр
            games_str = request.form.get("games_input", "")
            games = [g.strip() for g in games_str.split(",") if g.strip()]
            if games:
                payload = {"games": games, "top_n": 10}
                r = requests.post(f"{GATEWAY}/ml/recommend", json=payload)
                result = r.json()
                recs = result.get("recommendations", [])
                rec_errors = result.get("errors", [])
                rec_message = result.get("message", "")
            else:
                message = "Введите хотя бы одну игру."

        elif action == "report":
            return redirect(url_for("download_report"))

        elif action == "reset":
            # сценарий 5: сброс датасета и коллектора
            try:
                requests.post(f"{GATEWAY}/dataset/reset")
                requests.post(f"{GATEWAY}/collector/reset")
                message = "Датасет и коллектор сброшены. Начните сбор заново."
            except Exception as e:
                message = f"Ошибка при сбросе: {str(e)}"

    # Получаем текущую информацию о датасете ВСЕГДА (если не был только что обновлен)
    if not dataset_info:
        try:
            dataset_r = requests.get(f"{GATEWAY}/dataset/current")
            if dataset_r.status_code == 200:
                dataset_info = dataset_r.json()
        except:
            pass

    return render_template(
        "index.html",
        batch_data=batch_data,
        train_status=train_status,
        recs=recs,
        message=message,
        dataset_info=dataset_info,
        batch_state=batch_state,
        rec_errors=rec_errors,
        rec_message=rec_message
    )


@app.route("/download_report")
def download_report():
    # получаем отчёт от ML сервиса
    r = requests.get(f"{GATEWAY}/ml/model_report")
    report = r.json()
    model_loaded_text = "Да" if report.get("model_loaded") else "Нет"
    # строим красивый HTML с Bootstrap
    html = """<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>Отчёт о работе модели</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body {{ background-color: #f5f7fa; }}
            .container {{ max-width: 1200px; }}
            h1 {{ margin-top: 20px; font-weight: 700; }}
            .table th {{ background-color: #343a40 !important; color: white; }}
            .card-header {{ font-size: 1.3rem; font-weight: 600; }}
        </style>
</head>
<body>
    <div class="container">
        <h1 class="text-center">🎮 Отчёт о работе модели</h1>
        
        <div class="row mt-4">
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">📊 Основная информация</div>
                    <div class="card-body">
                        <p><strong>Всего игр:</strong> {total_games}</p>
                        <p><strong>Размер текстовых эмбеддингов:</strong> {text_emb_shape}</p>
                        <p><strong>Размер матрицы жанров:</strong> {genre_matrix_shape}</p>
                        <p><strong>Размер матрицы тегов:</strong> {tag_matrix_shape}</p>
                        <p><strong>Размер матрицы категорий:</strong> {cat_matrix_shape}</p>
                        <p><strong>Модель загружена:</strong> {model_loaded_text}</p>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">📈 Топ жанров</div>
                    <div class="card-body">
                        <table class="table table-striped table-bordered">
                            <thead><tr><th>Жанр</th><th>Количество</th></tr></thead>
                            <tbody>""".format(
        total_games=report.get('total_games'),
        text_emb_shape=report.get('text_emb_shape'),
        genre_matrix_shape=report.get('genre_matrix_shape'),
        tag_matrix_shape=report.get('tag_matrix_shape'),
        cat_matrix_shape=report.get('cat_matrix_shape'),
        model_loaded_text=model_loaded_text
    )

    for g, cnt in report.get("top_genres", []):
        html += f"<tr><td>{g}</td><td>{cnt}</td></tr>"

    html += """</tbody></table></div></div></div></div>
        
        <div class="row mt-4">
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">🏷️ Топ тегов</div>
                    <div class="card-body">
                        <table class="table table-striped table-bordered">
                            <thead><tr><th>Тег</th><th>Количество</th></tr></thead>
                            <tbody>"""

    for t, cnt in report.get("top_tags", []):
        html += f"<tr><td>{t}</td><td>{cnt}</td></tr>"

    html += """</tbody></table></div></div></div>
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">📅 Логи обучения</div>
                    <div class="card-body">
                        <table class="table table-striped table-bordered">
                            <thead><tr><th>Timestamp</th><th>Количество игр</th></tr></thead>
                            <tbody>"""

    for log in report.get("training_logs", []):
        html += f"<tr><td>{log.get('timestamp')}</td><td>{log.get('num_games')}</td></tr>"

    html += """</tbody></table></div></div></div></div>
    </div>
</body>
</html>"""

    buf = io.BytesIO(html.encode("utf-8"))
    return send_file(buf, mimetype="text/html", as_attachment=True, download_name="model_report.html")


@app.route("/prefill_dataset", methods=["POST"])
def prefill_dataset():
    data = request.get_json()
    start_index = data.get("start_index", 0)
    batch_size = data.get("batch_size", 20)

    try:
        r = requests.post(f"{GATEWAY}/collector/prefill_dataset",
                          params={"index": start_index})
        if r.status_code == 200:
            prefill_data = r.json()
            batches = prefill_data.get("batches", [])

            # Добавляем все батчи в датасет
            for batch in batches:
                append_r = requests.post(f"{GATEWAY}/dataset/append_batch",
                                         json={"data": batch.get("data", [])})
                if append_r.status_code != 200:
                    return {"status": "error", "message": "Ошибка при добавлении батча в датасет"}

            return {
                "status": "ok",
                "message": f"Датасет предзаполнен {len(batches)} батчами",
                "total_games_prefilled": prefill_data.get("total_games_prefilled"),
                "current_index": prefill_data.get("current_index"),
                "batch_size": batch_size
            }
        else:
            return {"status": "error", "message": "Не удалось предзаполнить датасет"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
