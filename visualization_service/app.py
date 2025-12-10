from flask import Flask, render_template, request, send_file, redirect, url_for
import json
import io
import requests

app = Flask(__name__)

with open("config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

GATEWAY = CONFIG["gateway_url"]


@app.route("/", methods=["GET", "POST"])
def index():
    batch_data = None
    train_status = None
    recs = None
    message = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "collect":
            # сценарий 1: сбор данных
            r = requests.get(f"{GATEWAY}/collector/batch",
                             params={"start": 0, "size": 20})
            batch_data = r.json()

        elif action == "train":
            # сценарий 2: обучение/обновление модели
            r = requests.post(f"{GATEWAY}/ml/train")
            train_status = r.json()

        elif action == "recommend":
            # сценарий 3: рекомендация игр
            games_str = request.form.get("games_input", "")
            games = [g.strip() for g in games_str.split(",") if g.strip()]
            if games:
                payload = {"games": games, "top_n": 10}
                r = requests.post(f"{GATEWAY}/ml/recommend", json=payload)
                recs = r.json().get("recommendations", [])
            else:
                message = "Введите хотя бы одну игру."

        elif action == "report":
            # сценарий 4: отчёт о признаках — редирект на /download_report
            return redirect(url_for("download_report"))

    return render_template(
        "index.html",
        batch_data=batch_data,
        train_status=train_status,
        recs=recs,
        message=message
    )


@app.route("/download_report")
def download_report():
    # получаем отчёт от ML сервиса
    r = requests.get(f"{GATEWAY}/ml/feature_importance")
    report = r.json()

    # строим простой HTML
    html = "<html><head><meta charset='utf-8'><title>Feature Report</title></head><body>"
    html += f"<h1>Отчёт о признаках (всего игр: {report.get('total_games')})</h1>"

    html += "<h2>Топ жанров</h2><ul>"
    for g, cnt in report.get("top_genres", []):
        html += f"<li>{g}: {cnt}</li>"
    html += "</ul>"

    html += "<h2>Топ тегов</h2><ul>"
    for t, cnt in report.get("top_tags", []):
        html += f"<li>{t}: {cnt}</li>"
    html += "</ul>"

    html += "</body></html>"

    buf = io.BytesIO(html.encode("utf-8"))
    return send_file(buf, mimetype="text/html", as_attachment=True, download_name="feature_report.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
