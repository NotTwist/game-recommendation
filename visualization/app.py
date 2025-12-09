import requests
from flask import Flask, render_template, request

GATEWAY = "http://webmaster:8000"

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    recs = None
    if request.method == "POST":
        games = request.form["games"].split(",")
        recs = requests.post(f"{GATEWAY}/recommend",
                             json={"games": games}).json()
    return render_template("index.html", data=recs)
