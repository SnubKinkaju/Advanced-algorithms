"""Local Flask entry point. Run with make ui from the project root."""

from flask import Flask, render_template, request

from .demo import HALLS, LOCAL_BUDGET, METHODS, demo

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html", halls=HALLS,
                           methods=METHODS, budget=LOCAL_BUDGET)


@app.route("/api/demo/<name>/<method>", methods=["GET", "POST"])
def show_demo(name, method):
    if name not in HALLS or method not in METHODS:
        return {"error": "Unknown instance or algorithm."}, 404
    try:
        return demo(name, method, recorded=request.args.get("recorded") == "1")
    except (OSError, KeyError, ValueError):
        app.logger.exception("Cannot display %s on %s", method, name)
        return {"error": "No verified result is available. Check the data files or try another example."}, 422
