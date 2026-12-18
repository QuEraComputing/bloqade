"""Local hackathon submissions. Draft URLs are private by obscurity only."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from flask import (
    Flask,
    abort,
    request,
    url_for,
    redirect,
    render_template,
    send_from_directory,
)

from . import store
from .evaluate import dispatch


def create_app(database: Path, examples: Path) -> Flask:
    database = database.resolve()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
    pool = ThreadPoolExecutor(max_workers=2)
    for key in store.initialize(database, sorted((examples / "seed").glob("*.json"))):
        pool.submit(dispatch, database, key)

    @app.template_filter()
    def percent(value):
        return f"{value:.2%}" if value is not None else "—"

    @app.before_request
    def same_site():
        if request.method == "POST" and (
            request.headers.get("Sec-Fetch-Site") == "cross-site"
            or request.headers.get("Origin", request.host_url.rstrip("/"))
            != request.host_url.rstrip("/")
        ):
            abort(403)

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/logo.svg")
    def logo():
        return send_from_directory(
            Path(__file__).resolve().parents[2] / "docs/assets", "logo.svg"
        )

    @app.get("/count")
    def count():
        with store.connect(database) as db:
            return {"published": store.published_count(db)}

    @app.get("/")
    def board():
        circuit = request.args.get("circuit", "")
        with store.connect(database) as db:
            published = store.published_count(db)
            seeds = db.execute(
                "SELECT id, name, stage FROM entries WHERE seed IS NOT NULL AND NOT published"
            ).fetchall()
            circuits = [
                row[0]
                for row in db.execute(
                    """SELECT DISTINCT json_extract(value, '$.name') FROM entries,
                   json_each(results, '$.circuits') WHERE published"""
                )
            ]
        if circuit and circuit not in circuits:
            abort(404)
        return render_template(
            "board.html",
            rows=store.standings(database, circuit),
            seeds=seeds,
            published=published,
            circuit=circuit,
            circuits=circuits,
        )

    @app.get("/samples")
    def samples():
        return render_template(
            "samples.html", files=sorted((examples / "upload").glob("*.json"))
        )

    @app.get("/samples/<filename>")
    def download(filename):
        return send_from_directory(examples / "upload", filename, as_attachment=True)

    @app.errorhandler(413)
    def too_large(error):
        return (
            render_template("upload.html", error="Choose a file smaller than 5 MB."),
            413,
        )

    @app.route("/submit", methods=["GET", "POST"])
    def submit():
        if request.method == "GET":
            return render_template("upload.html")
        name = request.form.get("name", "").strip()
        file = request.files.get("snapshot")
        if not name or len(name) > 60 or not name.isprintable():
            return (
                render_template(
                    "upload.html", error="Enter a name of 1 to 60 printable characters."
                ),
                400,
            )
        if not file or not (file.filename or "").lower().endswith(".json"):
            return (
                render_template("upload.html", error="Choose a Bloqade JSON snapshot."),
                400,
            )
        try:
            raw = file.read().decode("utf-8-sig")
            if not isinstance(json.loads(raw), dict):
                raise ValueError
        except (ValueError, RecursionError):
            return (
                render_template(
                    "upload.html", error="The file must contain a UTF-8 JSON object."
                ),
                400,
            )
        key = store.enqueue(database, name, raw)
        pool.submit(dispatch, database, key)
        return redirect(url_for("entry", key=key), code=303)

    @app.get("/entry/<key>/status")
    def status(key):
        with store.connect(database) as db:
            row = db.execute("SELECT stage FROM entries WHERE id=?", (key,)).fetchone()
        if not row:
            abort(404)
        return dict(row)

    @app.get("/entry/<key>")
    def entry(key):
        with store.connect(database) as db:
            row = db.execute(
                "SELECT id, name, stage, published, error, results, visuals FROM entries WHERE id=?",
                (key,),
            ).fetchone()
        if not row:
            abort(404)
        if row["stage"] != "Ready":
            return render_template("progress.html", entry=row)
        rank = next(
            (item["rank"] for item in store.standings(database) if item["id"] == key),
            None,
        )
        return render_template(
            "entry.html",
            entry=row,
            rank=rank,
            report=json.loads(row["results"]),
            visuals=json.loads(row["visuals"]),
        )

    @app.post("/entry/<key>/publish")
    def publish(key):
        with store.connect(database) as db:
            result = db.execute(
                """UPDATE entries SET published=1
                   WHERE id=? AND stage='Ready'""",
                (key,),
            )
            if not result.rowcount:
                abort(409)
        return redirect(url_for("entry", key=key), code=303)

    return app
