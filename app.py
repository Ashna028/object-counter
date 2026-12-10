"""CountVision — count objects in a photo with OpenCV.

Upload a photo of coins, seeds, pills, stock items or parts on a plain
background. The app separates the objects, numbers them on the photo
and reports the total with a size breakdown.
"""

import base64
import csv
import io
import json
import os
import sqlite3
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_file

import counter_engine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "data", "counts.db")


def _db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS counts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "created_at TEXT, label TEXT, total INTEGER, "
        "average_area INTEGER, coverage REAL)")
    return conn


def _save_count(label, summary):
    conn = _db()
    conn.execute(
        "INSERT INTO counts (created_at, label, total, average_area, "
        "coverage) VALUES (?, ?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), label or "Untitled count",
         summary["count"], summary["average_area"],
         summary["coverage_percent"]))
    conn.commit()
    conn.close()


def _history(limit=8):
    conn = _db()
    rows = conn.execute(
        "SELECT created_at, label, total FROM counts "
        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    total_runs = conn.execute("SELECT COUNT(*) FROM counts").fetchone()[0]
    items_counted = conn.execute(
        "SELECT COALESCE(SUM(total), 0) FROM counts").fetchone()[0]
    conn.close()
    return ([{"created_at": r[0], "label": r[1], "total": r[2]}
             for r in rows], total_runs, items_counted)


@app.route("/")
def home():
    history, total_runs, items_counted = _history()
    return render_template("index.html", history=history,
                           total_runs=total_runs,
                           items_counted=items_counted)


@app.route("/api/count", methods=["POST"])
def count():
    photo = request.files.get("photo")
    if photo is None or not photo.filename:
        return jsonify({"ok": False,
                        "error": "Add a photo first."}), 400
    mode = request.form.get("mode", "auto")
    if mode not in ("auto", "dark", "light"):
        mode = "auto"
    try:
        min_area = max(20, min(5000, int(request.form.get("min_area", 120))))
        separation = max(0, min(100, int(request.form.get("separation", 40))))
    except ValueError:
        return jsonify({"ok": False,
                        "error": "The slider values were not valid."}), 400
    try:
        summary, annotated = counter_engine.count_objects(
            photo.read(), mode=mode, min_area=min_area,
            separation=separation)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    label = (request.form.get("label") or "").strip()[:80]
    _save_count(label, summary)
    history, total_runs, items_counted = _history()
    return jsonify({
        "ok": True,
        "summary": summary,
        "image": "data:image/jpeg;base64,"
                 + base64.b64encode(annotated).decode(),
        "history": history,
        "total_runs": total_runs,
        "items_counted": items_counted,
    })


@app.route("/api/demo")
def demo():
    return send_file(io.BytesIO(counter_engine.make_demo_image()),
                     mimetype="image/jpeg",
                     download_name="countvision-demo.jpg")


@app.route("/api/export", methods=["POST"])
def export():
    """Download the last count as CSV. The browser sends the rows back."""
    try:
        objects = json.loads(request.form.get("objects", "[]"))
    except json.JSONDecodeError:
        return jsonify({"ok": False, "error": "No result to export."}), 400
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Object", "Area (px)", "Width (px)", "Height (px)",
                     "Perimeter (px)", "Circularity", "Size class"])
    for item in objects:
        writer.writerow([item.get("id"), item.get("area"),
                         item.get("width"), item.get("height"),
                         item.get("perimeter"), item.get("circularity"),
                         item.get("size_class")])
    return send_file(io.BytesIO(buffer.getvalue().encode()),
                     mimetype="text/csv",
                     download_name="countvision-result.csv",
                     as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
