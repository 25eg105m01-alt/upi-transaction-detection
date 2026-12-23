"""
AI-Powered Fraud Detection System for UPI Transactions
Flask Backend Application with SQLite Database, ML Prediction & Plotly Dashboard.
Academic / Educational Prototype using Synthetic Data Only.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import pandas as pd
from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from predict import (
    ALLOWED_CATEGORIES,
    ALLOWED_DEVICE_OS,
    ALLOWED_TRANSACTION_TYPES,
    METRICS_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    predict_batch,
    predict_single,
    sanitize_csv_cell,
)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "upi-fraud-academic-demo-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit

DATABASE_PATH = PROJECT_ROOT / "database.db"
SAMPLE_CSV_PATH = PROJECT_ROOT / "dataset" / "sample_upload.csv"


def get_db() -> sqlite3.Connection:
    """Open a request-scoped SQLite connection."""
    if "db" not in g:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exception=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    """Initialize SQLite schema and seed initial sample predictions if empty."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            payer_upi_masked TEXT NOT NULL,
            payee_upi_masked TEXT NOT NULL,
            amount REAL NOT NULL,
            transaction_type TEXT NOT NULL,
            merchant_category TEXT NOT NULL,
            device_os TEXT NOT NULL,
            transaction_hour INTEGER NOT NULL,
            is_new_device INTEGER NOT NULL,
            location_mismatch INTEGER NOT NULL,
            tx_count_last_1h INTEGER NOT NULL,
            avg_user_amount REAL NOT NULL,
            account_age_days INTEGER NOT NULL,
            failed_pin_attempts INTEGER NOT NULL,
            amount_to_avg_ratio REAL NOT NULL,
            fraud_probability REAL NOT NULL,
            prediction_code INTEGER NOT NULL,
            prediction_label TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            risk_factors TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'manual',
            batch_id TEXT DEFAULT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    if count == 0 and SAMPLE_CSV_PATH.exists() and MODEL_PATH.exists():
        sample_df = pd.read_csv(SAMPLE_CSV_PATH)
        predicted_df = predict_batch(sample_df)
        _insert_dataframe_rows(conn, predicted_df, source="initial_demo", batch_id="DEMO_SEED_01")
    conn.close()


def _insert_dataframe_rows(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    source: str,
    batch_id: str | None = None,
) -> list[int]:
    """Insert predicted batch rows into SQLite using parameterized queries."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inserted_ids: list[int] = []
    sql = """
        INSERT INTO transactions (
            transaction_id, timestamp, payer_upi_masked, payee_upi_masked, amount,
            transaction_type, merchant_category, device_os, transaction_hour,
            is_new_device, location_mismatch, tx_count_last_1h, avg_user_amount,
            account_age_days, failed_pin_attempts, amount_to_avg_ratio,
            fraud_probability, prediction_code, prediction_label, risk_level,
            risk_factors, source, batch_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    for _, row in df.iterrows():
        cur = conn.execute(
            sql,
            (
                str(row["transaction_id"]),
                str(row["timestamp"]),
                str(row["payer_upi_masked"]),
                str(row["payee_upi_masked"]),
                round(float(row["amount"]), 2),
                str(row["transaction_type"]),
                str(row["merchant_category"]),
                str(row["device_os"]),
                int(row["transaction_hour"]),
                int(row["is_new_device"]),
                int(row["location_mismatch"]),
                int(row["tx_count_last_1h"]),
                round(float(row["avg_user_amount"]), 2),
                int(row["account_age_days"]),
                int(row["failed_pin_attempts"]),
                round(float(row["amount_to_avg_ratio"]), 2),
                round(float(row["fraud_probability"]), 2),
                int(row["prediction_code"]),
                str(row["prediction_label"]),
                str(row["risk_level"]),
                str(row["risk_factors"]),
                source,
                batch_id,
                now_str,
            ),
        )
        inserted_ids.append(int(cur.lastrowid))
    conn.commit()
    return inserted_ids


def _insert_single_result(conn: sqlite3.Connection, result: dict, source: str = "manual") -> int:
    """Insert single prediction dictionary into SQLite."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute(
        """
        INSERT INTO transactions (
            transaction_id, timestamp, payer_upi_masked, payee_upi_masked, amount,
            transaction_type, merchant_category, device_os, transaction_hour,
            is_new_device, location_mismatch, tx_count_last_1h, avg_user_amount,
            account_age_days, failed_pin_attempts, amount_to_avg_ratio,
            fraud_probability, prediction_code, prediction_label, risk_level,
            risk_factors, source, batch_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result["transaction_id"],
            result["timestamp"],
            result["payer_upi_masked"],
            result["payee_upi_masked"],
            result["amount"],
            result["transaction_type"],
            result["merchant_category"],
            result["device_os"],
            result["transaction_hour"],
            result["is_new_device"],
            result["location_mismatch"],
            result["tx_count_last_1h"],
            result["avg_user_amount"],
            result["account_age_days"],
            result["failed_pin_attempts"],
            result["amount_to_avg_ratio"],
            result["fraud_probability"],
            result["prediction_code"],
            result["prediction_label"],
            result["risk_level"],
            "; ".join(result["risk_factors"]),
            source,
            None,
            now_str,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def load_model_metrics() -> dict:
    """Load saved ML training & evaluation metrics."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def compute_dashboard_stats(conn: sqlite3.Connection) -> dict:
    """Aggregate KPIs and chart data from SQLite transactions."""
    rows = conn.execute("SELECT * FROM transactions ORDER BY id DESC").fetchall()
    total = len(rows)
    if total == 0:
        return {
            "total": 0,
            "legitimate": 0,
            "suspicious": 0,
            "fraud_rate": 0.0,
            "total_amount": 0.0,
            "avg_legit_amount": 0.0,
            "avg_suspicious_amount": 0.0,
            "recent_rows": [],
            "charts": {
                "categories": [],
                "cat_legit": [],
                "cat_suspicious": [],
                "hours": list(range(24)),
                "hourly_legit": [0] * 24,
                "hourly_suspicious": [0] * 24,
                "amounts": [],
                "probabilities": [],
                "labels": [],
                "risk_counts": {"Low": 0, "Medium": 0, "High": 0},
            },
        }

    records = [dict(r) for r in rows]
    df = pd.DataFrame(records)
    legit_df = df[df["prediction_code"] == 0]
    susp_df = df[df["prediction_code"] == 1]

    cat_pivot = (
        df.groupby(["merchant_category", "prediction_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Legitimate", "Suspicious"], fill_value=0)
    )
    hour_pivot = (
        df.groupby(["transaction_hour", "prediction_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=range(24), columns=["Legitimate", "Suspicious"], fill_value=0)
    )
    risk_counts = df["risk_level"].value_counts().to_dict()

    return {
        "total": int(total),
        "legitimate": int(len(legit_df)),
        "suspicious": int(len(susp_df)),
        "fraud_rate": round((len(susp_df) / total) * 100, 2),
        "total_amount": round(float(df["amount"].sum()), 2),
        "avg_legit_amount": round(float(legit_df["amount"].mean()), 2) if len(legit_df) else 0.0,
        "avg_suspicious_amount": round(float(susp_df["amount"].mean()), 2) if len(susp_df) else 0.0,
        "recent_rows": records[:10],
        "charts": {
            "categories": cat_pivot.index.tolist(),
            "cat_legit": cat_pivot["Legitimate"].tolist(),
            "cat_suspicious": cat_pivot["Suspicious"].tolist(),
            "hours": list(range(24)),
            "hourly_legit": hour_pivot["Legitimate"].tolist(),
            "hourly_suspicious": hour_pivot["Suspicious"].tolist(),
            "amounts": df["amount"].head(120).round(2).tolist(),
            "probabilities": df["fraud_probability"].head(120).round(2).tolist(),
            "labels": df["prediction_label"].head(120).tolist(),
            "risk_counts": {
                "Low": int(risk_counts.get("Low", 0)),
                "Medium": int(risk_counts.get("Medium", 0)),
                "High": int(risk_counts.get("High", 0)),
            },
        },
    }


@app.route("/")
def home():
    conn = get_db()
    stats = compute_dashboard_stats(conn)
    metrics = load_model_metrics()
    return render_template("index.html", stats=stats, metrics=metrics)


@app.route("/analyze", methods=["GET", "POST"])
def analyze_transaction():
    prediction = None
    record_id = None
    form_data = {
        "transaction_id": f"TXN{datetime.now().strftime('%H%M%S')}",
        "payer_upi": "ananya.verma@okaxis",
        "payee_upi": "freshmart.store@ybl",
        "amount": "1450",
        "transaction_type": "P2M",
        "merchant_category": "Grocery",
        "device_os": "Android",
        "transaction_hour": "15",
        "is_new_device": "0",
        "location_mismatch": "0",
        "tx_count_last_1h": "1",
        "avg_user_amount": "1200",
        "account_age_days": "420",
        "failed_pin_attempts": "0",
    }

    if request.method == "POST":
        for key in form_data:
            if key in request.form:
                form_data[key] = request.form.get(key, "").strip()

        try:
            amount_val = float(form_data["amount"])
            avg_val = float(form_data["avg_user_amount"])
            hour_val = int(form_data["transaction_hour"])
            tx_count_val = int(form_data["tx_count_last_1h"])
            age_val = int(form_data["account_age_days"])
            pin_val = int(form_data["failed_pin_attempts"])

            if amount_val <= 0 or avg_val <= 0:
                raise ValueError("Transaction amount and average user amount must be greater than zero.")
            if not (0 <= hour_val <= 23):
                raise ValueError("Transaction hour must be between 0 and 23.")
            if tx_count_val < 1 or age_val < 1 or pin_val < 0:
                raise ValueError("Counts and account age must be valid non-negative numbers.")

            payload = {
                "transaction_id": form_data["transaction_id"] or f"TXN{datetime.now().strftime('%H%M%S')}",
                "timestamp": datetime.now().strftime(f"%Y-%m-%d {hour_val:02d}:%M:%S"),
                "payer_upi": form_data["payer_upi"] or "demo@okaxis",
                "payee_upi": form_data["payee_upi"] or "merchant@ybl",
                "amount": amount_val,
                "transaction_type": form_data["transaction_type"],
                "merchant_category": form_data["merchant_category"],
                "device_os": form_data["device_os"],
                "transaction_hour": hour_val,
                "is_new_device": int(form_data.get("is_new_device", "0") == "1"),
                "location_mismatch": int(form_data.get("location_mismatch", "0") == "1"),
                "tx_count_last_1h": tx_count_val,
                "avg_user_amount": avg_val,
                "account_age_days": age_val,
                "failed_pin_attempts": pin_val,
            }
            prediction = predict_single(payload)
            conn = get_db()
            record_id = _insert_single_result(conn, prediction, source="manual")
            flash("Transaction analyzed and saved to local SQLite history.", "success")
        except ValueError as exc:
            flash(f"Invalid input: {exc}", "error")
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "error")

    return render_template(
        "analyze.html",
        prediction=prediction,
        record_id=record_id,
        form_data=form_data,
        transaction_types=ALLOWED_TRANSACTION_TYPES,
        categories=ALLOWED_CATEGORIES,
        device_oses=ALLOWED_DEVICE_OS,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON prediction endpoint for programmatic or AJAX checks."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400
    try:
        amount_val = float(data.get("amount", 0))
        if amount_val <= 0:
            return jsonify({"error": "Amount must be greater than zero"}), 400
        prediction = predict_single(data)
        conn = get_db()
        record_id = _insert_single_result(conn, prediction, source="api")
        prediction["record_id"] = record_id
        return jsonify(prediction), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/upload", methods=["GET", "POST"])
def upload_csv():
    batch_results = None
    batch_summary = None
    batch_id = None

    if request.method == "POST":
        use_sample = request.form.get("use_sample") == "1"
        try:
            if use_sample:
                if not SAMPLE_CSV_PATH.exists():
                    raise FileNotFoundError("Sample CSV dataset/sample_upload.csv not found.")
                df = pd.read_csv(SAMPLE_CSV_PATH)
                source_name = "sample_upload.csv"
            else:
                uploaded = request.files.get("csv_file")
                if uploaded is None or not uploaded.filename:
                    flash("Please select a CSV file to upload.", "error")
                    return render_template("upload.html", batch_results=None, batch_summary=None, batch_id=None)
                if not uploaded.filename.lower().endswith(".csv"):
                    flash("Only .csv files are permitted for security and validation.", "error")
                    return render_template("upload.html", batch_results=None, batch_summary=None, batch_id=None)
                raw_bytes = uploaded.read()
                if not raw_bytes:
                    flash("Uploaded CSV file is empty.", "error")
                    return render_template("upload.html", batch_results=None, batch_summary=None, batch_id=None)
                try:
                    text = raw_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = raw_bytes.decode("latin-1")
                df = pd.read_csv(io.StringIO(text))
                source_name = uploaded.filename

            if df.empty:
                flash("The CSV file contains no transaction rows.", "error")
                return render_template("upload.html", batch_results=None, batch_summary=None, batch_id=None)

            if "amount" not in [str(c).strip() for c in df.columns]:
                flash("CSV must include at least an 'amount' column (see sample CSV format).", "error")
                return render_template("upload.html", batch_results=None, batch_summary=None, batch_id=None)

            predicted_df = predict_batch(df)
            batch_id = f"BATCH_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6].upper()}"
            conn = get_db()
            _insert_dataframe_rows(conn, predicted_df, source=f"csv:{source_name}", batch_id=batch_id)

            suspicious_count = int((predicted_df["prediction_code"] == 1).sum())
            legit_count = int(len(predicted_df) - suspicious_count)
            batch_summary = {
                "filename": source_name,
                "batch_id": batch_id,
                "total": int(len(predicted_df)),
                "legitimate": legit_count,
                "suspicious": suspicious_count,
                "fraud_rate": round((suspicious_count / len(predicted_df)) * 100, 2),
                "total_amount": round(float(predicted_df["amount"].sum()), 2),
            }
            batch_results = predicted_df.to_dict(orient="records")
            flash(f"Processed {len(predicted_df)} transactions from {source_name}.", "success")
        except Exception as exc:
            flash(f"Error processing CSV: {exc}", "error")

    return render_template(
        "upload.html",
        batch_results=batch_results,
        batch_summary=batch_summary,
        batch_id=batch_id,
    )


@app.route("/dashboard")
def dashboard():
    conn = get_db()
    stats = compute_dashboard_stats(conn)
    metrics = load_model_metrics()
    return render_template("dashboard.html", stats=stats, metrics=metrics)


@app.route("/api/dashboard-data")
def api_dashboard_data():
    conn = get_db()
    return jsonify(compute_dashboard_stats(conn))


@app.route("/history")
def transaction_history():
    label_filter = request.args.get("label", "All")
    risk_filter = request.args.get("risk", "All")
    search_query = request.args.get("q", "").strip()

    query = "SELECT * FROM transactions WHERE 1=1"
    params: list[str] = []

    if label_filter in ("Legitimate", "Suspicious"):
        query += " AND prediction_label = ?"
        params.append(label_filter)
    if risk_filter in ("Low", "Medium", "High"):
        query += " AND risk_level = ?"
        params.append(risk_filter)
    if search_query:
        query += " AND (transaction_id LIKE ? OR merchant_category LIKE ? OR payer_upi_masked LIKE ?)"
        like_term = f"%{search_query}%"
        params.extend([like_term, like_term, like_term])

    query += " ORDER BY id DESC LIMIT 250"
    conn = get_db()
    rows = [dict(r) for r in conn.execute(query, params).fetchall()]
    return render_template(
        "history.html",
        rows=rows,
        label_filter=label_filter,
        risk_filter=risk_filter,
        search_query=search_query,
    )


@app.route("/sessions")
def sessions_overview():
    metrics = load_model_metrics()
    s2_path = PROJECT_ROOT / "sessions" / "session2" / "preprocessing_summary.json"
    s3_path = PROJECT_ROOT / "sessions" / "session3" / "eda_statistics.json"
    s4_path = PROJECT_ROOT / "sessions" / "session4" / "feature_scores.json"

    s2_data = json.loads(s2_path.read_text(encoding="utf-8")) if s2_path.exists() else {}
    s3_data = json.loads(s3_path.read_text(encoding="utf-8")) if s3_path.exists() else {}
    s4_data = json.loads(s4_path.read_text(encoding="utf-8")) if s4_path.exists() else {}

    return render_template(
        "sessions.html",
        metrics=metrics,
        s2_data=s2_data,
        s3_data=s3_data,
        s4_data=s4_data,
    )


def _rows_to_csv_response(rows: list[sqlite3.Row], filename: str) -> Response:
    """Serialize SQLite rows into a sanitized downloadable CSV report."""
    output = io.StringIO()
    writer = csv.writer(output)
    headers = [
        "ID",
        "Transaction ID",
        "Timestamp",
        "Payer UPI (Masked)",
        "Payee UPI (Masked)",
        "Amount (INR)",
        "Transaction Type",
        "Merchant Category",
        "Device OS",
        "Hour",
        "New Device",
        "Location Mismatch",
        "Tx Count 1h",
        "Avg User Amount",
        "Account Age (Days)",
        "Failed PIN Attempts",
        "Amount/Avg Ratio",
        "Fraud Probability (%)",
        "Prediction",
        "Risk Level",
        "Risk Factors",
        "Source",
    ]
    writer.writerow(headers)
    for r in rows:
        writer.writerow(
            [
                r["id"],
                sanitize_csv_cell(r["transaction_id"]),
                sanitize_csv_cell(r["timestamp"]),
                sanitize_csv_cell(r["payer_upi_masked"]),
                sanitize_csv_cell(r["payee_upi_masked"]),
                r["amount"],
                sanitize_csv_cell(r["transaction_type"]),
                sanitize_csv_cell(r["merchant_category"]),
                sanitize_csv_cell(r["device_os"]),
                r["transaction_hour"],
                r["is_new_device"],
                r["location_mismatch"],
                r["tx_count_last_1h"],
                r["avg_user_amount"],
                r["account_age_days"],
                r["failed_pin_attempts"],
                r["amount_to_avg_ratio"],
                r["fraud_probability"],
                sanitize_csv_cell(r["prediction_label"]),
                sanitize_csv_cell(r["risk_level"]),
                sanitize_csv_cell(r["risk_factors"]),
                sanitize_csv_cell(r["source"]),
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/export/csv")
def export_all_csv():
    label_filter = request.args.get("label", "All")
    conn = get_db()
    if label_filter in ("Legitimate", "Suspicious"):
        rows = conn.execute(
            "SELECT * FROM transactions WHERE prediction_label = ? ORDER BY id DESC", (label_filter,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM transactions ORDER BY id DESC").fetchall()
    return _rows_to_csv_response(rows, "upi_fraud_predictions_report.csv")


@app.route("/export/batch/<batch_id>")
def export_batch_csv(batch_id: str):
    conn = get_db()
    rows = conn.execute("SELECT * FROM transactions WHERE batch_id = ? ORDER BY id ASC", (batch_id,)).fetchall()
    if not rows:
        flash("Batch report not found.", "error")
        return redirect(url_for("upload_csv"))
    return _rows_to_csv_response(rows, f"upi_batch_report_{batch_id}.csv")


@app.route("/export/single/<int:record_id>")
def export_single_csv(record_id: int):
    conn = get_db()
    rows = conn.execute("SELECT * FROM transactions WHERE id = ?", (record_id,)).fetchall()
    if not rows:
        flash("Transaction record not found.", "error")
        return redirect(url_for("transaction_history"))
    return _rows_to_csv_response(rows, f"upi_transaction_report_{record_id}.csv")


@app.route("/download/sample-csv")
def download_sample_csv():
    if not SAMPLE_CSV_PATH.exists():
        flash("Sample CSV not generated yet.", "error")
        return redirect(url_for("upload_csv"))
    return send_file(SAMPLE_CSV_PATH, as_attachment=True, download_name="sample_upi_transactions.csv")


@app.errorhandler(413)
def file_too_large(error):
    flash("Uploaded file exceeds the 5 MB limit.", "error")
    return redirect(url_for("upload_csv"))


# Ensure database is initialized on import as well as direct run
with app.app_context():
    init_db()


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=False)
