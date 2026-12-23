"""
Prediction, Data Cleaning, Feature Engineering, and Privacy Utilities
Shared single source of truth used by training, session scripts, and Flask app.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"

ALLOWED_TRANSACTION_TYPES = [
    "P2P",
    "P2M",
    "Bill Payment",
    "Recharge",
    "QR Scan",
]

ALLOWED_CATEGORIES = [
    "Grocery",
    "Utilities",
    "Food & Dining",
    "Travel",
    "Electronics",
    "Gaming",
    "Crypto/Forex",
    "Personal Transfer",
    "Unknown",
]

ALLOWED_DEVICE_OS = ["Android", "iOS"]

RISKY_CATEGORIES = {"Crypto/Forex", "Gaming", "Unknown"}

REQUIRED_INPUT_COLUMNS = [
    "amount",
    "transaction_type",
    "merchant_category",
    "device_os",
    "is_new_device",
    "location_mismatch",
    "tx_count_last_1h",
    "avg_user_amount",
    "account_age_days",
    "failed_pin_attempts",
]

ENGINEERED_NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "avg_user_amount",
    "amount_to_avg_ratio",
    "transaction_hour",
    "is_night_tx",
    "is_weekend",
    "is_new_device",
    "location_mismatch",
    "device_location_risk",
    "tx_count_last_1h",
    "high_velocity_flag",
    "account_age_days",
    "new_account_flag",
    "failed_pin_attempts",
    "risky_category_flag",
]

CATEGORICAL_FEATURES = ["transaction_type", "merchant_category", "device_os"]
MODEL_FEATURES = ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES

_CACHED_MODEL = None


def mask_upi_id(upi_id: Any) -> str:
    """Mask UPI handle for privacy before storing or displaying (e.g., rah***@okaxis)."""
    if upi_id is None or (isinstance(upi_id, float) and np.isnan(upi_id)):
        return "anonymous@upi"
    text = str(upi_id).strip()
    if not text:
        return "anonymous@upi"
    if "@" in text:
        local, domain = text.split("@", 1)
    else:
        local, domain = text, "upi"
    visible = local[:3] if len(local) > 3 else local[:1]
    masked_local = f"{visible}***"
    clean_domain = re.sub(r"[^a-zA-Z0-9._-]", "", domain) or "upi"
    return f"{masked_local}@{clean_domain}"


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection when exporting CSV reports."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def _coerce_binary(series: pd.Series, default: int = 0) -> pd.Series:
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1, "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0})
    )
    numeric = pd.to_numeric(series, errors="coerce")
    combined = mapped.fillna(numeric).fillna(default)
    return (combined > 0.5).astype(int)


def clean_transaction_dataframe(df: pd.DataFrame, is_training: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean and validate raw transaction records.
    Handles missing values, duplicates, negative/zero amounts, and unknown categories.
    Returns (cleaned_df, cleaning_report).
    """
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    initial_rows = len(cleaned)

    # Deduplicate by transaction_id when present
    duplicates_removed = 0
    if "transaction_id" in cleaned.columns:
        before_dup = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first").copy()
        duplicates_removed = before_dup - len(cleaned)

    # Ensure required columns exist with safe fallbacks for inference
    if "transaction_id" not in cleaned.columns:
        cleaned["transaction_id"] = [f"TXN{100001 + i}" for i in range(len(cleaned))]
    if "payer_upi" not in cleaned.columns:
        cleaned["payer_upi"] = "demo_user@okaxis"
    if "payee_upi" not in cleaned.columns:
        cleaned["payee_upi"] = "demo_merchant@ybl"
    if "timestamp" not in cleaned.columns:
        cleaned["timestamp"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    # Numeric conversions & invalid amount handling
    amount_col = cleaned["amount"] if "amount" in cleaned.columns else pd.Series(np.nan, index=cleaned.index)
    cleaned["amount"] = pd.to_numeric(amount_col, errors="coerce")
    invalid_amounts = int((cleaned["amount"].isna() | (cleaned["amount"] <= 0)).sum())
    if is_training:
        cleaned = cleaned[cleaned["amount"].notna() & (cleaned["amount"] > 0)].copy()
    else:
        median_amt = cleaned["amount"][cleaned["amount"] > 0].median()
        fallback_amt = float(median_amt) if pd.notna(median_amt) else 500.0
        cleaned["amount"] = cleaned["amount"].where(cleaned["amount"] > 0, fallback_amt).fillna(fallback_amt)

    cleaned["amount"] = cleaned["amount"].clip(lower=1.0, upper=500000.0)

    # Fill missing numeric behavioral columns with safe medians/defaults
    avg_col = cleaned["avg_user_amount"] if "avg_user_amount" in cleaned.columns else pd.Series(np.nan, index=cleaned.index)
    cleaned["avg_user_amount"] = pd.to_numeric(avg_col, errors="coerce")
    avg_median = cleaned["avg_user_amount"][cleaned["avg_user_amount"] > 0].median()
    cleaned["avg_user_amount"] = cleaned["avg_user_amount"].fillna(
        float(avg_median) if pd.notna(avg_median) else 1200.0
    ).clip(lower=1.0, upper=500000.0)

    tx_col = cleaned["tx_count_last_1h"] if "tx_count_last_1h" in cleaned.columns else pd.Series(1, index=cleaned.index)
    cleaned["tx_count_last_1h"] = (
        pd.to_numeric(tx_col, errors="coerce").fillna(1).clip(lower=1, upper=100).astype(int)
    )
    age_col = cleaned["account_age_days"] if "account_age_days" in cleaned.columns else pd.Series(180, index=cleaned.index)
    cleaned["account_age_days"] = (
        pd.to_numeric(age_col, errors="coerce").fillna(180).clip(lower=1, upper=5000).astype(int)
    )
    pin_col = cleaned["failed_pin_attempts"] if "failed_pin_attempts" in cleaned.columns else pd.Series(0, index=cleaned.index)
    cleaned["failed_pin_attempts"] = (
        pd.to_numeric(pin_col, errors="coerce").fillna(0).clip(lower=0, upper=20).astype(int)
    )

    cleaned["is_new_device"] = _coerce_binary(cleaned.get("is_new_device", pd.Series(0, index=cleaned.index)), 0)
    cleaned["location_mismatch"] = _coerce_binary(cleaned.get("location_mismatch", pd.Series(0, index=cleaned.index)), 0)

    # Categorical normalization
    cleaned["transaction_type"] = (
        cleaned.get("transaction_type", pd.Series("P2P", index=cleaned.index))
        .fillna("P2P")
        .astype(str)
        .str.strip()
    )
    cleaned.loc[~cleaned["transaction_type"].isin(ALLOWED_TRANSACTION_TYPES), "transaction_type"] = "P2P"

    cleaned["merchant_category"] = (
        cleaned.get("merchant_category", pd.Series("Unknown", index=cleaned.index))
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )
    cleaned.loc[~cleaned["merchant_category"].isin(ALLOWED_CATEGORIES), "merchant_category"] = "Unknown"

    cleaned["device_os"] = (
        cleaned.get("device_os", pd.Series("Android", index=cleaned.index))
        .fillna("Android")
        .astype(str)
        .str.strip()
    )
    cleaned.loc[~cleaned["device_os"].isin(ALLOWED_DEVICE_OS), "device_os"] = "Android"

    # Parse timestamp cleanly
    parsed_ts = pd.to_datetime(cleaned["timestamp"], errors="coerce")
    if parsed_ts.isna().any():
        parsed_ts = parsed_ts.fillna(pd.Timestamp("2026-06-15 14:00:00"))
    cleaned["timestamp"] = parsed_ts.dt.strftime("%Y-%m-%d %H:%M:%S")

    # Handle explicit hour override when timestamp wasn't customized
    if "transaction_hour" in cleaned.columns:
        hour_override = pd.to_numeric(cleaned["transaction_hour"], errors="coerce")
        cleaned["transaction_hour"] = hour_override.fillna(parsed_ts.dt.hour).clip(0, 23).astype(int)
    else:
        cleaned["transaction_hour"] = parsed_ts.dt.hour.astype(int)

    if "is_fraud" in cleaned.columns:
        cleaned["is_fraud"] = _coerce_binary(cleaned["is_fraud"], 0)

    cleaned = cleaned.reset_index(drop=True)
    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "invalid_amounts_handled": invalid_amounts,
        "missing_values_remaining": int(cleaned.isna().sum().sum()),
    }
    return cleaned, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create behavioral and risk features from cleaned UPI transaction fields."""
    featured = df.copy()
    ts = pd.to_datetime(featured["timestamp"], errors="coerce").fillna(pd.Timestamp("2026-06-15 14:00:00"))

    if "transaction_hour" not in featured.columns:
        featured["transaction_hour"] = ts.dt.hour.astype(int)

    featured["is_night_tx"] = featured["transaction_hour"].apply(lambda h: 1 if (h >= 23 or h <= 5) else 0)
    featured["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    featured["log_amount"] = np.log1p(featured["amount"].astype(float))
    featured["amount_to_avg_ratio"] = (
        featured["amount"].astype(float) / featured["avg_user_amount"].astype(float).clip(lower=1.0)
    ).round(4)
    featured["high_velocity_flag"] = (featured["tx_count_last_1h"].astype(int) >= 4).astype(int)
    featured["risky_category_flag"] = featured["merchant_category"].isin(RISKY_CATEGORIES).astype(int)
    featured["device_location_risk"] = (
        featured["is_new_device"].astype(int) + featured["location_mismatch"].astype(int)
    )
    featured["new_account_flag"] = (featured["account_age_days"].astype(int) < 30).astype(int)
    return featured


def explain_risk_factors(row: pd.Series | dict[str, Any]) -> list[str]:
    """Generate human-readable risk explanations for a transaction."""
    reasons: list[str] = []
    amount = float(row.get("amount", 0))
    avg_amt = max(float(row.get("avg_user_amount", 1)), 1.0)
    ratio = amount / avg_amt

    if ratio >= 3.5:
        reasons.append(f"Amount is {ratio:.1f}x higher than user average")
    if int(row.get("is_new_device", 0)) == 1:
        reasons.append("New or unrecognized device")
    if int(row.get("location_mismatch", 0)) == 1:
        reasons.append("Unusual location mismatch detected")
    if int(row.get("tx_count_last_1h", 1)) >= 4:
        reasons.append(f"High transaction velocity ({int(row.get('tx_count_last_1h', 1))} txns/hr)")
    if int(row.get("failed_pin_attempts", 0)) >= 2:
        reasons.append(f"Multiple failed PIN attempts ({int(row.get('failed_pin_attempts', 0))})")
    if int(row.get("is_night_tx", 0)) == 1:
        reasons.append("Late-night transaction window (11 PM - 5 AM)")
    if str(row.get("merchant_category", "")) in RISKY_CATEGORIES:
        reasons.append(f"High-risk merchant category ({row.get('merchant_category')})")
    if int(row.get("account_age_days", 365)) < 30:
        reasons.append("Newly created UPI account (< 30 days)")

    if not reasons:
        reasons.append("Transaction aligns with normal user behavior")
    return reasons


def load_model(force_reload: bool = False):
    """Load the trained Scikit-learn fraud detection pipeline."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None or force_reload:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run train_model.py first."
            )
        _CACHED_MODEL = joblib.load(MODEL_PATH)
    return _CACHED_MODEL


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, engineer features, and predict fraud label + probability for a DataFrame."""
    model = load_model()
    cleaned, _ = clean_transaction_dataframe(df, is_training=False)
    featured = engineer_features(cleaned)

    X = featured[MODEL_FEATURES]
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    result = featured.copy()
    result["payer_upi_masked"] = result["payer_upi"].apply(mask_upi_id)
    result["payee_upi_masked"] = result["payee_upi"].apply(mask_upi_id)
    result["fraud_probability"] = np.round(probabilities * 100.0, 2)
    result["prediction_code"] = predictions
    result["prediction_label"] = np.where(predictions == 1, "Suspicious", "Legitimate")
    result["risk_level"] = pd.cut(
        result["fraud_probability"],
        bins=[-1, 30, 65, 101],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    result["risk_factors"] = result.apply(lambda r: "; ".join(explain_risk_factors(r)), axis=1)
    return result


def predict_single(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict fraud status and probability for a single transaction dictionary."""
    df = pd.DataFrame([payload])
    result_df = predict_batch(df)
    row = result_df.iloc[0]
    return {
        "transaction_id": str(row["transaction_id"]),
        "timestamp": str(row["timestamp"]),
        "payer_upi_masked": str(row["payer_upi_masked"]),
        "payee_upi_masked": str(row["payee_upi_masked"]),
        "amount": round(float(row["amount"]), 2),
        "transaction_type": str(row["transaction_type"]),
        "merchant_category": str(row["merchant_category"]),
        "device_os": str(row["device_os"]),
        "transaction_hour": int(row["transaction_hour"]),
        "is_new_device": int(row["is_new_device"]),
        "location_mismatch": int(row["location_mismatch"]),
        "tx_count_last_1h": int(row["tx_count_last_1h"]),
        "avg_user_amount": round(float(row["avg_user_amount"]), 2),
        "account_age_days": int(row["account_age_days"]),
        "failed_pin_attempts": int(row["failed_pin_attempts"]),
        "amount_to_avg_ratio": round(float(row["amount_to_avg_ratio"]), 2),
        "fraud_probability": round(float(row["fraud_probability"]), 2),
        "prediction_code": int(row["prediction_code"]),
        "prediction_label": str(row["prediction_label"]),
        "risk_level": str(row["risk_level"]),
        "risk_factors": explain_risk_factors(row),
    }


if __name__ == "__main__":
    sample = {
        "transaction_id": "TXN_TEST_01",
        "payer_upi": "rahul.sharma@okaxis",
        "payee_upi": "fastcrypto99@ybl",
        "amount": 28500,
        "transaction_type": "P2P",
        "merchant_category": "Crypto/Forex",
        "device_os": "Android",
        "transaction_hour": 2,
        "is_new_device": 1,
        "location_mismatch": 1,
        "tx_count_last_1h": 6,
        "avg_user_amount": 1800,
        "account_age_days": 14,
        "failed_pin_attempts": 3,
    }
    print(predict_single(sample))
