import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.preprocessing import StandardScaler

DATA_PATH     = Path("data/raw/creditcard.csv")
MODEL_PATH    = Path("data/processed/fraud_model.joblib")
SCALER_PATH   = Path("data/processed/fraud_scaler.joblib")
METADATA_PATH = Path("data/processed/fraud_metadata.json")

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Hour"]
TARGET   = "Class"

BEST_PARAMS = {
    "n_estimators"    : 254,
    "max_depth"       : 6,
    "learning_rate"   : 0.1380,
    "subsample"       : 0.9610,
    "colsample_bytree": 0.9247,
    "min_child_weight": 3,
    "eval_metric"     : "aucpr",
    "random_state"    : 42,
    "verbosity"       : 0,
}
BEST_THRESHOLD = 0.96


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Amount"] = StandardScaler().fit_transform(df[["Amount"]])
    df["Hour"]   = (df["Time"] % 86400) // 3600
    df = df.drop(columns=["Time"])
    return df


def train():
    print("📊 Loading fraud data...")
    df = load_and_clean()
    spw = (df[TARGET] == 0).sum() / (df[TARGET] == 1).sum()
    print(f"   Shape: {df.shape} | Fraud rate: {df[TARGET].mean():.4%}")
    print(f"   Imbalance ratio: {spw:.0f}:1")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print("🚀 Training best model (Optuna-tuned XGBoost)...")
    model = xgb.XGBClassifier(**BEST_PARAMS, scale_pos_weight=spw)
    model.fit(X_train_sc, y_train)

    y_proba = model.predict_proba(X_test_sc)[:, 1]
    y_pred  = (y_proba >= BEST_THRESHOLD).astype(int)

    print(f"\n✅ ROC-AUC      : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"✅ Avg Precision: {average_precision_score(y_test, y_proba):.4f}")
    print(f"✅ Threshold    : {BEST_THRESHOLD}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))

    Path("data/processed").mkdir(exist_ok=True)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"💾 Saved → {MODEL_PATH}")

    return model, scaler


def predict(input_data: dict) -> dict:
    """Dùng cho LangGraph tool — Phase 4"""
    model     = joblib.load(MODEL_PATH)
    scaler    = joblib.load(SCALER_PATH)
    metadata  = json.loads(METADATA_PATH.read_text())
    threshold = metadata.get("best_threshold", BEST_THRESHOLD)

    # Tính Hour nếu có Time, không thì default 12
    d = dict(input_data)
    if "Time" in d:
        d["Hour"] = (d.pop("Time") % 86400) // 3600
    else:
        d.setdefault("Hour", 12)

    # Amount scaling — dùng mean/std từ training
    d["Amount"] = (d.get("Amount", 0) - 88.35) / 250.12

    df    = pd.DataFrame([d])[FEATURES]
    df_sc = scaler.transform(df)

    proba      = model.predict_proba(df_sc)[0][1]
    is_fraud   = proba >= threshold
    risk_level = "HIGH" if proba > 0.7 else "MEDIUM" if proba > 0.3 else "LOW"

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df_sc)
    sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
    top_indicators = sorted(
        zip(FEATURES, sv),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:3]

    return {
        "fraud_probability": round(float(proba), 4),
        "is_fraud"         : bool(is_fraud),
        "risk_level"       : risk_level,
        "top_indicators"   : [
            {"feature": f, "impact": round(float(v), 4)}
            for f, v in top_indicators
        ],
    }


if __name__ == "__main__":
    train()